"""
Write the raw training and validation data (before augmentation) to .npy files,
so the training workers read array rows instead of looking the trace up in
the HDF5 files (that lookup took ~95 % of the worker time, py-spy 2026-11-09).

    python runs/cache_windows.py               # writes <data.cache_dir>/windows_{train,val}.npy
    python runs/cache_windows.py --workers 16

Each sample stores its window plus, for the datasets in data.crop.datasets, up to
data.crop.jitter samples of trace on each side (SeismoDataset.ext_range), so the
random crop (--crop) can move the window. The same cache serves runs with and
without --crop (2026-11-21; earlier caches held one fixed window per row and are
rejected).

Files, per split (cache_dir is relative to the project root):
    windows_<split>.npy        float32 (total rows, channels): the segments of all samples, back to back
    windows_<split>_index.npz  per sample: hdf5 path, key, start, end, fs_in of the window; lo, hi of
                               the stored trace range; row `offset`; rows written `n` (< hi - lo when
                               the trace ends early)

SeismoDataset checks the index against its own samples and stops if they differ,
so after changing max_samples, balance, the datasets, the splits, data.tile_offset
or data.crop, delete cache_dir and run this again. The values are the ones the
HDF5 path gives (data.loader.raw_window), so training results don't change.
"""
from multiprocessing import get_context
from pathlib import Path
import argparse
import time
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common     # noqa: E402  (sets the working directory and sys.path)

import data.loader as dl        # noqa: E402
import numpy as np              # noqa: E402
import h5py                     # noqa: E402

CHUNK = 2000        # samples per task

_out = None
_files = {}


# =============================================================================
# WORKERS
# =============================================================================
def _init(npy_file):
    """
    Worker initializer: opens the output .npy file as a memory map.

    Parameters
    ----------
    npy_file : str
        Path of the (temporary) .npy file.
    """
    global _out
    _out = np.load(npy_file, mmap_mode="r+")


def _write(task):
    """
    Writes the segments of one chunk of samples. Rows past the end of a trace
    that ends early are set to 0.

    Parameters
    ----------
    task : tuple
        (first sample index, list of (row offset, lo, hi, sample dict)).

    Returns
    -------
    first : int
        First sample index of the chunk.
    lengths : numpy.ndarray
        Rows written per sample.
    """
    first, items = task
    lengths = np.empty(len(items), dtype=np.int64)
    for i, (off, lo, hi, s) in enumerate(items):
        if s["hdf5_path"] not in _files:
            _files[s["hdf5_path"]] = h5py.File(s["hdf5_path"], "r")
        w = dl.raw_window(_files[s["hdf5_path"]], dict(s, start=lo, end=hi))
        if w.shape[0] > hi - lo or w.shape[1] != _out.shape[1]:
            raise ValueError(
                f"sample {first + i}: segment shape {w.shape}, expected ({hi - lo}, {_out.shape[1]})"
            )
        _out[off:off + w.shape[0]] = w
        _out[off + w.shape[0]:off + hi - lo] = 0
        lengths[i] = w.shape[0]
    _out.flush()

    return first, lengths


# =============================================================================
# CACHE OF ONE SPLIT
# =============================================================================
def write_split(ds, prefix, channels, workers):
    """
    Writes <prefix>.npy and <prefix>_index.npz for one dataset. Both are
    written to temporary files and renamed at the end, the index last, so a
    stopped run never leaves a cache that looks complete.

    Parameters
    ----------
    ds : data.loader.SeismoDataset
        Dataset of the split, built with crop=True.
    prefix : str
        Output prefix, from run_common.cache_prefix.
    channels : int
        Channels of a raw window.
    workers : int
        Worker processes.
    """
    npy_file, index_file = f"{prefix}.npy", f"{prefix}_index.npz"
    tmp_npy, tmp_index = f"{prefix}.tmp.npy", f"{prefix}_index.tmp.npz"
    n = len(ds.samples)
    ext = np.array([ds.ext_range(s) for s in ds.samples], dtype=np.int64).reshape(-1, 2)
    sizes = ext[:, 1] - ext[:, 0]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    total = int(sizes.sum())
    print(f"{prefix}: {n:,} samples, {total:,} rows, {total * channels * 4 / 1e9:.1f} GB", flush=True)

    np.lib.format.open_memmap(
        tmp_npy,
        mode="w+",
        dtype=np.float32,
        shape=(total, channels),
    ).flush()
    lengths = np.empty(n, dtype=np.int64)
    tasks = [
        (lo, [(int(offsets[i]), int(ext[i, 0]), int(ext[i, 1]), ds.samples[i])
              for i in range(lo, min(n, lo + CHUNK))])
        for lo in range(0, n, CHUNK)
    ]

    # fork: workers start from this process, so they don't rebuild the datasets
    t0, done = time.time(), 0
    with get_context("fork").Pool(workers, initializer=_init, initargs=(tmp_npy,)) as pool:
        for first, ln in pool.imap_unordered(_write, tasks):
            lengths[first:first + len(ln)] = ln
            done += len(ln)
            if done % (10 * CHUNK) < CHUNK or done == n:
                el = time.time() - t0
                print(
                    f"  {done:,}/{n:,}  {el / 60:.1f} min, about {el / done * (n - done) / 60:.1f} min left",
                    flush=True,
                )

    short = int((lengths < sizes).sum())
    if short:
        print(f"  {short} samples with less data than their range (trace ends early)")

    np.savez(
        tmp_index,
        path=np.array([s["hdf5_path"] for s in ds.samples]),
        key=np.array([s["key"] for s in ds.samples]),
        start=np.array([s["start"] for s in ds.samples], dtype=np.int64),
        end=np.array([s["end"] for s in ds.samples], dtype=np.int64),
        fs_in=np.array([s.get("fs_in", s.get("fs")) for s in ds.samples], dtype=np.float64),
        lo=ext[:, 0],
        hi=ext[:, 1],
        offset=offsets,
        n=lengths,
    )

    # The index is renamed last, so a stopped run never leaves a cache that looks complete
    os.replace(tmp_npy, npy_file)
    os.replace(tmp_index, index_file)
    print(f"  saved {npy_file}", flush=True)


# =============================================================================
# MAIN
# =============================================================================
def main():
    """
    Writes the cache of the validation and training splits; a split whose
    index already exists is skipped.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--workers", type=int, default=None, help="default: loader.num_workers")
    args = p.parse_args()

    cfg = common.load_config()
    if cfg["data"].get("cache_dir") is None:
        sys.exit("data.cache_dir is null in configs/fufno.yaml")
    workers = cfg["loader"]["num_workers"] if args.workers is None else args.workers
    Path(cfg["data"]["cache_dir"]).mkdir(parents=True, exist_ok=True)

    # crop=True: the ranges include the crop jitter, so runs with and without --crop can use the cache
    train_ds, val_ds = common.make_datasets(cfg, use_cache=False, crop=True)
    s0 = train_ds.samples[0]
    with h5py.File(s0["hdf5_path"], "r") as f:      # closed before the workers fork
        channels = dl.raw_window(f, s0).shape[1]

    for split, ds in (("val", val_ds), ("train", train_ds)):
        prefix = common.cache_prefix(cfg, split)
        index_file = f"{prefix}_index.npz"
        if os.path.exists(index_file):
            if "lo" not in np.load(index_file).files:
                sys.exit(
                    f"{index_file} is in the old one-window-per-row format: delete "
                    f"{cfg['data']['cache_dir']}/ and run this again"
                )
            print(f"{prefix}: exists, skipped (delete it to rebuild)", flush=True)
            continue
        write_split(ds, prefix, channels, workers)


if __name__ == "__main__":
    main()
