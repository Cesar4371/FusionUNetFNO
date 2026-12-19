from scipy.signal import resample_poly
from torch.utils.data import Dataset
import data.preprocessing as dp
from fractions import Fraction
import data.splits as dsp
import numpy as np
import logging
import torch
import h5py
import zlib
import os

logging.getLogger("seisbench").setLevel(logging.ERROR)


# ============================================================
# HDF5 KEYS
# ============================================================
def solve_key(file, key):
    """
    Reads a trace from an HDF5 file, for simple keys ("data/<key>") and
    SeisBench bucket keys ("<bucket>$<index>,<start>:<end>").

    Parameters
    ----------
    file : h5py.File
        Open HDF5 file.
    key : str
        Trace key.

    Returns
    -------
    np.ndarray
        Trace as float32, in the stored layout.
    """
    if "$" in key:
        bucket, index_spec = key.split("$")
        bucket = f"data/{bucket}"
        parts = index_spec.split(",")
        indices = []

        for part in parts:
            if ":" in part:
                start, end = part.split(":")
                start = int(start) if start else None
                end = int(end) if end else None
                indices.append(slice(start, end))

            else:
                indices.append(int(part))

        trace = np.array(
            file[bucket][tuple(indices)],
            dtype=np.float32
        )

    else:
        trace = np.array(file["data"][key], dtype=np.float32)

    return trace


def _as_list(cols):
    """
    Returns one column name as a list, or a list of names unchanged.
    """
    return [cols] if isinstance(cols, str) else list(cols)


# ============================================================
# RESAMPLING
# ============================================================
def resample_ratio(fs_in, fs_out):
    """
    Integer ratio (up, down) with fs_out / fs_in = up / down, for
    scipy.signal.resample_poly.

    Parameters
    ----------
    fs_in : float
        Input sampling rate [Hz].
    fs_out : float
        Output sampling rate [Hz].

    Returns
    -------
    tuple of int
        (up, down).
    """
    r = (Fraction(float(fs_out)).limit_denominator(1000)
         / Fraction(float(fs_in)).limit_denominator(1000))

    if abs(float(r) - fs_out / fs_in) > 1e-9 or r.denominator > 1000:
        raise ValueError(f"Can't resample {fs_in} Hz to {fs_out} Hz with a small integer ratio")

    return r.numerator, r.denominator


def resampled_length(n, fs_in, fs_out):
    """
    Length of an n-sample trace after resample_poly from fs_in to fs_out,
    ceil(n * up / down).

    Parameters
    ----------
    n : int
        Number of samples at fs_in.
    fs_in : float
        Input sampling rate [Hz].
    fs_out : float
        Output sampling rate [Hz].

    Returns
    -------
    int
        Number of samples at fs_out.
    """
    if fs_in == fs_out:
        return n
    up, down = resample_ratio(fs_in, fs_out)

    return -(-n * up // down)


# ============================================================
# CHANNELS AND PICKS
# ============================================================
def channel_perm(order):
    """
    Column indices that put the channels of a trace in ENZ order, the order
    every dataset is fed in (2026-11-21: ETHZ and INSTANCE are stored ZNE,
    the others ENZ). Unoriented horizontals (1, 2) take the places of E and N
    in stored order.

    Parameters
    ----------
    order : str
        Stored component order of the trace, e.g. "ZNE", "ENZ", "12Z".

    Returns
    -------
    tuple of int or None
        Column indices, or None if the trace has no single Z channel
        (e.g. CREW "134"); such traces are skipped.
    """
    order = str(order).strip().upper()
    if len(order) != 3 or order.count("Z") != 1:
        return None

    z = order.index("Z")
    if "E" in order and "N" in order:
        return (order.index("E"), order.index("N"), z)
    h = [i for i in range(3) if i != z]

    return (h[0], h[1], z)


def merge_picks(picks, min_gap):
    """
    Sorts the picks of one phase and removes NaN, negative and repeated
    picks. Picks closer than min_gap samples to the previous kept pick are
    taken as the same arrival picked twice (e.g. CREW `P` and `Pn`), and only
    the earliest is kept.

    Parameters
    ----------
    picks : array_like
        Picks in samples.
    min_gap : float
        Smallest gap between two arrivals, in samples.

    Returns
    -------
    list of float
        Kept picks, sorted.
    """
    picks = np.sort(np.asarray(picks, dtype=float))
    picks = picks[np.isfinite(picks) & (picks >= 0)]

    kept = []
    for p in picks:
        if not kept or p - kept[-1] >= min_gap:
            kept.append(float(p))

    return kept


# ============================================================
# RAW WINDOW
# ============================================================
def raw_window(file, sample):
    """
    Reads the window of a sample before augmentation, at the dataset rate
    sample["fs"].

    A trace recorded at another rate (sample["fs_in"], e.g. ETHZ 120-500 Hz)
    is resampled first with scipy.signal.resample_poly (polyphase, with its
    anti-alias FIR filter); start and end are in samples at sample["fs"].
    Used by SeismoDataset and runs/cache_windows.py.

    Parameters
    ----------
    file : h5py.File
        Open HDF5 file.
    sample : dict
        Sample entry of SeismoDataset.samples.

    Returns
    -------
    np.ndarray
        Window with shape (time, channels), float32, in the stored channel
        order. Shorter than the window length when the trace ends before
        sample["end"].
    """
    trace = solve_key(file, sample["key"])

    if trace.shape[0] < trace.shape[1]:
        trace = trace.T

    fs_in, fs = sample.get("fs_in"), sample.get("fs")
    if fs_in is not None and fs is not None and fs_in != fs:
        up, down = resample_ratio(fs_in, fs)
        trace = resample_poly(trace, up, down, axis=0).astype(np.float32)

    return trace[sample["start"]:sample["end"]].copy()


def collate_fn(batch):
    """
    Default collate that drops the skipped samples (None).

    Parameters
    ----------
    batch : list
        Items returned by SeismoDataset.__getitem__.

    Returns
    -------
    tuple of torch.Tensor or None
        Batched waveforms and labels, or None if every item was skipped.
    """
    batch = [item for item in batch if item is not None]
    if not batch:
        return None

    return torch.utils.data.default_collate(batch)


# ============================================================
# DATASET
# ============================================================
class SeismoDataset(Dataset):
    """
    Windows of the seismic traces, with augmentation and Gaussian P and S
    labels.

    Each trace is cut into windows of `length` samples, which are balanced
    between datasets and augmented in __getitem__ (random crop and shift,
    colored noise, synthetic multiple arrivals, poisoning).

    Parameters
    ----------
    datasets : list of dict
        One entry per dataset, from utils.config.build_datasets (HDF5 files,
        metadata, pick columns, component order).
    fs : float, optional
        Sampling rate [Hz] of the windows. Default is 100.
    sigma : float, optional
        Standard deviation of the Gaussian labels, in samples. Default is 10.
    poison_prob : float, optional
        Probability of poisoning a window. Default is 0.2.
    multiple_prob : float, optional
        Probability of a synthetic multiple arrival. Default is 0.2.
    noise_prob : float, optional
        Probability of colored noise. Default is 0.4.
    max_multiples : int, optional
        Largest number of synthetic copies. Default is 1.
    max_samples : int or None, optional
        Number of windows kept after balancing. Default is None.
    balance : list of float, optional
        Share of max_samples per dataset. Default is [1].
    scaler : object or None, optional
        If not None, each channel is z-scored. Default is None.
    peak_norm : bool, optional
        Demean each channel, then divide the window by its peak |value| over
        all channels (keeps the amplitude ratios between channels). Replaces
        `scaler`; used only by runs given --norm peak. Default is False.
    length : int, optional
        Window length in samples. Default is 6000.
    seed : int, optional
        Seed of the sample selection and of the fixed augmentation.
        Default is 42.
    p_only_prob, min_shift, p_only_len : optional
        Settings of the synthetic multiples (see dp.add_multiple_arrivals).
    split : str or None, optional
        "train", "val" or "test" keeps only that part of the data (see
        data/splits.py); None keeps every trace in the given files.
        Default is None.
    excluded_events : list of set or None, optional
        One set of event IDs per entry of `datasets`, from
        utils.config.load_excluded. Their traces are skipped. Default is None.
    cache_prefix : str or None, optional
        "<dir>/windows_<split>" from runs/cache_windows.py. The raw windows
        are read from <prefix>.npy instead of the HDF5 files (the name lookup
        in the HDF5 groups took ~95 % of the worker time, py-spy 2026-11-09).
        None reads the HDF5 files. Default is None.
    pick_merge : float, optional
        Picks of one phase closer than this, in seconds, are one arrival
        picked twice; only the earliest is labelled (see merge_picks).
        Default is 2.0.
    tile_offset : tuple, dict or None, optional
        None (windows tiled from the trace start), (lo, hi) samples for every
        dataset, or {dataset index: (lo, hi)}: each trace's first window
        starts at a fixed offset in [lo, hi], drawn from (seed, crc32(trace
        key)), so it is the same on every machine and for every subset. Test
        sets: evaluation.tile_offset (runs/eval_test.py); training and
        validation: data.tile_offset (2026-11-21, ETHZ). Default is None.
    shift_prob : float, optional
        Share of windows with picks moved right by dp.random_shift
        (2026-11-20). 0 = off: no RNG draw. Training and validation only
        (runs/run_common.make_datasets). Default is 0.0.
    shift_max, shift_min_after : int, optional
        Settings of dp.random_shift.
    crop_jitter : int, optional
        Random crop (2026-11-21): for the datasets in crop_ids, each window
        starts at a random sample within crop_jitter samples of its tiled
        start, inside the trace, drawn at every __getitem__ (training: new
        each epoch; validation: fixed per sample). CEED, CREW and ETHZ have P
        at a fixed place in the trace, so tiling put P at a fixed place in the
        window. 0 = off: no RNG draw. Default is 0.
    crop_ids : list of int or None, optional
        Indices of `datasets` that are cropped. Default is None.
    edge_labels : bool, optional
        If True (2026-11-21), the label is the sum of the Gaussians of every
        pick of the trace within dp.label_reach(sigma) of the window, so a
        pick just outside it leaves its tail, and a pick at sample 0 is
        labelled. If False, only the window's own picks with the old rule
        (dp.gaussian_label skips center 0); runs/eval_test.py uses it,
        because the true picks are read back from the labels and the frozen
        protocol must not change. Default is True.
    """
    def __init__(
            self,
            datasets,
            fs=100,
            sigma=10,
            poison_prob=0.2,
            multiple_prob=0.2,
            noise_prob=0.4,
            max_multiples=1,
            max_samples=None,
            balance=[1],
            scaler=None,
            peak_norm=False,
            length=6000,
            seed=42,
            p_only_prob=0.5,
            min_shift=200,
            p_only_len=(300, 1500),
            split=None,
            excluded_events=None,
            cache_prefix=None,
            pick_merge=2.0,
            tile_offset=None,
            shift_prob=0.0,
            shift_max=4500,
            shift_min_after=500,
            crop_jitter=0,
            crop_ids=None,
            edge_labels=True
        ):
        self.edge_labels = edge_labels

        # Random shift
        self.shift_prob = shift_prob
        self.shift_max = shift_max
        self.shift_min_after = shift_min_after

        # Random crop
        self.crop_jitter = int(crop_jitter)
        self.crop_ids = set() if crop_ids is None else set(crop_ids)

        # Offset of the first window of each trace
        specs = tile_offset.values() if isinstance(tile_offset, dict) else [tile_offset]
        for spec in specs:
            if spec is not None and not 0 <= spec[0] <= spec[1]:
                raise ValueError(f"tile_offset must be (lo, hi) with 0 <= lo <= hi: {tile_offset}")
        self.tile_offset = tile_offset

        # Split and excluded events
        if split not in (None, "train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.split = split

        if excluded_events is not None and len(excluded_events) != len(datasets):
            raise ValueError(
                f"excluded_events has {len(excluded_events)} entries "
                f"for {len(datasets)} datasets"
            )
        self.excluded_events = excluded_events

        # Picks and augmentation
        self.pick_merge = pick_merge
        self.p_only_prob = p_only_prob
        self.min_shift = min_shift
        self.p_only_len = p_only_len
        self.datasets = datasets
        self.fs = fs
        self.sigma = sigma
        self.poison_prob = poison_prob
        self.multiple_prob = multiple_prob
        self.noise_prob = noise_prob
        self.max_multiples = max_multiples
        self.max_samples = max_samples
        self.balance = balance

        # Normalization
        self.scaler = scaler
        if peak_norm and scaler is not None:
            raise ValueError("peak_norm and scaler can't be used together")
        self.peak_norm = peak_norm

        self.length = length
        self.vector_label = np.arange(length, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        # Augmentation RNG. None -> fixed per sample (seed + idx), used for
        # validation/test. Training workers set it in utils.seeding.train_worker_init.
        self.aug_rng = None

        # Files opened by each worker
        self._files = {}

        # Global sample index
        self.samples = []
        self.stats = []

        # Build the index
        self._build_index()
        self._balance_datasets(proportions={
            i:val for i,val in enumerate(self.balance)}
        )

        # Window cache
        self.cache_file = None
        self.cache_len = None
        self.cache_off = None
        self.cache_lo = None
        self._cache = None
        if cache_prefix is not None:
            self._open_cache(cache_prefix)

        print(
            f"Dataset initialized with "
            f"{len(self.samples)} samples"
        )


    # =========================================================
    # BALANCE DATASETS
    # =========================================================
    def _balance_datasets(self, proportions):
        """
        Keeps ceil(max_samples * proportion) random windows of each dataset,
        then shuffles them and keeps at most max_samples.

        Parameters
        ----------
        proportions : dict
            {dataset index: share of max_samples}.
        """
        dataset_indices = {}
        for i, sample in enumerate(self.samples):
            dataset_id = sample["dataset_id"]

            if dataset_id not in dataset_indices:
                dataset_indices[dataset_id] = []
            dataset_indices[dataset_id].append(i)

        selected_indices = []
        for dataset_id, proportion in proportions.items():
            if dataset_id not in dataset_indices:
                print(f"Dataset {dataset_id} has no samples for split={self.split}")
                continue

            indices = np.asarray(
                dataset_indices[dataset_id]
            )

            n_samples = int(np.ceil(self.max_samples * proportion))
            n_samples = min(n_samples, len(indices))

            selected = self.rng.choice(
                indices,
                size=n_samples,
                replace=False
            )

            selected_indices.extend(
                selected.tolist()
            )

        selected_indices = np.asarray(
            selected_indices,
            dtype=np.int64
        )
        self.rng.shuffle(selected_indices)
        selected_indices = selected_indices[:self.max_samples]
        self.samples = [self.samples[i] for i in selected_indices]
        self.stats = [self.stats[i] for i in selected_indices]

        print(
            f"Balanced dataset: "
            f"{len(self.samples)} samples"
        )


    # =========================================================
    # INDEX BUILDING
    # =========================================================
    def _build_index(self):
        """
        Reads the metadata of every dataset and cuts each kept trace into
        windows (_split_traces). Traces of another split, of an excluded event
        or without a Z channel are skipped.
        """
        for dataset_id, dataset in enumerate(self.datasets):
            hdf5_paths = dataset["hdf5"]
            metadata = dataset["metadata"]

            # One column or a list of columns per phase (e.g. CREW P, Pg, Pn);
            # every pick is kept, merged by merge_picks
            p_cols = _as_list(dataset["traces"][0])
            s_cols = _as_list(dataset["traces"][1])
            fs_col = dataset.get("fs_col")

            # Stored channel order (2026-11-21): a metadata column per trace
            # (component_col) or one order for the dataset (component_order);
            # neither = already ENZ. segment() reorders every window to ENZ.
            comp_col = dataset.get("component_col")
            comp_order = dataset.get("component_order") or "ENZ"
            n_no_z = 0

            mag_name  = dataset["cols"][0]
            dept_name = dataset["cols"][1]
            dist_name = dataset["cols"][2]

            if isinstance(hdf5_paths, str):
                hdf5_paths = [hdf5_paths]
                metadata = [metadata]

            for chunk_id, (hdf5_path, meta) in enumerate(
                zip(hdf5_paths, metadata)
            ):

                labels = None if self.split is None else dsp.assign_splits(meta)
                excluded = (self.excluded_events[dataset_id]
                            if self.excluded_events is not None else None)
                events = dsp.event_ids(meta) if excluded else None

                trace_names = (meta["trace_name"])
                p_picks = np.stack([meta[c].to_numpy(dtype=float) for c in p_cols], axis=1)
                s_picks = np.stack([meta[c].to_numpy(dtype=float) for c in s_cols], axis=1)

                # Sampling rate of each trace; without fs_col every trace is
                # taken to be at self.fs
                fs_in = (meta[fs_col].to_numpy(dtype=float) if fs_col is not None
                         else np.full(len(meta), float(self.fs)))

                # Component order of each trace (NaN -> "nan": skipped)
                orders = (meta[comp_col].astype(str).to_numpy() if comp_col is not None
                          else np.full(len(meta), comp_order, dtype=object))
                perms = {o: channel_perm(o) for o in set(orders)}

                magnitude = (meta[mag_name].to_numpy())

                if not(isinstance(dist_name, list)):
                    distance = (meta[dist_name].to_numpy())
                else:
                    distance = (dp.ep_distance(meta, dist_name))

                if ("deg" in dept_name):
                    depth = (meta[dept_name].to_numpy() * 111.19)
                else:
                    depth = (meta[dept_name].to_numpy())

                for i, key in enumerate(trace_names):
                    if labels is not None and labels[i] != self.split:
                        continue
                    if events is not None and events[i] in excluded:
                        continue

                    perm = perms[orders[i]]
                    if perm is None:  # no Z channel (CREW "134")
                        n_no_z += 1
                        continue

                    if "$" in key:
                        trace_length = int(key.split(":")[-1])
                    else:
                        trace_length = dataset["length"]

                    # Lengths and picks in samples at self.fs (raw_window
                    # resamples the data)
                    trace_length = resampled_length(trace_length, fs_in[i], self.fs)
                    ratio = self.fs / fs_in[i]
                    gap = self.pick_merge * self.fs
                    p_list = merge_picks(p_picks[i] * ratio, gap)
                    s_list = merge_picks(s_picks[i] * ratio, gap)

                    self._split_traces(
                        hdf5_path,
                        dataset_id,
                        chunk_id,
                        key,
                        trace_length,
                        p_list,
                        s_list,
                        magnitude[i],
                        distance[i],
                        depth[i],
                        float(fs_in[i]),
                        perm=None if perm == (0, 1, 2) else perm
                    )

            if n_no_z:
                print(f"Dataset {dataset_id}: {n_no_z} traces skipped, no Z channel in their component order")


    # =========================================================
    # SPLIT TRACES
    # =========================================================
    def _split_traces(
            self,
            hdf5_path,
            dataset_id,
            chunk_id,
            key,
            trace_length,
            p_picks,
            s_picks,
            magnitude,
            distance,
            depth,
            fs_in=None,
            perm=None
        ):
        """
        Cuts a trace into windows of self.length samples; the last one is
        moved back to end at the trace end. Traces shorter than self.length
        are skipped.

        Each window keeps the picks inside it, relative to its start:
        "p_picks"/"s_picks" (every pick) and "p_pick"/"s_pick" (the first one,
        or -1); these are the true picks of the test scoring. It also keeps
        every pick of the trace, absolute ("trace_p"/"trace_s"), and the trace
        length ("trace_len"), for the labels and the random crop.

        Parameters
        ----------
        hdf5_path : str
            HDF5 file of the trace.
        dataset_id : int
            Index of the dataset in self.datasets.
        chunk_id : int
            Index of the HDF5 file within the dataset.
        key : str
            Trace key.
        trace_length : int
            Trace length in samples at self.fs.
        p_picks, s_picks : list of float
            Picks in samples at self.fs.
        magnitude, distance, depth : float
            Source metadata of the trace.
        fs_in : float or None, optional
            Stored sampling rate [Hz]; None means self.fs.
        perm : tuple of int or None, optional
            Columns that give ENZ (channel_perm); None means stored ENZ.
        """
        if trace_length < self.length:
            return

        offset = 0
        spec = (self.tile_offset.get(dataset_id) if isinstance(self.tile_offset, dict)
                else self.tile_offset)
        if spec is not None:
            lo, hi = spec
            r = np.random.default_rng([self.seed, zlib.crc32(str(key).encode())])
            # Never start so late that the trace holds no full window
            offset = min(int(r.integers(lo, hi + 1)), trace_length - self.length)
        n_segments = int(np.ceil((trace_length - offset) / self.length))

        # Every pick of the trace (absolute, at self.fs): labels also get the
        # Gaussian tail of picks just outside the window (2026-11-21), and a
        # random crop needs the picks of the whole trace
        trace_p = [float(p) for p in p_picks]
        trace_s = [float(s) for s in s_picks]

        for segment_id in range(n_segments):
            start = offset + segment_id * self.length
            if start + self.length > trace_length:
                start = trace_length - self.length
            end = start + self.length

            seg_p = [p - start for p in p_picks if start <= p < end]
            seg_s = [s - start for s in s_picks if start <= s < end]

            self.stats.append({
                "dataset_id": dataset_id,
                "magnitude": magnitude,
                "distance": distance,
                "depth": depth
            })

            self.samples.append({
                "hdf5_path": hdf5_path,
                "key": key,
                "p_pick": seg_p[0] if seg_p else -1,
                "s_pick": seg_s[0] if seg_s else -1,
                "p_picks": seg_p,
                "s_picks": seg_s,
                "start": start,
                "end": end,
                "trace_len": int(trace_length),
                "trace_p": trace_p,
                "trace_s": trace_s,
                "fs_in": self.fs if fs_in is None else fs_in,
                "fs": self.fs,
                "dataset_id": dataset_id,
                "chunk_id": chunk_id,
                "perm": perm,  # columns -> ENZ (channel_perm); None = stored ENZ
            })


    # =========================================================
    # HDF5 LOADING
    # =========================================================
    def _get_file(self, hdf5_path):
        """
        Opens an HDF5 file once per worker and keeps it open.

        Parameters
        ----------
        hdf5_path : str
            Path of the HDF5 file.

        Returns
        -------
        h5py.File
            Open file.
        """
        if hdf5_path not in self._files:
            self._files[hdf5_path] = h5py.File(hdf5_path, "r")

        return self._files[hdf5_path]


    # =========================================================
    # WINDOW CACHE
    # =========================================================
    def ext_range(self, sample):
        """
        Part of the trace, in samples at self.fs, that this sample's window
        can be cut from: [start, end], widened by crop_jitter on each side
        (inside the trace) when its dataset is cropped.

        Parameters
        ----------
        sample : dict
            Sample entry of self.samples.

        Returns
        -------
        tuple of int
            (lo, hi).
        """
        start, end = sample["start"], sample["end"]
        jitter = self.crop_jitter if sample["dataset_id"] in self.crop_ids else 0
        if jitter <= 0:
            return start, end
        trace_len = sample.get("trace_len", end)

        return max(0, start - jitter), max(end, min(trace_len, end + jitter))


    def _open_cache(self, cache_prefix):
        """
        Checks that the cache written by runs/cache_windows.py matches
        self.samples and holds each sample's ext_range. The .npy itself is
        opened in each worker on first use (_cache_array), so the dataset
        stays small when sent to the workers.

        Format (2026-11-21): <prefix>.npy is one float32 array (rows, channels)
        with the segments of every sample one after another; the index gives,
        per sample, the row `offset`, the rows written `n` (fewer than hi - lo
        when the trace ends early) and the trace range [lo, hi) they hold.

        Parameters
        ----------
        cache_prefix : str
            "<dir>/windows_<split>".
        """
        index_file = f"{cache_prefix}_index.npz"
        npy_file = f"{cache_prefix}.npy"
        if not (os.path.exists(index_file) and os.path.exists(npy_file)):
            raise FileNotFoundError(
                f"No window cache at {npy_file}. "
                "Run python runs/cache_windows.py, or set data.cache_dir: null."
            )

        index = np.load(index_file)
        n = len(self.samples)
        rebuild = (f"{npy_file} was built for other samples (config changed?). "
                   "Delete it and its _index.npz, then run python runs/cache_windows.py.")

        # Caches written before 2026-11-21 (one fixed-length window per row) have no `lo`
        if "lo" not in index.files or "offset" not in index.files:
            raise ValueError(f"{npy_file} is in the old one-window-per-row format. " + rebuild)

        if (len(index["start"]) != n
                or not np.array_equal(index["fs_in"], [s.get("fs_in", self.fs) for s in self.samples])
                or not np.array_equal(index["path"], [s["hdf5_path"] for s in self.samples])
                or not np.array_equal(index["key"], [s["key"] for s in self.samples])
                or not np.array_equal(index["start"], [s["start"] for s in self.samples])
                or not np.array_equal(index["end"], [s["end"] for s in self.samples])):
            raise ValueError(rebuild)

        need = np.array([self.ext_range(s) for s in self.samples], dtype=np.int64).reshape(-1, 2)
        if np.any(index["lo"] > need[:, 0]) or np.any(index["hi"] < need[:, 1]):
            raise ValueError(
                f"{npy_file} holds less trace around the windows than data.crop.jitter needs. " + rebuild)

        self.cache_file = npy_file
        self.cache_len = index["n"]
        self.cache_off = index["offset"]
        self.cache_lo = index["lo"]
        print(f"Window cache: {npy_file}")


    def _cache_array(self):
        """
        Memory-mapped cache array, opened on first use in each worker.
        """
        if self._cache is None:
            self._cache = np.load(self.cache_file, mmap_mode="r")

        return self._cache


    def segment(self, idx, sample=None):
        """
        Reads the raw trace around a window, from the cache or the HDF5 files.

        The cache and raw_window keep the stored channel order; sample["perm"]
        reorders it here (2026-11-21), so the cache stays valid.

        Parameters
        ----------
        idx : int
            Sample index.
        sample : dict or None, optional
            Sample entry; None means self.samples[idx].

        Returns
        -------
        tuple
            (data, lo): the trace over ext_range(sample) = [lo, hi), with shape
            (time, channels), float32 at self.fs, channels in ENZ order.
            Shorter than hi - lo when the trace ends early.
        """
        sample = self.samples[idx] if sample is None else sample
        lo, hi = self.ext_range(sample)

        if self.cache_file is not None:
            c_lo, off, n = int(self.cache_lo[idx]), int(self.cache_off[idx]), int(self.cache_len[idx])
            a = max(0, min(n, lo - c_lo))
            b = max(a, min(n, hi - c_lo))
            data = self._cache_array()[off + a:off + b]
        else:
            data = raw_window(self._get_file(sample["hdf5_path"]), dict(sample, start=lo, end=hi))

        perm = sample.get("perm")
        data = data[:, list(perm)] if perm is not None else data.copy()  # both copy the mmap rows

        return data, lo


    # =========================================================
    # NAN GUARD
    # =========================================================
    @staticmethod
    def _nan_guard(prev, trace, step, idx, sample):
        """
        NaN diagnostic (2026-11-22, run 12_full-shift-crop-aug_42): raises at
        the first step whose output window is not finite, and saves the window
        before and after it to logs/nan_sample_<idx>.npz. No effect on finite
        windows.

        Parameters
        ----------
        prev : np.ndarray
            Window before the step.
        trace : np.ndarray
            Window after the step.
        step : str
            Name of the step.
        idx : int
            Sample index.
        sample : dict
            Sample entry.
        """
        if np.isfinite(trace).all():
            return

        os.makedirs("logs", exist_ok=True)
        np.savez(
            f"logs/nan_sample_{idx}.npz",
            before=prev,
            after=trace,
            step=step,
            key=str(sample.get("key")),
            dataset_id=sample.get("dataset_id")
        )
        raise RuntimeError(
            f"non-finite window after step '{step}': idx {idx}, dataset_id "
            f"{sample.get('dataset_id')}, key {sample.get('key')}, before finite "
            f"{bool(np.isfinite(prev).all())}, max|before| {np.abs(prev).max():.3g}, "
            f"non-finite per channel {(~np.isfinite(trace)).sum(axis=0).tolist()} "
            f"-> logs/nan_sample_{idx}.npz")


    # =========================================================
    # LEN
    # =========================================================
    def __len__(self):
        return len(self.samples)


    # =========================================================
    # GET ITEM
    # =========================================================
    def __getitem__(self, idx):
        """
        Builds one augmented, normalized window and its labels.

        Order: random crop, random shift, colored noise, synthetic multiples
        and labels, normalization, poisoning.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple of torch.Tensor or None
            Waveform with shape (channels, length) and labels with shape
            (3, length): P, S and max(P, S). None if the window is skipped.
        """
        if self.aug_rng is not None:
            rng = self.aug_rng
        else:
            rng = np.random.default_rng(self.seed + idx)

        sample = self.samples[idx]

        # Raw trace around the window (cache or HDF5, same float32 values)
        seg, seg_lo = self.segment(idx, sample)
        start = sample["start"]

        # Random crop (off when crop_jitter is 0 or the dataset is not cropped:
        # no RNG draw)
        if self.crop_jitter > 0 and sample["dataset_id"] in self.crop_ids:
            last = seg_lo + seg.shape[0] - self.length  # latest start with a full window
            if last > seg_lo:
                start = int(rng.integers(seg_lo, last + 1))

        trace = seg[start - seg_lo:start - seg_lo + self.length]
        if trace.shape[0] < self.length:
            # The trace ends before the window does (metadata longer than the data)
            print(f"Skipping idx {idx}: window has {trace.shape[0]} of {self.length} samples")
            return None

        # Every pick of the trace, relative to the window
        tp = [p - start for p in sample["trace_p"]]
        ts = [s - start for s in sample["trace_s"]]
        N_win = self.length

        # p_picks/s_picks: inside the window (augmentation logic);
        # lab_p/lab_s: also those within label_reach of it (Gaussian tails).
        # edge_labels False: only the window's own picks, old rule, for the
        # evaluation scripts, which read the true picks back from the labels
        reach = dp.label_reach(self.sigma) if self.edge_labels else 0
        p_picks = [p for p in tp if 0 <= p < N_win]
        s_picks = [s for s in ts if 0 <= s < N_win]
        lab_p = [p for p in tp if -reach <= p < N_win + reach]
        lab_s = [s for s in ts if -reach <= s < N_win + reach]
        label = dp.gaussian_at if self.edge_labels else dp.gaussian_label
        p_pick = p_picks[0] if p_picks else -1
        s_pick = s_picks[0] if s_picks else -1

        # Random shift (off when shift_prob is 0: no RNG draw)
        if (self.shift_prob > 0 and (len(p_picks) or len(s_picks))
                and rng.random() < self.shift_prob):
            trace, p_picks, s_picks, k = dp.random_shift(
                trace,
                p_picks,
                s_picks,
                rng,
                max_shift=self.shift_max,
                min_after=self.shift_min_after,
                return_shift=True
            )
            if k > 0:
                # Picks before the window would now fall in the synthetic noise: dropped
                lab_p = [p + k for p in lab_p if p >= 0 and p + k < N_win + reach]
                lab_s = [s + k for s in lab_s if s >= 0 and s + k < N_win + reach]
            p_pick = p_picks[0] if len(p_picks) else -1
            s_pick = s_picks[0] if len(s_picks) else -1

        self._nan_guard(trace, trace, "segment_crop_shift", idx, sample)
        p_valid = len(p_picks) > 0
        s_valid = len(s_picks) > 0

        # Windows with two P or two S arrivals already hold real multiples:
        # no synthetic copy is added to them
        natural_multiple = len(p_picks) > 1 or len(s_picks) > 1

        N = trace.shape[0]
        p_label = np.zeros(N, dtype=np.float32)
        s_label = np.zeros(N, dtype=np.float32)

        multiples = []

        # Gaussian tails of picks just outside the window (no augmentation:
        # the window has no pick of its own)
        if not (p_valid or s_valid):
            for p in lab_p:
                p_label += label(N, p, self.vector_label[:N], self.sigma)
            for s in lab_s:
                s_label += label(N, s, self.vector_label[:N], self.sigma)
            p_label = np.clip(p_label, 0, 1)
            s_label = np.clip(s_label, 0, 1)

        if p_valid or s_valid:

            # Colored noise
            if (rng.random() < self.noise_prob):
                prev = trace.copy()
                trace = dp.add_colored_noise(trace, rng)
                self._nan_guard(prev, trace, "colored_noise", idx, sample)

            # Multiple arrivals
            if rng.random() < self.multiple_prob and not natural_multiple:
                trace, multiples = dp.add_multiple_arrivals(
                    trace,
                    p_pick,
                    s_pick,
                    self.fs,
                    rng,
                    max_multiples=self.max_multiples,
                    p_only_prob=self.p_only_prob,
                    min_shift=self.min_shift,
                    p_only_len=self.p_only_len
                )
                self._nan_guard(trace, trace, "multiples", idx, sample)

            # P and S labels, one Gaussian per pick, including the tails of
            # picks just outside the window (lab_p/lab_s include p_picks/s_picks)
            for p in lab_p:
                p_label += label(N, p, self.vector_label[:N], self.sigma)
            for s in lab_s:
                s_label += label(N, s, self.vector_label[:N], self.sigma)

            # Labels of the multiple arrivals
            for m in range(len(multiples)):
                p_label += dp.gaussian_label(N, multiples[m, 0], self.vector_label, self.sigma)
                s_label += dp.gaussian_label(N, multiples[m, 1], self.vector_label, self.sigma)

            p_label = np.clip(p_label, 0, 1)
            s_label = np.clip(s_label, 0, 1)

        # Tensor labels
        P = torch.tensor(p_label, dtype=torch.float32)
        S = torch.tensor(s_label, dtype=torch.float32)
        N = torch.maximum(P, S)

        try:
            labels = torch.cat([P, S, N], dim=0).reshape(3, self.length)
        except RuntimeError as e:
            print(f"Skipping idx {idx}: {e}")
            return None

        # Normalization
        prev = trace.copy()
        if self.peak_norm:
            trace = trace - trace.mean(axis=0, keepdims=True)
            trace = trace / (np.abs(trace).max() + 1e-8)
        elif self.scaler is not None:
            # Per-channel z-score in float64 (same as StandardScaler per channel).
            # A channel with std <= 1e-8 becomes 0: StandardScaler returned NaN
            # for dead channels of float32 subnormals (+-1.4e-45, std ~8e-47;
            # STEAD OKNC.AV_20180116135448_NO, 2026-11-22).
            x = trace.astype(np.float64)
            mu = x.mean(axis=0, keepdims=True)
            sd = x.std(axis=0, keepdims=True)
            ok = sd > 1e-8
            trace = np.where(ok, (x - mu) / np.where(ok, sd, 1.0), 0.0).astype(np.float32)

        self._nan_guard(prev, trace, "normalization", idx, sample)

        # Poisoning
        if (rng.random() < self.poison_prob):
            prev = trace.copy()
            trace = dp.poisoning(trace, rng)
            self._nan_guard(prev, trace, "poisoning", idx, sample)

        return (torch.tensor(trace.T, dtype=torch.float), labels)
