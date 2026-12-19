"""
Tests of the pick columns and resampling in data/loader.py (2026-11-11).

    python -m pytest tests/test_data.py -v

Builds a small HDF5 file in a temporary folder; no real dataset is read.
"""
from sklearn.preprocessing import StandardScaler
from scipy.signal import find_peaks, resample_poly
import data.preprocessing as dp
import utils.config as uc
from pathlib import Path
import data.loader as dl
import pandas as pd
import numpy as np
import pytest
import h5py
import sys

FS = 100
LENGTH = 6000


# =============================================================================
# HELPERS OF THE LOADER
# =============================================================================
@pytest.mark.parametrize("fs_in", [100, 120, 200, 250, 500])
@pytest.mark.parametrize("n", [6000, 14401, 24001, 30001])
def test_resampled_length_matches_resample_poly(fs_in, n):
    up, down = dl.resample_ratio(fs_in, FS)
    assert dl.resampled_length(n, fs_in, FS) == resample_poly(np.zeros(n), up, down).shape[0]


def test_resample_ratio_rejects_odd_rates():
    with pytest.raises(ValueError):
        dl.resample_ratio(330.471511, FS)


def test_merge_picks_keeps_the_earliest_of_close_picks():
    assert dl.merge_picks([10087, np.nan, 10065, -1, 10300], 200) == [10065.0, 10300.0]
    assert dl.merge_picks([np.nan, np.nan], 200) == []
    assert dl.merge_picks([500, 900], 200) == [500.0, 900.0]


# =============================================================================
# DATASET
# =============================================================================
def _dataset(
    tmp_path,
    rows,
    fs_in,
    n_native,
    waves=None,
    fname="w.hdf5",
    spec=None,
    **kw,
):
    """
    SeismoDataset over one synthetic HDF5 bucket.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary folder of the test.
    rows : list of dict
        Pick columns P, Pn, S, Sn per trace (native samples, NaN = missing).
    fs_in : float
        Sampling rate of the traces, in Hz.
    n_native : int
        Trace length, in native samples.
    waves : numpy.ndarray, optional
        Traces, shape (len(rows), 3, n_native). Default is zeros.
    fname : str, optional
        HDF5 file name: another one when an earlier dataset of the test still
        has its file open. Default is "w.hdf5".
    spec : dict, optional
        Extra entries of the dataset spec. Default is None.
    **kw
        Arguments of dl.SeismoDataset.

    Returns
    -------
    dl.SeismoDataset
        Dataset.
    """
    h5 = tmp_path / fname
    data = np.zeros((len(rows), 3, n_native), dtype=np.float32) if waves is None else waves
    with h5py.File(h5, "w") as f:
        f.create_dataset("data/bucket1", data=data)
    meta = pd.DataFrame(rows)
    meta["trace_name"] = [f"bucket1${i},:3,:{n_native}" for i in range(len(rows))]
    meta["fs"] = float(fs_in)
    meta["mag"], meta["depth"], meta["dist"] = 1.0, 1.0, 1.0
    ds = [{
        "hdf5": str(h5),
        "metadata": meta,
        "length": n_native,
        "traces": [["P", "Pn"], ["S", "Sn"]],
        "fs_col": "fs",
        "cols": ["mag", "depth", "dist"],
        **(spec or {}),
    }]
    args = dict(
        fs=FS,
        length=LENGTH,
        max_samples=1000,
        balance=[1],
        scaler=None,
        noise_prob=0.0,
        poison_prob=0.0,
        multiple_prob=0.0,
    )
    args.update(kw)
    dataset = dl.SeismoDataset(ds, **args)

    return dataset


def _by_start(ds):
    """
    Samples of a dataset by window start.

    Parameters
    ----------
    ds : dl.SeismoDataset
        Dataset.

    Returns
    -------
    dict
        start -> sample.
    """
    by_start = {s["start"]: s for s in ds.samples}

    return by_start


def test_picks_and_windows_are_at_100_hz(tmp_path):
    # 250 Hz, 30000 samples = 120 s -> 12000 samples at 100 Hz -> 2 windows
    rows = [dict(P=np.nan, Pn=2500.0, S=np.nan, Sn=20000.0)]
    ds = _dataset(tmp_path, rows, 250, 30000)
    w = _by_start(ds)
    assert sorted(w) == [0, 6000]
    assert all(s["fs_in"] == 250 and s["fs"] == FS for s in ds.samples)
    assert w[0]["p_picks"] == [1000.0] and w[0]["s_picks"] == []
    assert w[6000]["p_picks"] == [] and w[6000]["s_picks"] == [8000.0 - 6000]


def test_secondary_column_is_used_when_the_main_one_is_missing(tmp_path):
    rows = [dict(P=np.nan, Pn=1000.0, S=np.nan, Sn=3000.0)]
    s = _dataset(tmp_path, rows, FS, LENGTH).samples[0]
    assert s["p_picks"] == [1000.0] and s["s_picks"] == [3000.0]
    assert s["p_pick"] == 1000.0 and s["s_pick"] == 3000.0


def test_same_arrival_picked_twice_gives_one_label(tmp_path):
    rows = [dict(P=1050.0, Pn=1000.0, S=3000.0, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, LENGTH)
    assert ds.samples[0]["p_picks"] == [1000.0]
    _, y = ds[0]
    assert len(find_peaks(y[0].numpy(), height=0.5)[0]) == 1


def test_two_arrivals_give_two_labels_and_no_synthetic_copy(tmp_path):
    rng = np.random.default_rng(0)
    waves = rng.standard_normal((1, 3, LENGTH)).astype(np.float32)
    rows = [dict(P=1000.0, Pn=1600.0, S=3000.0, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, LENGTH, waves=waves, multiple_prob=1.0)
    assert ds.samples[0]["p_picks"] == [1000.0, 1600.0]
    x, y = ds[0]
    assert list(find_peaks(y[0].numpy(), height=0.5)[0]) == [1000, 1600]
    assert list(find_peaks(y[1].numpy(), height=0.5)[0]) == [3000]
    # multiple_prob = 1, but the window already has two P arrivals: the trace is unchanged
    np.testing.assert_array_equal(x.numpy(), waves[0])


def test_single_arrival_window_still_gets_synthetic_copies(tmp_path):
    rng = np.random.default_rng(0)
    waves = rng.standard_normal((1, 3, LENGTH)).astype(np.float32)
    rows = [dict(P=1000.0, Pn=np.nan, S=1500.0, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, LENGTH, waves=waves, multiple_prob=1.0)
    x, y = ds[0]
    assert not np.array_equal(x.numpy(), waves[0])
    assert len(find_peaks(y[0].numpy(), height=0.5)[0]) == 2


def test_raw_window_resamples_the_waveform(tmp_path):
    # 2 Hz sine at 250 Hz -> still 2 Hz at 100 Hz
    n = 30000
    t = np.arange(n) / 250
    sine = np.sin(2 * np.pi * 2.0 * t).astype(np.float32)
    waves = np.stack([sine] * 3)[None]
    rows = [dict(P=np.nan, Pn=np.nan, S=np.nan, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, 250, n, waves=waves)
    s = _by_start(ds)[0]
    with h5py.File(s["hdf5_path"]) as f:
        w = dl.raw_window(f, s)
    assert w.shape == (LENGTH, 3)
    spec = np.abs(np.fft.rfft(w[:, 0]))
    f_peak = np.fft.rfftfreq(LENGTH, 1 / FS)[np.argmax(spec)]
    assert f_peak == pytest.approx(2.0, abs=0.02)
    expected = np.sin(2 * np.pi * 2.0 * np.arange(LENGTH) / FS)
    assert np.max(np.abs(w[100:-100, 0] - expected[100:-100])) < 1e-2


def test_old_samples_without_pick_lists_still_load(tmp_path):
    rows = [dict(P=1000.0, Pn=np.nan, S=3000.0, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, LENGTH)
    for k in ("p_picks", "s_picks", "fs_in", "fs", "trace_p", "trace_s", "trace_len"):
        ds.samples[0].pop(k)
    _, y = ds[0]
    assert list(find_peaks(y[0].numpy(), height=0.5)[0]) == [1000]


# =============================================================================
# TILE OFFSET (2026-11-18)
# =============================================================================
def _ethz_like(n_traces):
    """
    Pick rows of ETHZ-like traces: 120 Hz, P exactly 60 s after the trace start
    (as every ETHZ trace), 150 s long.

    Parameters
    ----------
    n_traces : int
        Number of traces.

    Returns
    -------
    list of dict
        Pick columns per trace.
    """
    rows = [dict(P=7200.0, Pn=np.nan, S=8400.0 + 12 * i, Sn=np.nan) for i in range(n_traces)]

    return rows


def test_without_offset_ethz_p_is_on_the_window_edge(tmp_path):
    ds = _dataset(tmp_path, _ethz_like(1), 120, 18000)          # 15000 samples at 100 Hz
    w = _by_start(ds)
    assert sorted(w) == [0, 6000, 9000]
    assert w[0]["p_picks"] == [] and w[6000]["p_picks"] == [0.0]


def test_tile_offset_puts_p_inside_and_is_reproducible(tmp_path):
    rows = _ethz_like(20)
    ds = _dataset(tmp_path, rows, 120, 18000, tile_offset=(500, 5500))
    starts = {}
    for s in ds.samples:
        starts.setdefault(s["key"], []).append(s["start"])
        assert s["end"] - s["start"] == LENGTH and 0 <= s["start"] and s["end"] <= 15000
    for key, st in starts.items():
        assert 500 <= min(st) <= 5500                          # first window at the offset
        assert max(st) == 15000 - LENGTH                       # last one still ends at the trace end
    p = [x for s in ds.samples for x in s["p_picks"]]
    assert len(p) >= 20 and all(500 <= x <= 5500 for x in p)   # P = 6000 - offset, every trace
    assert len(set(min(st) for st in starts.values())) > 1     # offsets differ between traces
    again = _dataset(tmp_path, rows, 120, 18000, tile_offset=(500, 5500))
    assert [(s["key"], s["start"]) for s in again.samples] == [(s["key"], s["start"]) for s in ds.samples]


def test_tile_offset_never_leaves_a_trace_without_a_window(tmp_path):
    ds = _dataset(tmp_path, _ethz_like(5), 120, 7500, tile_offset=(5000, 5500))   # 6250 samples at 100 Hz
    assert len(ds.samples) == 5 and all(s["start"] == 250 for s in ds.samples)


# =============================================================================
# RANDOM SHIFT (2026-11-20, P-POSITION CHECK)
# =============================================================================
def _quiet_then_event(n=6000, p=700, s=1200, seed=0):
    """
    Trace of quiet noise, then a strong event from sample p.

    Parameters
    ----------
    n : int, optional
        Length, in samples. Default is 6000.
    p : int, optional
        P sample. Default is 700.
    s : int, optional
        S sample. Default is 1200.
    seed : int, optional
        Seed. Default is 0.

    Returns
    -------
    x : numpy.ndarray
        Trace, shape (n, 3).
    P, S : list of float
        Picks.
    """
    r = np.random.default_rng(seed)
    x = r.normal(5.0, 1.0, (n, 3)).astype(np.float32)
    x[p:] += r.normal(0, 20.0, (n - p, 3)).astype(np.float32)

    return x, [float(p)], [float(s)]


def test_random_shift_moves_picks_and_waveform_together():
    x, P, S = _quiet_then_event()
    y, P2, S2 = dp.random_shift(x, P, S, np.random.default_rng(1))
    k = int(P2[0] - P[0])
    assert 1 <= k <= 4500 and y.shape == x.shape and y.dtype == x.dtype
    assert S2 == [S[0] + k]
    np.testing.assert_array_equal(y[k:], x[:-k])


def test_random_shift_keeps_first_p_min_after_before_end():
    x, P, S = _quiet_then_event(p=4000, s=5800)
    for seed in range(50):
        _, P2, S2 = dp.random_shift(x, P, S, np.random.default_rng(seed), max_shift=4500, min_after=500)
        assert P2[0] <= 6000 - 1 - 500
        assert all(s < 6000 for s in S2)


def test_random_shift_fill_matches_pre_arrival_noise():
    x, P, S = _quiet_then_event()
    r = np.random.default_rng(3)
    y, P2, _ = dp.random_shift(x, P, S, r, max_shift=4500, min_after=500)
    k = int(P2[0] - P[0])
    if k > 500:
        fill = y[:k]
        assert np.allclose(fill.mean(axis=0), x[:650].mean(axis=0), atol=0.5)
        assert np.allclose(fill.std(axis=0), x[:650].std(axis=0), rtol=0.2)


def test_random_shift_without_room_or_picks_is_a_no_op():
    x, _, _ = _quiet_then_event()
    y, P2, S2 = dp.random_shift(x, [5800.0], [], np.random.default_rng(0))
    assert y is x and P2 == [5800.0]
    y, P2, S2 = dp.random_shift(x, [], [], np.random.default_rng(0))
    assert y is x and P2 == [] and S2 == []


# =============================================================================
# EDGE LABELS, TILE OFFSET PER DATASET, RANDOM CROP, SEGMENT CACHE (2026-11-21)
# =============================================================================
def _ramp(n_traces, n):
    """
    Traces whose channel 0 is the sample index, so x[0, 0] gives the window start.

    Parameters
    ----------
    n_traces : int
        Number of traces.
    n : int
        Length, in samples.

    Returns
    -------
    numpy.ndarray
        Shape (n_traces, 3, n).
    """
    w = np.zeros((n_traces, 3, n), dtype=np.float32)
    w[:, 0, :] = np.arange(n, dtype=np.float32)

    return w


def test_p_on_window_start_is_labelled_with_edge_labels(tmp_path):
    rows = [dict(P=6000.0, Pn=np.nan, S=6800.0, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, 12000)
    i = [s["start"] for s in ds.samples].index(6000)
    _, y = ds[i]
    assert y[0, 0] == pytest.approx(1.0)                         # P at sample 0 gets its label
    old = _dataset(tmp_path, rows, FS, 12000, fname="old.hdf5", edge_labels=False)
    _, y_old = old[[s["start"] for s in old.samples].index(6000)]
    assert float(y_old[0].max()) == 0.0                          # old rule: center 0 has no label


def test_pick_just_outside_the_window_leaves_its_tail(tmp_path):
    rows = [dict(P=6005.0, Pn=np.nan, S=np.nan, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, 12000)
    _, y = ds[[s["start"] for s in ds.samples].index(0)]
    assert ds.samples[[s["start"] for s in ds.samples].index(0)]["p_picks"] == []   # scoring picks unchanged
    assert float(y[0, -1]) == pytest.approx(np.exp(-0.5 * (6 / 10) ** 2), rel=1e-5)
    _, y = ds[[s["start"] for s in ds.samples].index(6000)]
    assert float(y[0, 5]) == pytest.approx(1.0)
    old = _dataset(tmp_path, rows, FS, 12000, fname="old.hdf5", edge_labels=False)
    _, y_old = old[[s["start"] for s in old.samples].index(0)]
    assert float(y_old[0].max()) == 0.0


def test_shift_drops_the_tail_of_a_pick_before_the_window(tmp_path):
    rows = [dict(P=7000.0, Pn=np.nan, S=5995.0, Sn=np.nan)]
    waves = np.random.default_rng(0).standard_normal((1, 3, 12000)).astype(np.float32)
    ds = _dataset(tmp_path, rows, FS, 12000, waves=waves)
    i = [s["start"] for s in ds.samples].index(6000)
    _, y = ds[i]
    assert float(y[1, 0]) > 0.8                                  # S 5 samples before the window
    sh = _dataset(tmp_path, rows, FS, 12000, waves=waves, fname="sh.hdf5", shift_prob=1.0)
    _, y = sh[i]
    p = find_peaks(y[0].numpy(), height=0.5)[0]
    assert len(p) == 1 and p[0] > 1000                           # P moved right
    assert float(y[1].max()) < 1e-6                              # S tail dropped (it would sit in the fill)


def test_tile_offset_per_dataset_index(tmp_path):
    rows = _ethz_like(10)
    a = _dataset(tmp_path, rows, 120, 18000, tile_offset=(500, 5500))
    b = _dataset(tmp_path, rows, 120, 18000, tile_offset={0: (500, 5500)})
    c = _dataset(tmp_path, rows, 120, 18000, tile_offset={1: (500, 5500)})   # other dataset: no offset
    assert [(s["key"], s["start"]) for s in a.samples] == [(s["key"], s["start"]) for s in b.samples]
    assert sorted({s["start"] for s in c.samples}) == [0, 6000, 9000]


def test_crop_moves_window_and_picks_together(tmp_path):
    n = 18000
    rows = [dict(P=9000.0, Pn=np.nan, S=10000.0, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, n, waves=_ramp(1, n), crop_jitter=6000, crop_ids=[0])
    starts = set()
    for idx, s in enumerate(ds.samples):
        lo, hi = max(0, s["start"] - 6000), min(n, s["end"] + 6000)
        for seed in range(20):
            ds.aug_rng = np.random.default_rng(seed)
            x, y = ds[idx]
            start = int(x[0, 0])
            starts.add(start)
            assert lo <= start and start + LENGTH <= hi
            np.testing.assert_array_equal(x[0].numpy(), np.arange(start, start + LENGTH))
            p = find_peaks(y[0].numpy(), height=0.5)[0]
            if 0 < 9000 - start < LENGTH - 1:
                assert list(p) == [9000 - start]
            else:
                assert len(p) == 0
    assert len(starts) > 20                                      # the window really moves
    ds.aug_rng = None                                            # validation: fixed per window
    assert int(ds[0][0][0, 0]) == int(ds[0][0][0, 0])


def test_crop_off_reads_the_tiled_window(tmp_path):
    n = 18000
    rows = [dict(P=9000.0, Pn=np.nan, S=10000.0, Sn=np.nan)]
    ds = _dataset(tmp_path, rows, FS, n, waves=_ramp(1, n), crop_jitter=6000, crop_ids=[1])  # other dataset
    for idx, s in enumerate(ds.samples):
        assert int(ds[idx][0][0, 0]) == s["start"]


def _cache(tmp_path, ds, name):
    """
    Segment cache of a dataset (runs/cache_windows.write_split).

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary folder of the test.
    ds : dl.SeismoDataset
        Dataset.
    name : str
        Cache name.

    Returns
    -------
    str
        Cache prefix.
    """
    # Imported here: runs/ modules set the working directory when imported
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runs"))
    import cache_windows as cw
    prefix = str(tmp_path / name)
    cw.write_split(ds, prefix, channels=3, workers=1)

    return prefix


def test_segment_cache_gives_the_hdf5_values(tmp_path):
    n = 18000
    rows = [dict(P=9000.0 + 100 * i, Pn=np.nan, S=10000.0 + 100 * i, Sn=np.nan) for i in range(4)]
    waves = np.random.default_rng(1).standard_normal((4, 3, n)).astype(np.float32)
    kw = dict(waves=waves, crop_jitter=6000, crop_ids=[0], shift_prob=0.5)
    h5 = _dataset(tmp_path, rows, FS, n, **kw)
    prefix = _cache(tmp_path, h5, "windows_val")
    # The cache index holds the HDF5 path, so these use the same w.hdf5; they are
    # built before any window is read (the helper rewrites the file, h5py can't while it is open)
    cached = _dataset(tmp_path, rows, FS, n, cache_prefix=prefix, **kw)
    plain = _dataset(tmp_path, rows, FS, n, waves=waves, cache_prefix=prefix)   # no crop, same cache
    assert len(cached) == len(h5)
    for idx in range(len(h5)):                                   # validation rng: same draws on both
        xa, ya = h5[idx]
        xb, yb = cached[idx]
        np.testing.assert_array_equal(xa.numpy(), xb.numpy())
        np.testing.assert_array_equal(ya.numpy(), yb.numpy())
    # A cache built with the crop also serves a run without it
    ref = _dataset(tmp_path, rows, FS, n, waves=waves, fname="r.hdf5")
    for idx in range(len(ref)):
        assert plain.samples[idx]["start"] == ref.samples[idx]["start"]
        np.testing.assert_array_equal(plain[idx][0].numpy(), ref[idx][0].numpy())


def test_cache_without_the_crop_range_is_rejected(tmp_path):
    n = 18000
    rows = [dict(P=9000.0, Pn=np.nan, S=10000.0, Sn=np.nan)]
    prefix = _cache(tmp_path, _dataset(tmp_path, rows, FS, n), "windows_val")
    with pytest.raises(ValueError, match="jitter"):
        _dataset(tmp_path, rows, FS, n, cache_prefix=prefix, crop_jitter=6000, crop_ids=[0])


def test_old_cache_format_is_rejected(tmp_path):
    rows = [dict(P=1000.0, Pn=np.nan, S=3000.0, Sn=np.nan)]
    np.save(tmp_path / "old.npy", np.zeros((1, LENGTH, 3), dtype=np.float32))
    np.savez(tmp_path / "old_index.npz", start=np.array([0]), n=np.array([LENGTH]))
    with pytest.raises(ValueError, match="old"):
        _dataset(tmp_path, rows, FS, LENGTH, cache_prefix=str(tmp_path / "old"))


# =============================================================================
# CHANNEL ORDER (2026-11-21): EVERY DATASET FED ENZ
# =============================================================================
def _channel_waves(n_rows):
    """
    Traces whose channel c holds the constant c + 1, so the order is visible.

    Parameters
    ----------
    n_rows : int
        Number of traces.

    Returns
    -------
    numpy.ndarray
        Shape (n_rows, 3, LENGTH).
    """
    w = np.zeros((n_rows, 3, LENGTH), dtype=np.float32)
    for c in range(3):
        w[:, c, :] = c + 1

    return w


def _no_picks(n):
    """
    Pick rows without picks.

    Parameters
    ----------
    n : int
        Number of traces.

    Returns
    -------
    list of dict
        Pick columns per trace, all NaN.
    """
    rows = [dict(P=np.nan, Pn=np.nan, S=np.nan, Sn=np.nan) for _ in range(n)]

    return rows


def test_channel_perm():
    assert dl.channel_perm("ENZ") == (0, 1, 2)
    assert dl.channel_perm("ZNE") == (2, 1, 0)
    assert dl.channel_perm("zne") == (2, 1, 0)
    assert dl.channel_perm("NEZ") == (1, 0, 2)
    assert dl.channel_perm("12Z") == (0, 1, 2)
    assert dl.channel_perm("Z12") == (1, 2, 0)
    assert dl.channel_perm("134") is None
    assert dl.channel_perm("nan") is None
    assert dl.channel_perm("ZZE") is None


def test_zne_dataset_is_fed_enz(tmp_path):
    ds = _dataset(
        tmp_path,
        _no_picks(1),
        FS,
        LENGTH,
        waves=_channel_waves(1),
        spec={"component_order": "ZNE"},
    )
    seg, _ = ds.segment(0)
    # Stored Z, N, E = 1, 2, 3 -> fed E, N, Z = 3, 2, 1
    assert np.array_equal(seg[0], [3.0, 2.0, 1.0])


def test_no_order_given_keeps_the_stored_order(tmp_path):
    ds = _dataset(tmp_path, _no_picks(1), FS, LENGTH, waves=_channel_waves(1))
    assert ds.samples[0]["perm"] is None
    assert np.array_equal(ds.segment(0)[0][0], [1.0, 2.0, 3.0])


def test_component_col_per_trace_and_traces_without_z_skipped(tmp_path):
    rows = _no_picks(3)
    for r, o in zip(rows, ["ENZ", "134", "ZNE"]):
        r["comp"] = o
    ds = _dataset(
        tmp_path,
        rows,
        FS,
        LENGTH,
        waves=_channel_waves(3),
        spec={"component_col": "comp"},
    )
    by_key = {s["key"].split("$")[1].split(",")[0]: i for i, s in enumerate(ds.samples)}
    assert sorted(by_key) == ["0", "2"]                     # "134" has no Z: skipped
    assert np.array_equal(ds.segment(by_key["0"])[0][0], [1.0, 2.0, 3.0])
    assert np.array_equal(ds.segment(by_key["2"])[0][0], [3.0, 2.0, 1.0])


def test_component_spec_is_required():
    with pytest.raises(ValueError, match="component_order"):
        uc.component_spec({"name": "X"})
    assert uc.component_spec({"component_order": "ZNE"}) == {"component_order": "ZNE", "component_col": None}


def test_zscore_dead_channels_of_subnormals_give_zeros(tmp_path):
    # STEAD OKNC.AV_20180116135448_NO (2026-11-22): E and Z hold only +-1.4e-45;
    # StandardScaler turned them into NaN. Dead channels must give 0, live ones a z-score.
    rng = np.random.default_rng(0)
    waves = np.zeros((1, 3, LENGTH), dtype=np.float32)
    tiny = np.float32(1.4e-45)
    waves[0, 0] = rng.choice([-tiny, 0, tiny], LENGTH)
    waves[0, 1] = 500 * rng.standard_normal(LENGTH)
    waves[0, 2] = rng.choice([-tiny, 0, tiny], LENGTH)
    ds = _dataset(tmp_path, _no_picks(1), FS, LENGTH, waves=waves, scaler=StandardScaler())
    x, _ = ds[0]
    x = x.numpy()
    assert np.isfinite(x).all()
    assert np.array_equal(x[0], np.zeros(LENGTH)) and np.array_equal(x[2], np.zeros(LENGTH))
    assert abs(x[1].mean()) < 1e-5 and abs(x[1].std() - 1) < 1e-4
