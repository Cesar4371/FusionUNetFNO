"""
Test evaluation of every reported run, with the protocol frozen on
2026-11-17 in configs/fufno.yaml `evaluation`.

Three commands. `infer` needs the GPU and writes the candidate picks; `score`
only reads those files, so the tables can be redone without the GPU:

    python runs/eval_test.py check-annotate              # first: baseline windowing vs SeisBench annotate
    python runs/eval_test.py infer                       # validation + every test set, clean and augmented
    python runs/eval_test.py score                       # tables in results/test_eval/

    # quick check of the whole chain (minutes)
    python runs/eval_test.py infer --sets val STEAD --modes clean --max-windows 512 --out results/test_eval_quick
    python runs/eval_test.py score --out results/test_eval_quick

Runs: every job of evaluation.parts.stages (runs/plan.yaml) with weights/model_PS_<name>_<seed>.pth
(design, smoke and check runs are left out; --runs picks any run by name).

Data
  - val: the validation windows of training (same 75,000 windows, data.cache_dir).
    Used only to choose each run's thresholds.
  - Test sets (evaluation.sets): STEAD and ETHZ = split "test" of data.datasets;
    CEED, CREW and INSTANCE = the data.held_out files (every trace is test).
    Events shared with training/validation are skipped (splits/excluded_<set>.txt).
    At most evaluation.max_windows windows per set: a fixed random subset
    (SeismoDataset balance, rng = top-level seed), the same for every model.
  - Windows: 6000 samples tiled from the trace start; the last one is moved back
    to end at the trace end, so a pick in that overlap is in two windows and is
    scored in each. Sets in evaluation.tile_offset (ETHZ) start tiling at a fixed
    per-trace offset instead: every ETHZ P is 60.0 s after its trace start, so
    tiling from the start puts it on the last sample of a window (2026-11-18).
  - Modes: "clean" = real windows, no synthetic noise, multiples or poisoning
    (main tables). "aug" = the training augmentation, fixed per window
    (seed + index), so every model gets identical waveforms; synthetic multiples
    count as true picks.
  - True picks: each run of a P or S label above 0.5, at its maximum (to the
    nearest sample, <= 0.005 s), as runs/sb_baselines.picks_from_label.

Models (same z-scored windows as in training)
  - FUFNO: sigmoid of the P and S logits (a third output, if any, is not used).
  - PhaseNet, EQTransformer, GPD: the windowing of SeisBench `annotate`
    (version in the output), batched: the same crops, annotate_batch_pre,
    blinding and stacking, with the class defaults of `_annotate_args`
    (PhaseNet 3001 samples, overlap 1500, avg; EQTransformer 6000, blinding
    500/500, max; GPD 400 samples, stride 10, output at sample 200 + 10 i).
    `check-annotate` compares this with model.annotate().

Picks and scoring
  - Picks (every model, decided 2026-11-17): the SeisBench rule of
    WaveformModel.picks_from_annotations, i.e. obspy trigger_onset on at
    >= threshold, off below threshold / 2, one pick at the first maximum of each
    triggered segment. `infer` stores every local maximum >= peak_min with its
    height h and D (trigger_candidates), so `score` gets the exact picks at any
    threshold t: h >= t and D < t / 2. `check-annotate` compares these picks with
    picks_from_annotations on the annotate() output. (Until 2026-11-17:
    find_peaks with distance dmin = 0.5 s; GPD's saturated ~4 s plateaus gave
    several peaks per arrival.)
  - Edge rule (evaluation.margins): true and predicted picks count only within
    [margin, 60 s - margin) of the window; 5 s is the main table, 0 s keeps all.
    Picks are made on the whole window first, then the rule is applied.
  - One-to-one matching with |dt| <= tol, minimum total |dt| (Hungarian).
    Same-phase true picks are >= 2 s apart (data.pick_merge, data.min_shift),
    more than twice the largest tolerance, so each prediction is near at most one
    true pick and the matching is: every true pick with a prediction within tol
    is a TP, paired with its nearest one. `score` checks the gap and stops if
    it doesn't hold. Unmatched predictions are FP, unmatched true picks FN.
  - Threshold: per run, mode, margin and phase, the value of
    evaluation.thresholds with the best validation F1 at select_tol, used
    unchanged on every test set and tolerance.
  - AP: area under the precision-recall curve over thresholds peak_min..pr_max
    (step 0.01) plus pr_fine (0.995, 0.999), sum of (R_k - R_{k-1}) P_k from the
    highest threshold down.
  - Micro within a dataset (counts summed over its windows). "macro" = mean over
    the test sets of each run's value, then mean +- std (n - 1) over seeds.
  - No accuracy (no true negatives are defined).

Files in --out (default results/test_eval/)
  infer: <set>_<mode>.npz (true picks and candidates of every run), <set>_<mode>.json,
         <set>_stats.csv (clean: magnitude, distance, depth of each window)
  score: thresholds.csv, scores.csv (selected thresholds), pr_curves.csv (tol =
         select_tol), summary.csv (mean +- std over seeds), residuals.npz (pick
         errors of every TP: test sets, first margin, largest tolerance, selected
         threshold; key "mode|set|run|phase"), and a printed table.

The first submission's other tests (scenarios, length, overlap, examples,
figures) are in runs/eval_extra.py, which reads thresholds.csv from here.
"""
from datetime import datetime
from pathlib import Path
import platform
import argparse
import socket
import copy
import glob
import json
import time
import sys
import re

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common  # noqa: E402  (sets the working directory and sys.path)

from scipy.signal import find_peaks    # noqa: E402
import sb_baselines as bl              # noqa: E402
import utils.config as uc              # noqa: E402
import data.loader as dl               # noqa: E402
import pandas as pd                    # noqa: E402
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import yaml                            # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASELINES_CFG = Path(__file__).resolve().parent / "baselines.yaml"
PHASES = ("P", "S")
PICK_CHECK_THRS = (0.1, 0.3, 0.5, 0.7, 0.9, 0.99)        # check-annotate: thresholds of the pick comparison
MODES = ("clean", "aug")
GPD_CHUNK = 65536                      # GPD sub-windows per forward pass
PORTED_CHUNK = 16                      # ARRU / EPick windows per forward pass: EPick's last attention is 6000 x 6000
                                       # per window and head (~0.29 GB), so a batch of 128 needs ~37 GB (2026-12-08)
SHARED = ("n_windows", "length", "fs", "groups") + tuple(f"true_{p}_{q}" for p in PHASES for q in ("win", "pos"))


# =============================================================================
# RUNS
# =============================================================================
def _parse_part(text):
    """
    --part K/N (runs/run_queue.parse_part).

    Parameters
    ----------
    text : str
        "K/N".

    Returns
    -------
    tuple of int
        (K, N).
    """
    import run_queue as rq

    return rq.parse_part(text)


def stage_jobs(cfg):
    """
    Every job of evaluation.parts.stages (runs/plan.yaml, run_queue order).

    Parameters
    ----------
    cfg : dict
        Configuration.

    Returns
    -------
    list of tuple
        (name, seed, ...) per job.
    """
    import run_queue as rq
    plan = yaml.safe_load((rq.HERE / "plan.yaml").read_text())
    jobs = [j for st in cfg["evaluation"]["parts"]["stages"] for j in rq.jobs_of(st, plan, cfg)]

    return jobs


def base_name(name):
    """
    Run name without its "-<tag>" (e.g. phasenet-shift-crop -> phasenet).

    Parameters
    ----------
    name : str
        Run name.

    Returns
    -------
    str
        Name before the first "-".
    """
    base = name.split("-")[0]

    return base


def find_runs(cfg):
    """
    (name, seed) of every job of evaluation.parts.stages that has weights in weights/
    (2026-11-29: was every untagged model_PS_*.pth, which left out the -shift-crop retrain).

    Parameters
    ----------
    cfg : dict
        Configuration.

    Returns
    -------
    list of tuple
        (name, seed) per run.
    """
    runs = []
    for name, seed, *_ in stage_jobs(cfg):
        if (name, seed) not in runs and Path(f"{common.WEIGHTS}model_PS_{name}_{seed}.pth").exists():
            runs.append((name, seed))

    return runs


def variant_of(cfg, base_ch):
    """
    Name of the model variant with the given base channels.

    Parameters
    ----------
    cfg : dict
        Configuration (variants).
    base_ch : int
        Base channels.

    Returns
    -------
    str
        Variant name.
    """
    for k, v in cfg["variants"].items():
        if v["base_ch"] == base_ch:
            return k
    raise ValueError(f"No variant with base_ch={base_ch}")


def load_run(cfg, bcfg, name, seed):
    """
    Model of one run, in eval mode on DEVICE.

    Parameters
    ----------
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    name : str
        Run name without seed.
    seed : int
        Seed.

    Returns
    -------
    kind : str
        'fufno' or the baseline name.
    model : torch.nn.Module
        Model in eval mode on DEVICE.
    """
    state = torch.load(f"{common.WEIGHTS}model_PS_{name}_{seed}.pth", map_location="cpu")
    if base_name(name) in bl.NAMES:
        kind = base_name(name)
        model = bl.build_model(kind, bcfg)
    else:
        m = re.fullmatch(r"(\d+)_(.+)", name)
        if m is None:
            raise ValueError(f"Can't parse run name: {name}")
        run_cfg = copy.deepcopy(cfg)
        run_cfg["model"]["use_aux_head"] = any(k.startswith("outN.") for k in state)
        kind = "fufno"
        model = uc.build_model(
            run_cfg,
            variant=variant_of(cfg, int(m.group(1))),
            ablation=m.group(2).split("-")[0],     # "-<tag>" (e.g. -shift) is not part of the ablation
        )
    model.load_state_dict(state)

    return kind, model.to(DEVICE).eval()


def part_runs(cfg, part):
    """
    Runs of --part K/N: the training division (runs/run_queue.py <evaluation.parts.stages>
    --part K/N, same round-robin over the same plan.yaml jobs), then evaluation.parts.moved
    (runs retrained on another machine, e.g. 12_aux_head_42).

    Parameters
    ----------
    cfg : dict
        Configuration (evaluation.parts).
    part : tuple of int
        (K, N).

    Returns
    -------
    set of str
        Runs "<name>_<seed>" of the part.
    """
    pc = cfg["evaluation"]["parts"]
    jobs = stage_jobs(cfg)
    k, n = part
    mine = {f"{name}_{seed}" for i, (name, seed, _, _) in enumerate(jobs) if i % n == k - 1}
    in_stages = {f"{name}_{seed}" for name, seed, _, _ in jobs}
    for run, kk in (pc.get("moved") or {}).items():
        if run not in in_stages:          # entry of other stages (12_aux_head_42 is not a reported_aug run)
            continue
        if kk == k:
            mine.add(run)
        else:
            mine.discard(run)

    return mine


def load_models(cfg, bcfg, part=None, only=None):
    """
    Models of every reported run, of one part, or of the given runs.

    Parameters
    ----------
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    part : tuple of int, optional
        (K, N) of --part. Default is None.
    only : list of str, optional
        Run names "<name>_<seed>" (e.g. 12_full-shift_42) instead of every
        reported run (2026-11-20). Default is None.

    Returns
    -------
    dict
        "<name>_<seed>" -> (kind, model).
    """
    if only:
        runs = []
        for r in only:
            name, seed = r.rsplit("_", 1)
            if not Path(f"{common.WEIGHTS}model_PS_{name}_{seed}.pth").exists():
                sys.exit(f"No weights for {r}")
            runs.append((name, int(seed)))
        part = None
    else:
        runs = find_runs(cfg)
    if part is not None:
        mine = part_runs(cfg, part)
        missing = sorted(mine - {f"{nm}_{sd}" for nm, sd in runs})
        if missing:
            sys.exit(f"part {part[0]}/{part[1]}: no weights for {', '.join(missing)}")
        runs = [(nm, sd) for nm, sd in runs if f"{nm}_{sd}" in mine]
        print(f"part {part[0]}/{part[1]}: {len(runs)} runs (training division)", flush=True)
    if not runs:
        sys.exit("No runs found in weights/.")
    models = {f"{name}_{seed}": load_run(cfg, bcfg, name, seed) for name, seed in runs}
    print(f"{len(models)} runs: {', '.join(models)}; device {DEVICE}; "
          f"TF32 conv {torch.backends.cudnn.allow_tf32}, matmul {torch.backends.cuda.matmul.allow_tf32}", flush=True)

    return models


# =============================================================================
# PROBABILITY CURVES
# =============================================================================
def window_offsets(n, in_samples, overlap):
    """
    Crop starts of SeisBench WaveformModel._cut_fragments_array.

    Parameters
    ----------
    n : int
        Trace length, in samples.
    in_samples : int
        Crop length, in samples.
    overlap : float
        Overlap in samples, or a fraction of in_samples if < 1.

    Returns
    -------
    list of int
        Crop starts; the last crop ends at the trace end.
    """
    if overlap < 1:
        overlap = int(overlap * in_samples)
    offsets = list(range(0, n - in_samples + 1, in_samples - overlap))
    if offsets[-1] + in_samples < n:
        offsets.append(n - in_samples)

    return offsets


def window_curves(model, x, chunk=None):
    """
    PhaseNet / EQTransformer / ARRU / EPick: crops, annotate_batch_pre, blinding
    and stacking of annotate.

    Parameters
    ----------
    model : seisbench.models.WaveformModel
        Baseline in eval mode.
    x : torch.Tensor
        Windows, shape (B, 3, N).
    chunk : int, optional
        Windows per forward pass (None = whole batch); eval mode, so the result
        doesn't depend on it. Default is None.

    Returns
    -------
    curve : numpy.ndarray
        P and S curves, shape (B, 2, N).
    first_step : tuple of int
        (0, 1): one value per sample.
    """
    args = model._annotate_args
    n, ins = x.shape[-1], model.in_samples
    pre, post = args["blinding"][1] if "blinding" in args else (0, 0)
    labels = list(model.labels)
    idx = [labels.index(p) for p in PHASES]
    offsets = window_offsets(n, ins, args["overlap"][1])

    # Crops, with blinding, on a stack of NaN
    stack = torch.full((len(offsets), x.shape[0], 2, n), float("nan"), device=x.device)
    for i, o in enumerate(offsets):
        crop = model.annotate_batch_pre(x[..., o:o + ins], {})
        if chunk is None:
            out = model(crop)
        else:
            out = torch.cat([model(crop[j:j + chunk]) for j in range(0, crop.shape[0], chunk)])
        if isinstance(out, (tuple, list)):                # EQTransformer: detection, P, S
            out = torch.stack(out, dim=1)
        out = out[:, idx].float()
        if pre > 0:
            out[..., :pre] = float("nan")
        if post > 0:
            out[..., -post:] = float("nan")
        stack[i, ..., o:o + ins] = out

    # Stacking
    if args["stacking"][1] == "avg":
        curve = torch.nanmean(stack, dim=0)
    else:
        curve = torch.where(torch.isnan(stack), float("-inf"), stack).amax(dim=0)
        curve[torch.isinf(curve)] = float("nan")

    return curve.cpu().numpy(), (0, 1)


def gpd_curves(model, x):
    """
    GPD: one prediction every `stride` samples for the 400-sample window around it.

    Parameters
    ----------
    model : seisbench.models.GPD
        GPD in eval mode.
    x : torch.Tensor
        Windows, shape (B, 3, N).

    Returns
    -------
    curve : numpy.ndarray
        P and S curves, shape (B, 2, L).
    first_step : tuple of int
        (pred_sample, stride).
    """
    stride = model._annotate_args["stride"][1]
    ins = model.in_samples
    ps = model.pred_sample if isinstance(model.pred_sample, int) else model.pred_sample[1]
    labels = list(model.labels)
    idx = [labels.index(p) for p in PHASES]
    b, c, _ = x.shape
    win = x.unfold(-1, ins, stride)                       # (B, C, L, ins)
    L = win.shape[2]
    win = win.permute(0, 2, 1, 3).reshape(b * L, c, ins)
    out = torch.cat([
        model(model.annotate_batch_pre(win[i:i + GPD_CHUNK], {}))
        for i in range(0, win.shape[0], GPD_CHUNK)
    ])
    curve = out.reshape(b, L, -1)[..., idx].permute(0, 2, 1).float()

    return curve.cpu().numpy(), (ps, stride)


def curves(kind, model, x):
    """
    P and S curves of any model.

    Parameters
    ----------
    kind : str
        'fufno' or the baseline name.
    model : torch.nn.Module
        Model in eval mode.
    x : torch.Tensor
        Windows, shape (B, 3, N).

    Returns
    -------
    curve : numpy.ndarray
        P and S curves, shape (B, 2, L).
    first_step : tuple of int
        (first, step): curve index i is window sample first + step * i.
    """
    if kind == "fufno":
        return torch.sigmoid(model(x)[:, :2]).float().cpu().numpy(), (0, 1)
    if kind == "gpd":
        return gpd_curves(model, x)

    return window_curves(model, x, PORTED_CHUNK if kind in bl.PORTED else None)


# =============================================================================
# DATA
# =============================================================================
def waveforms_path(metadata_path):
    """
    Waveform file next to a metadata file (metadata*.csv -> waveforms*.hdf5).

    Parameters
    ----------
    metadata_path : str
        Metadata CSV.

    Returns
    -------
    str
        HDF5 file.
    """
    p = Path(metadata_path)
    h = p.parent / p.name.replace("metadata", "waveforms").replace(".csv", ".hdf5")
    if not h.exists():
        raise FileNotFoundError(f"No waveform file {h} for {p}")

    return str(h)


def set_mode(ds, mode):
    """
    Turns the synthetic augmentation off for "clean"; keeps it for "aug".

    Parameters
    ----------
    ds : SeismoDataset
        Dataset.
    mode : str
        "clean" or "aug".

    Returns
    -------
    SeismoDataset
        The same dataset.
    """
    if mode == "clean":
        ds.noise_prob = ds.multiple_prob = ds.poison_prob = 0.0
    elif mode != "aug":
        raise ValueError(f"Unknown mode: {mode}")

    return ds


def val_dataset(cfg, mode):
    """
    The validation windows of training (runs/run_common.make_datasets).

    Parameters
    ----------
    cfg : dict
        Configuration.
    mode : str
        "clean" or "aug".

    Returns
    -------
    ds : SeismoDataset
        Validation dataset.
    groups : list of str
        Dataset name per window.
    """
    dt, tr = cfg["data"], cfg["training"]
    total = dt["max_samples"]
    n_train = int(tr["split"]["train_frac"] * total)
    cached = dt.get("cache_dir") is not None
    ds = dl.SeismoDataset(
        **common.dataset_kwargs(cfg),
        split="val",
        max_samples=total - n_train,
        edge_labels=False,
        cache_prefix=common.cache_prefix(cfg, "val") if cached else None,
    )
    names = [d["name"] for d in dt["datasets"]]

    return set_mode(ds, mode), [names[s["dataset_id"]] for s in ds.samples]


def test_dataset(cfg, name, mode, max_windows):
    """
    Windows of one test set.

    Parameters
    ----------
    cfg : dict
        Configuration.
    name : str
        Test set (data.datasets split "test", or data.held_out).
    mode : str
        "clean" or "aug".
    max_windows : int or None
        At most this many windows (fixed random subset).

    Returns
    -------
    ds : SeismoDataset
        Test dataset.
    groups : list of str
        Set name per window.
    """
    dt, ev = cfg["data"], cfg["evaluation"]
    entry = next((d for d in dt["datasets"] if d["name"] == name), None)
    held = dt.get("held_out", {}).get(name)
    if held:                                              # test-only files: every trace is test
        spec = dict(entry if entry is not None else ev["specs"][name])
        metas, hdf5, split = list(held), [waveforms_path(p) for p in held], None
    elif entry is not None:
        spec = dict(entry)
        metas = spec["metadata"] if isinstance(spec["metadata"], list) else [spec["metadata"]]
        hdf5 = spec["hdf5"] if isinstance(spec["hdf5"], list) else [spec["hdf5"]]
        split = "test"
    else:
        raise ValueError(f"Test set {name} is neither in data.datasets nor in data.held_out")

    # Metadata tables and sampling rate column
    tables = [pd.read_csv(m, low_memory=False) for m in metas]
    fs_col = spec.get("fs_col")
    if spec.get("dt_col"):                                # e.g. INSTANCE: sampling interval only
        for t in tables:
            t["_fs_from_dt"] = np.round(1.0 / t[spec["dt_col"]].to_numpy(dtype=float), 6)
        fs_col = "_fs_from_dt"

    datasets = [{
        "hdf5": hdf5,
        "metadata": tables,
        "length": spec["length"],
        "traces": spec["traces"],
        "fs_col": fs_col,
        "cols": spec["cols"],
        **uc.component_spec(dict(spec, name=name)),
    }]
    kw = common.dataset_kwargs(
        cfg,
        datasets=datasets,
        excluded_events=uc.load_excluded([name]),
        balance=[1.0],
    )
    offset = (ev.get("tile_offset") or {}).get(name)     # ETHZ: P is 60.0 s after every trace start
    ds = dl.SeismoDataset(
        **kw,
        split=split,
        max_samples=max_windows or 10**12,
        edge_labels=False,
        tile_offset=None if offset is None else tuple(int(v) for v in offset),
    )

    return set_mode(ds, mode), [name] * len(ds)


def loader_of(cfg, ds, batch_size):
    """
    Eval loader: fixed augmentation, no shuffle. Each loader is read once, so its
    workers end with the pass (persistent workers of every new loader stayed alive:
    "Too many open files" after ~20 loaders in eval_extra.py, 2026-11-17).

    Parameters
    ----------
    cfg : dict
        Configuration.
    ds : SeismoDataset
        Dataset.
    batch_size : int
        Batch size.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader without shuffle.
    """
    g = torch.Generator().manual_seed(cfg["seed"])
    c = copy.deepcopy(cfg)
    c["loader"]["persistent_workers"] = False
    loader = common.make_loaders(c, ds, ds, batch_size, g)[1]

    return loader


# =============================================================================
# INFERENCE
# =============================================================================
def _nearest_higher_valley(h, v, strict):
    """
    For each peak j (in scan order), the lowest valley between j and the nearest
    earlier peak a with h[a] >= h[j] (strict=False) or h[a] > h[j] (strict=True);
    -inf if there is none. v[i] = curve minimum between peaks i and i + 1.
    Monotonic stack: entries [height, lowest valley from it to the next entry].

    Parameters
    ----------
    h : list of float
        Peak heights.
    v : list of float
        Valleys between consecutive peaks.
    strict : bool
        Higher means > (True) or >= (False).

    Returns
    -------
    list of float
        Lowest valley per peak.
    """
    out = [float("-inf")] * len(h)
    stack = []
    for j, hj in enumerate(h):
        if stack:
            stack[-1][1] = v[j - 1]                       # the top is peak j - 1
            cur = float("inf")
            while stack and (stack[-1][0] <= hj if strict else stack[-1][0] < hj):
                cur = min(cur, stack.pop()[1])
            if stack:
                stack[-1][1] = min(stack[-1][1], cur)
                out[j] = stack[-1][1]
        stack.append([hj, float("inf")])

    return out


def trigger_candidates(c, peak_min):
    """
    Candidates for the SeisBench trigger rule (WaveformModel.picks_from_annotations:
    obspy trigger_onset on at >= thr, off below thr / 2, one pick at np.argmax of
    each triggered segment).

    Every local maximum >= peak_min is a candidate (a flat top at its first sample,
    as np.argmax; the curve ends count, padded with -1). D is the curve minimum
    between the peak and the nearest higher peak (an equal one to the left counts
    as higher, as np.argmax keeps the first), the higher of the two sides; -inf if
    no peak is higher. At a threshold t the peak is a pick if h >= t and D < t / 2:
    otherwise it shares a triggered segment with a higher peak, which is that
    segment's pick.

    Parameters
    ----------
    c : numpy.ndarray
        Probability curve of one phase.
    peak_min : float
        Lowest candidate height.

    Returns
    -------
    pos : numpy.ndarray
        Curve indices of the candidates.
    h : numpy.ndarray
        Heights.
    D : numpy.ndarray
        Valley to the nearest higher peak.
    """
    pk, pr = find_peaks(np.concatenate(([-1.0], c, [-1.0])), height=peak_min, plateau_size=1)
    pos = pr["left_edges"] - 1
    h = pr["peak_heights"]
    if len(pos) < 2:
        return pos, h, np.full(len(pos), -np.inf)
    v = np.minimum.reduceat(c, pos)[:-1]                  # min of c[pos[i]:pos[i + 1]]
    hl, vl = h.tolist(), v.tolist()
    left = _nearest_higher_valley(hl, vl, strict=False)
    right = _nearest_higher_valley(hl[::-1], vl[::-1], strict=True)[::-1]

    return pos, h, np.maximum(left, right)


def is_pick(h, d, t):
    """
    Trigger rule at threshold t (see trigger_candidates).

    Parameters
    ----------
    h : numpy.ndarray
        Candidate heights.
    d : numpy.ndarray
        Candidate D values.
    t : float
        Threshold.

    Returns
    -------
    numpy.ndarray
        True for the candidates that are picks.
    """
    pick = (h >= t) & (d < t / 2)

    return pick


def check_pick_rule(ev):
    """
    Stops unless evaluation.pick_rule is 'trigger' (the only rule implemented).

    Parameters
    ----------
    ev : dict
        Evaluation settings.
    """
    if ev.get("pick_rule") != "trigger":
        raise ValueError(f"evaluation.pick_rule is {ev.get('pick_rule')!r}; only 'trigger' is implemented")


def new_store(run_names):
    """
    Empty true-pick and candidate lists (filled by add_true / add_candidates).

    Parameters
    ----------
    run_names : iterable of str
        Runs.

    Returns
    -------
    true : dict
        phase -> (windows, positions).
    cand : dict
        (run, phase) -> (windows, positions, heights, D).
    """
    true = {p: ([], []) for p in PHASES}
    cand = {(k, p): ([], [], [], []) for k in run_names for p in PHASES}

    return true, cand


def add_true(true, lab, w):
    """
    Adds the true picks of a batch of P/S labels; window index w + b.

    Parameters
    ----------
    true : dict
        True-pick store (new_store).
    lab : numpy.ndarray
        P and S labels, shape (B, 2, N).
    w : int
        Index of the first window of the batch.
    """
    for b in range(lab.shape[0]):
        for j, p in enumerate(PHASES):
            t = bl.picks_from_label(lab[b, j])
            true[p][0].extend([w + b] * len(t))
            true[p][1].extend(t)


def add_candidates(cand, k, c, first, step, w, peak_min):
    """
    Adds the trigger-rule candidates of curves of run k; window index w + b.

    Parameters
    ----------
    cand : dict
        Candidate store (new_store).
    k : str
        Run.
    c : numpy.ndarray
        P and S curves, shape (B, 2, L).
    first, step : int
        Curve index i is window sample first + step * i.
    w : int
        Index of the first window of the batch.
    peak_min : float
        Lowest candidate height.
    """
    c = np.nan_to_num(c, nan=0.0)
    for b in range(c.shape[0]):
        for j, p in enumerate(PHASES):
            pk, hk, dk = trigger_candidates(c[b, j], peak_min)
            cw, cp, ch, cd = cand[(k, p)]
            cw.extend([w + b] * len(pk))
            cp.extend((first + step * pk).tolist())
            ch.extend(hk.tolist())
            cd.extend(dk.tolist())


def store_arrays(
    true,
    cand,
    run_names,
    n_windows,
    length,
    fs,
    groups,
):
    """
    The arrays of a <set>_<mode>.npz file (read by evaluate_file / phase_counts).

    Parameters
    ----------
    true : dict
        True-pick store.
    cand : dict
        Candidate store.
    run_names : iterable of str
        Runs.
    n_windows : int
        Number of windows.
    length : int
        Window length, in samples.
    fs : float
        Sampling rate, in Hz.
    groups : list of str
        Group (dataset) of each window.

    Returns
    -------
    dict
        Arrays to save.
    """
    arrays = {
        "n_windows": np.array(n_windows),
        "length": np.array(length),
        "fs": np.array(fs),
        "groups": np.array(groups),
        "runs": np.array(list(run_names)),
    }
    for p in PHASES:
        arrays[f"true_{p}_win"] = np.array(true[p][0], dtype=np.int64)
        arrays[f"true_{p}_pos"] = np.array(true[p][1], dtype=np.float64)
        for k in run_names:
            cw, cp, ch, cd = cand[(k, p)]
            arrays[f"{k}__{p}_win"] = np.array(cw, dtype=np.int64)
            arrays[f"{k}__{p}_pos"] = np.array(cp, dtype=np.float64)
            arrays[f"{k}__{p}_h"] = np.array(ch, dtype=np.float64)
            arrays[f"{k}__{p}_D"] = np.array(cd, dtype=np.float64)

    return arrays


def run_info(ev, **kw):
    """
    Software and machine record written next to every result file.

    Parameters
    ----------
    ev : dict
        Evaluation settings.
    **kw
        Other entries of the record.

    Returns
    -------
    dict
        Record.
    """
    import seisbench
    info = dict(
        **kw,
        host=socket.gethostname(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        python=platform.python_version(),
        torch=torch.__version__,
        seisbench=seisbench.__version__,
        evaluation=ev,
        tf32=dict(conv=torch.backends.cudnn.allow_tf32, matmul=torch.backends.cuda.matmul.allow_tf32),
        finished=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
    )

    return info


def window_stats(ds, groups):
    """
    Magnitude, distance (km; CREW: degrees, see evaluation.bins.deg_to_km) and depth (km)
    of each window.

    Parameters
    ----------
    ds : SeismoDataset
        Dataset.
    groups : list of str
        Dataset name per window.

    Returns
    -------
    pandas.DataFrame
        One row per window.
    """
    st = pd.DataFrame(ds.stats)[["magnitude", "distance", "depth"]]
    st.insert(0, "dataset", groups)

    return st


def infer(args, cfg, bcfg):
    """
    True picks and trigger-rule candidates of every run on every set and mode.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (sets, modes, max_windows, part, runs, out).
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    """
    ev = cfg["evaluation"]
    check_pick_rule(ev)
    fs, n = cfg["data"]["fs"], cfg["data"]["length"]
    models = load_models(cfg, bcfg, args.part, args.runs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_windows = ev["max_windows"] if args.max_windows is None else args.max_windows

    for set_name in args.sets:
        for mode in args.modes:
            t0 = time.time()

            # Windows
            if set_name == "val":
                ds, groups = val_dataset(cfg, mode)
                if args.max_windows is not None:
                    ds.samples, ds.stats = ds.samples[:max_windows], ds.stats[:max_windows]
                    if ds.cache_len is not None:
                        ds.cache_len = ds.cache_len[:max_windows]
                    groups = groups[:max_windows]
            else:
                ds, groups = test_dataset(cfg, set_name, mode, max_windows)
            print(f"\n{set_name} {mode}: {len(ds)} windows", flush=True)
            if mode == "clean":                           # magnitude / distance / depth (figures)
                window_stats(ds, groups).to_csv(out_dir / f"{set_name}_stats.csv", index=False)

            # True picks and candidates
            true, cand = new_store(models)
            w = 0
            with torch.inference_mode():
                for x, y in loader_of(cfg, ds, ev["batch_size"]):
                    lab = y[:, :2].numpy()
                    add_true(true, lab, w)
                    x = x.to(DEVICE, non_blocking=True)
                    for k, (kind, model) in models.items():
                        c, (first, step) = curves(kind, model, x)
                        add_candidates(cand, k, c, first, step, w, ev["peak_min"])
                    w += lab.shape[0]
            if w != len(ds):
                raise RuntimeError(f"Loader gave {w} windows, expected {len(ds)}")

            # Files
            arrays = store_arrays(true, cand, models, w, n, fs, groups)
            np.savez_compressed(out_dir / f"{set_name}_{mode}.npz", **arrays)
            info = run_info(
                ev,
                set=set_name,
                mode=mode,
                windows=w,
                max_windows=max_windows,
                runs=list(models),
                minutes=round((time.time() - t0) / 60, 1),
            )
            (out_dir / f"{set_name}_{mode}.json").write_text(json.dumps(info, indent=1))
            print(f"wrote {out_dir / f'{set_name}_{mode}.npz'} ({info['minutes']} min)", flush=True)


# =============================================================================
# SCORES
# =============================================================================
def pr_grid(ev):
    """
    Ascending thresholds: peak_min..pr_max in steps of 0.01, then evaluation.pr_fine.

    Parameters
    ----------
    ev : dict
        Evaluation settings.

    Returns
    -------
    numpy.ndarray
        Threshold grid.
    """
    base = np.round(np.arange(ev["peak_min"], ev["pr_max"] + 0.001, 0.01), 2)
    fine = np.array(sorted(t for t in ev.get("pr_fine", []) if t > base[-1] + 1e-9), dtype=float)
    grid = np.concatenate([base, fine])

    return grid


def phase_counts(
    f,
    run,
    p,
    gid,
    n_groups,
    lo,
    hi,
    grid,
    tols,
    fs,
    max_gap_tol,
):
    """
    Pick counts per group of one run and phase, at every threshold and tolerance.

    Parameters
    ----------
    f : dict
        Arrays of a <set>_<mode>.npz file.
    run : str
        Run.
    p : str
        Phase.
    gid : numpy.ndarray
        Group index of each window.
    n_groups : int
        Number of groups.
    lo, hi : float
        Edge rule: picks count only in [lo, hi), in samples.
    grid : numpy.ndarray
        Thresholds.
    tols : list of float
        Tolerances, in samples.
    fs : float
        Sampling rate, in Hz.
    max_gap_tol : float
        Largest tolerance, in samples (checks the one-to-one shortcut).

    Returns
    -------
    n_true : numpy.ndarray
        True picks, shape (G,).
    n_pred : numpy.ndarray
        Predicted picks, shape (G, T).
    tp : numpy.ndarray
        True positives, shape (G, K, T).
    res : dict
        (k, t) -> (group, dt in s) of the matched picks.
    """
    # True picks inside the edge rule
    tw, tpos = f[f"true_{p}_win"], f[f"true_{p}_pos"]
    keep = (tpos >= lo) & (tpos < hi)
    tw, tpos = tw[keep], tpos[keep]

    # The one-to-one rule below needs same-phase true picks > 2 * tol apart
    o = np.lexsort((tpos, tw))
    same = np.diff(tw[o]) == 0
    if same.any() and np.diff(tpos[o])[same].min() <= 2 * max_gap_tol:
        raise RuntimeError(f"{p} true picks closer than {2 * max_gap_tol} samples in one window: "
                           "the matching shortcut doesn't hold")

    # Candidates: picks first, then the edge rule
    if f"{run}__{p}_D" not in f:
        raise RuntimeError(f"{run} {p}: no trigger-rule data (key '{run}__{p}_D'); this file was written "
                           "by the old find_peaks rule, run `infer` again")
    pw, ppos, ph, pd_ = (
        f[f"{run}__{p}_win"],
        f[f"{run}__{p}_pos"],
        f[f"{run}__{p}_h"],
        f[f"{run}__{p}_D"],
    )
    keep = (ppos >= lo) & (ppos < hi)
    pw, ppos, ph, pd_ = pw[keep], ppos[keep], ph[keep], pd_[keep]

    n_true = np.bincount(gid[tw], minlength=n_groups)
    n_pred = np.stack(
        [np.bincount(gid[pw[is_pick(ph, pd_, t)]], minlength=n_groups) for t in grid],
        axis=1,
    )

    # Pairs (true i, prediction j) in the same window with |dt| <= largest tol
    tdf = pd.DataFrame({"w": tw, "i": np.arange(len(tw))})
    pdf = pd.DataFrame({"w": pw, "j": np.arange(len(pw))})
    pairs = tdf.merge(pdf, on="w")
    i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
    d = ppos[j] - tpos[i]
    near = np.abs(d) <= max(tols)
    i, j, d = i[near], j[near], d[near]
    ad, h, dd_ = np.abs(d), ph[j], pd_[j]
    o = np.lexsort((ad, i))                               # per true pick, nearest prediction first
    i, d, ad, h, dd_ = i[o], d[o], ad[o], h[o], dd_[o]

    # True positives and residuals at every tolerance and threshold
    tp = np.zeros((n_groups, len(tols), len(grid)), dtype=np.int64)
    res = {}
    for k, tol in enumerate(tols):
        for t_i, t in enumerate(grid):
            ok = is_pick(h, dd_, t) & (ad <= tol)
            ii, dd = i[ok], d[ok]
            first = np.ones(len(ii), dtype=bool)
            first[1:] = ii[1:] != ii[:-1]                 # nearest valid prediction of each true pick
            g = gid[tw[ii[first]]]
            tp[:, k, t_i] = np.bincount(g, minlength=n_groups)
            res[(k, t_i)] = (g, dd[first] / fs)

    return n_true, n_pred, tp, res


def prf(tp, n_pred, n_true):
    """
    Precision, recall and F1 from the counts (0 where a count is 0).

    Parameters
    ----------
    tp : array_like
        True positives.
    n_pred : array_like
        Predicted picks.
    n_true : array_like
        True picks.

    Returns
    -------
    p, r, f : numpy.ndarray
        Precision, recall and F1.
    """
    p = np.divide(tp, n_pred, out=np.zeros(np.shape(tp), dtype=float), where=np.asarray(n_pred) > 0)
    r = np.divide(tp, n_true, out=np.zeros(np.shape(tp), dtype=float), where=np.asarray(n_true) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(np.shape(tp), dtype=float), where=(p + r) > 0)

    return p, r, f


def average_precision(prec, rec, n_pred):
    """
    Sum of (R_k - R_{k-1}) P_k from the highest threshold down.

    Parameters
    ----------
    prec, rec : numpy.ndarray
        Precision and recall over ascending thresholds.
    n_pred : numpy.ndarray
        Predicted picks per threshold (precision 1 where there are none).

    Returns
    -------
    float
        Average precision.
    """
    ap, r_prev = 0.0, 0.0
    for k in range(len(prec) - 1, -1, -1):
        p = prec[k] if n_pred[k] > 0 else 1.0
        ap += (rec[k] - r_prev) * p
        r_prev = rec[k]

    return ap


def evaluate_file(f, ev, margins, grid):
    """
    Counts of every run, margin and phase of one file.

    Parameters
    ----------
    f : dict
        Arrays of a <set>_<mode>.npz file.
    ev : dict
        Evaluation settings (tolerances).
    margins : list of float
        Edge margins, in s.
    grid : numpy.ndarray
        Thresholds.

    Returns
    -------
    dict
        (run, margin_s, phase) -> (groups, n_true, n_pred, tp, res).
    """
    fs, n = float(f["fs"]), int(f["length"])
    groups = list(dict.fromkeys(f["groups"].tolist()))
    gid = np.array([groups.index(g) for g in f["groups"].tolist()])
    tols = [t * fs for t in ev["tolerances"]]
    out = {}
    for run in f["runs"].tolist():
        for m in margins:
            lo, hi = m * fs, n - m * fs
            for p in PHASES:
                out[(run, m, p)] = (groups, *phase_counts(
                    f,
                    run,
                    p,
                    gid,
                    len(groups),
                    lo,
                    hi,
                    grid,
                    tols,
                    fs,
                    max(tols),
                ))

    return out


def print_table(summ, sets, margins, ev):
    """
    Prints the F1 table: clean, main margin, select_tol.

    Parameters
    ----------
    summ : pandas.DataFrame
        Summary (mean +- std over seeds).
    sets : list of str
        Test sets.
    margins : list of float
        Edge margins; the first is the main one.
    ev : dict
        Evaluation settings (select_tol).
    """
    m0 = margins[0]
    tab = summ[(summ["mode"] == "clean") & (summ["margin"] == m0) & (summ["tol"] == ev["select_tol"])]
    if tab.empty:
        return
    cols = [s for s in sets if s in set(tab["set"])] + ["macro"]
    print(f"\nF1 mean +- std over seeds (clean, margin {m0:g} s, tol {ev['select_tol']} s, "
          f"thresholds from validation)")
    for p in PHASES:
        print(f"\n{p}: " + f"{'model':22s}" + "".join(f"{c:>17s}" for c in cols))
        tp_ = tab[tab["phase"] == p]
        for model in sorted(tp_["model"].unique()):
            r = tp_[tp_["model"] == model].set_index("set")
            cells = ""
            for c in cols:
                if c in r.index:
                    sd = r.loc[c, "f1_std"]
                    cells += (f"{r.loc[c, 'f1_mean']:>10.3f}  (n=1)" if np.isnan(sd)
                              else f"{r.loc[c, 'f1_mean']:>10.3f} +-{sd:.3f}")
                else:
                    cells += f"{'':>17s}"
            print(f"   {model:22s}{cells}")


def score(args, cfg):
    """
    Thresholds on validation, scores on every set, summary over seeds and the
    printed table.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (out).
    cfg : dict
        Configuration.
    """
    ev = cfg["evaluation"]
    check_pick_rule(ev)
    out_dir = Path(args.out)
    grid = pr_grid(ev)
    thr_idx = [int(np.argmin(np.abs(grid - t))) for t in ev["thresholds"]]
    if not all(np.isclose(grid[thr_idx], ev["thresholds"])):
        raise ValueError("evaluation.thresholds must be on the PR grid (0.01 steps from peak_min, plus pr_fine)")
    k_sel = ev["tolerances"].index(ev["select_tol"])
    margins = ev["margins"]
    sets = [
        s for s in ev["sets"]
        if (out_dir / f"{s}_clean.npz").exists() or (out_dir / f"{s}_aug.npz").exists()
    ]
    rows, pr_rows, thr_rows = [], [], []
    residuals = {}                 # "mode|set|run|phase" -> pick time error (s) of every TP, for histograms

    for mode in MODES:
        vf = out_dir / f"val_{mode}.npz"
        if not vf.exists():
            print(f"skip {mode}: no {vf}")
            continue
        val = evaluate_file(dict(np.load(vf)), ev, margins, grid)

        # Thresholds on validation: all validation windows (group 'all' = sum of the groups)
        sel = {}
        for (run, m, p), (groups, n_true, n_pred, tp, _) in val.items():
            nt, npd, t = n_true.sum(), n_pred.sum(axis=0), tp.sum(axis=0)
            f1 = prf(t[k_sel, thr_idx], npd[thr_idx], nt)[2]
            best = thr_idx[int(np.argmax(f1))]
            sel[(run, m, p)] = best
            thr_rows.append(dict(
                run=run,
                mode=mode,
                margin=m,
                phase=p,
                thr=grid[best],
                val_f1=float(f1.max()),
            ))
            if best in (thr_idx[0], thr_idx[-1]):
                print(f"note: {run} {mode} margin {m:g} {p}: threshold {grid[best]:g} is at the edge "
                      f"of evaluation.thresholds", flush=True)

        # Scores of every set at the selected thresholds
        for set_name in ["val"] + sets:
            path = out_dir / f"{set_name}_{mode}.npz"
            if not path.exists():
                print(f"skip {set_name} {mode}: no {path}")
                continue
            res_all = val if set_name == "val" else evaluate_file(dict(np.load(path)), ev, margins, grid)
            for (run, m, p), (groups, n_true, n_pred, tp, res) in res_all.items():
                if (run, m, p) not in sel:
                    raise KeyError(f"{run} has no validation threshold ({mode})")
                name, seed = run.rsplit("_", 1)
                gsets = [(g, [gi]) for gi, g in enumerate(groups)]
                if set_name == "val":
                    gsets = [("all", list(range(len(groups))))] + gsets
                for g, gi in gsets:
                    nt, npd, t = n_true[gi].sum(), n_pred[gi].sum(axis=0), tp[gi].sum(axis=0)
                    base = dict(
                        run=run,
                        model=name,
                        seed=int(seed),
                        mode=mode,
                        margin=m,
                        set=set_name,
                        dataset=g,
                        phase=p,
                    )
                    for k, tol in enumerate(ev["tolerances"]):
                        prec, rec, f1 = prf(t[k], npd, nt)
                        ap = average_precision(prec, rec, npd)
                        j = sel[(run, m, p)]
                        rg, rd = res[(k, j)]
                        rd = rd[np.isin(rg, gi)]
                        if set_name != "val" and m == margins[0] and k == len(ev["tolerances"]) - 1:
                            residuals[f"{mode}|{set_name}|{run}|{p}"] = rd.astype(np.float32)
                        rows.append(dict(
                            base,
                            tol=tol,
                            thr=grid[j],
                            n_true=int(nt),
                            tp=int(t[k, j]),
                            fp=int(npd[j] - t[k, j]),
                            fn=int(nt - t[k, j]),
                            precision=prec[j],
                            recall=rec[j],
                            f1=f1[j],
                            ap=ap,
                            res_mean=rd.mean() if len(rd) else np.nan,
                            res_std=rd.std() if len(rd) else np.nan,
                        ))
                        if k == k_sel:
                            for jj, th in enumerate(grid):
                                pr_rows.append(dict(
                                    base,
                                    tol=tol,
                                    thr=th,
                                    precision=prec[jj],
                                    recall=rec[jj],
                                    f1=f1[jj],
                                ))
            print(f"scored {set_name} {mode}", flush=True)

    if not rows:
        sys.exit(f"Nothing to score in {out_dir}")
    scores = pd.DataFrame(rows)
    pd.DataFrame(thr_rows).to_csv(out_dir / "thresholds.csv", index=False)
    scores.to_csv(out_dir / "scores.csv", index=False)
    pd.DataFrame(pr_rows).to_csv(out_dir / "pr_curves.csv", index=False)
    # Test sets, main margin, largest tolerance, selected threshold (prediction - true, s)
    np.savez_compressed(out_dir / "residuals.npz", **residuals)

    # Mean +- std over seeds; macro = mean over test sets per run first
    test = scores[(scores["set"] != "val")]
    keys = ["model", "seed", "mode", "margin", "phase", "tol"]
    macro = test.groupby(keys, as_index=False)[["precision", "recall", "f1", "ap"]].mean()
    macro["set"] = "macro"
    both = pd.concat([scores[scores["dataset"].isin(["all"]) | (scores["set"] != "val")], macro])
    summ = (both.groupby(["model", "mode", "margin", "set", "phase", "tol"])[["precision", "recall", "f1", "ap"]]
            .agg(["mean", "std", "count"]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out_dir / "summary.csv", index=False)
    print(f"\nwrote thresholds.csv, scores.csv, pr_curves.csv, summary.csv in {out_dir}")

    print_table(summ, sets, margins, ev)


# =============================================================================
# CHECK-ANNOTATE
# =============================================================================
def check_annotate(args, cfg, bcfg):
    """
    Batched baseline curves and picks vs model.annotate() on --n validation windows (clean).

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (n).
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    """
    import obspy
    import seisbench
    fs = cfg["data"]["fs"]

    # First seed of each SeisBench baseline (ARRU / EPick have no annotate())
    runs = [r for r in find_runs(cfg) if base_name(r[0]) in bl.SB_NAMES]
    seen, picked = set(), []
    for name, seed in runs:
        if name not in seen:
            seen.add(name)
            picked.append((name, seed))

    ds, _ = val_dataset(cfg, "clean")
    xs = torch.stack([ds[i][0] for i in range(args.n)])
    t0 = obspy.UTCDateTime(0)
    print(f"SeisBench {seisbench.__version__}; {args.n} validation windows (clean); device {DEVICE}; "
          f"TF32 conv {torch.backends.cudnn.allow_tf32}, matmul {torch.backends.cuda.matmul.allow_tf32}")
    for name, seed in picked:
        kind, model = load_run(cfg, bcfg, name, seed)
        with torch.inference_mode():
            mine, (first, step) = curves(kind, model, xs.to(DEVICE))
        worst, where, diffs = 0.0, (0, "-", 0, 0.0), []
        n_same, n_ours, n_sb = 0, 0, 0                    # picks: trigger_candidates vs picks_from_annotations
        for b in range(args.n):
            st = obspy.Stream([
                obspy.Trace(
                    xs[b, c].numpy().astype(np.float32),
                    header=dict(
                        network="XX",
                        station=f"T{b}",
                        location="",
                        channel=f"HH{comp}",
                        sampling_rate=fs,
                        starttime=t0,
                    ),
                )
                for c, comp in enumerate(model.component_order)
            ])
            ann = model.annotate(st)
            for j, p in enumerate(PHASES):
                # Curves
                tr = ann.select(channel=f"{model.__class__.__name__}_{p}")[0]
                start = int(round((tr.stats.starttime - t0) * fs))           # window sample of tr.data[0]
                i0 = (start - first) // step
                ref = tr.data.astype(np.float64)
                got = mine[b, j, i0:i0 + len(ref)].astype(np.float64)
                if len(got) != len(ref) or np.isnan(got).any():
                    raise RuntimeError(f"{name}: annotate covers samples {start}.. ({len(ref)} values), "
                                       f"the batched curve doesn't match that range")
                d = np.abs(got - ref)
                diffs.append(d)
                k = int(d.argmax())
                if d[k] > worst:                          # window, phase, window sample, value there
                    worst, where = float(d[k]), (b, p, first + step * (i0 + k), float(ref[k]))

                # Picks, as infer + score make them, vs SeisBench on the annotate() trace
                pos, h, dd = trigger_candidates(np.nan_to_num(mine[b, j], nan=0.0), cfg["evaluation"]["peak_min"])
                one = ann.select(channel=f"{model.__class__.__name__}_{p}")
                for t in PICK_CHECK_THRS:
                    ours = set((first + step * pos[is_pick(h, dd, t)]).tolist())
                    sb = {
                        int(round((pick.peak_time - t0) * fs))
                        for pick in model.picks_from_annotations(one, t, p)
                    }
                    n_same, n_ours, n_sb = n_same + len(ours & sb), n_ours + len(ours), n_sb + len(sb)
        med = float(np.median(np.concatenate(diffs)))
        print(f"{name}_{seed}: largest |batched - annotate| = {worst:.2e} "
              f"({'ok' if worst < 1e-4 else 'CHECK'}); median {med:.1e}; largest at window {where[0]}, "
              f"{where[1]}, sample {where[2]} of {xs.shape[-1]}, annotate value {where[3]:.3f}", flush=True)
        print(f"   picks at thresholds {PICK_CHECK_THRS}: ours {n_ours}, SeisBench {n_sb}, same sample {n_same} "
              f"({'ok' if n_same == n_ours == n_sb else 'CHECK'})", flush=True)


# =============================================================================
# MERGE
# =============================================================================
def merge(args):
    """
    Joins the --part outputs (eval_test.py and eval_extra.py infer) into --out: every
    .npz is in every part, with the same windows and true picks (checked) and
    different runs; the .json files are kept per part and the stats files must match.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (out, parts).
    """
    out = Path(args.out)
    parts = [Path(p) for p in (args.parts or sorted(glob.glob(f"{args.out}_part*")))]
    if len(parts) < 2:
        sys.exit(f"Need at least two part directories, found {[str(p) for p in parts]}")
    print("parts: " + ", ".join(map(str, parts)))
    rels = sorted({
        f.relative_to(p) for p in parts for f in p.rglob("*.npz")
        if f.relative_to(p).parts[0] != "figures"
    })
    if not rels:
        sys.exit("No .npz files in the parts")

    # Result files: same windows and settings, runs joined
    for rel in rels:
        missing = [str(p) for p in parts if not (p / rel).exists()]
        if missing:
            sys.exit(f"{rel} is missing in {', '.join(missing)}: finish that part's infer first")
        fs_ = [dict(np.load(p / rel)) for p in parts]
        infos = [json.loads((p / rel).with_suffix(".json").read_text()) for p in parts]
        for p, f in zip(parts[1:], fs_[1:]):
            for key in SHARED:
                if not np.array_equal(f[key], fs_[0][key]):
                    sys.exit(f"{rel}: '{key}' differs between {parts[0]} and {p} (not the same windows)")
        evs = [json.dumps(i["evaluation"], sort_keys=True) for i in infos]
        if len(set(evs)) > 1:
            sys.exit(f"{rel}: the parts used different evaluation settings")
        runs, arrays = [], {k: fs_[0][k] for k in SHARED}
        for p, f in zip(parts, fs_):
            for r in f["runs"].tolist():
                if r in runs:
                    sys.exit(f"{rel}: run {r} is in more than one part")
                runs.append(r)
                for k in f:
                    if k.startswith(f"{r}__"):
                        arrays[k] = f[k]
        arrays["runs"] = np.array(runs)
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / rel, **arrays)
        info = dict(infos[0], runs=runs, parts=[dict(i, dir=str(p)) for p, i in zip(parts, infos)])
        (out / rel).with_suffix(".json").write_text(json.dumps(info, indent=1))
        print(f"merged {rel}: {len(runs)} runs", flush=True)

    # Stats files: must match in every part
    for name in sorted({f.name for p in parts for f in p.glob("*_stats.csv")}):
        # Compared by value: two machines can print the same float with a different last digit
        # (e.g. 6.287999999999999 vs 6.2879999999999985), so an exact text match is too strict.
        if any(not (p / name).exists() for p in parts):
            sys.exit(f"{name}: missing in a part")
        dfs = [pd.read_csv(p / name) for p in parts]
        for p, df in zip(parts[1:], dfs[1:]):
            ref = dfs[0]
            if list(df.columns) != list(ref.columns) or len(df) != len(ref):
                sys.exit(f"{name}: columns or row count differ between {parts[0]} and {p}")
            num = ref.select_dtypes("number").columns
            oth = [c for c in ref.columns if c not in num]
            same = ref[oth].equals(df[oth]) and np.allclose(
                ref[num].to_numpy(float),
                df[num].to_numpy(float),
                rtol=1e-9,
                atol=0,
                equal_nan=True,
            )
            if not same:
                sys.exit(f"{name}: values differ between {parts[0]} and {p}")
        (out / name).write_text((parts[0] / name).read_text())
    print(f"\nmerged {len(rels)} files into {out}; next: score")


# =============================================================================
# MAIN
# =============================================================================
def parse_args():
    """
    Command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("command", choices=["infer", "score", "check-annotate", "merge"])
    p.add_argument(
        "--part",
        type=_parse_part,
        default=None,
        metavar="K/N",
        help="infer: only the runs of part K of N (training division); output goes to <out>_partK",
    )
    p.add_argument(
        "--parts",
        nargs="+",
        default=None,
        help="merge: the part directories (default <out>_part*)",
    )
    p.add_argument("--sets", nargs="+", default=None, help="'val' and/or test sets (default: val + evaluation.sets)")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="windows per set (default evaluation.max_windows; for val, the first N)",
    )
    p.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="infer: only these runs, <name>_<seed> (e.g. 12_full-shift_42); use a separate --out",
    )
    p.add_argument("--out", default="results/test_eval")
    p.add_argument("--n", type=int, default=16, help="check-annotate: number of windows")
    p.add_argument(
        "--no-tf32",
        action="store_true",
        help="full float32 on the GPU (cuDNN convolutions use TF32 by default)",
    )
    args = p.parse_args()

    return args


def main():
    """
    Runs the infer, score, check-annotate or merge command.
    """
    args = parse_args()
    if args.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    cfg = common.load_config()
    bcfg = yaml.safe_load(BASELINES_CFG.read_text())
    if args.sets is None:
        args.sets = ["val"] + cfg["evaluation"]["sets"]
    if args.command == "infer":
        if args.part is not None:
            args.out = f"{args.out}_part{args.part[0]}"
        infer(args, cfg, bcfg)
    elif args.command == "score":
        score(args, cfg)
    elif args.command == "merge":
        merge(args)
    else:
        check_annotate(args, cfg, bcfg)


if __name__ == "__main__":
    main()
