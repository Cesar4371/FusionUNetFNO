"""
The tests of the first submission's test notebooks,
redone with the protocol of runs/eval_test.py on the reported runs only
(no pretrained SeisBench models). Settings: configs/fufno.yaml evaluation.extra.

Run after `eval_test.py infer` + `score`, which give the thresholds
(results/test_eval/thresholds.csv, mode clean, chosen on validation):

    python runs/eval_extra.py infer scenarios --no-tf32   # 8 augmentation cases
    python runs/eval_extra.py infer length --no-tf32      # window lengths 1000-6000 samples
    python runs/eval_extra.py infer overlap --no-tf32     # long traces, overlapping windows
    python runs/eval_extra.py score                       # extra_scores.csv, extra_summary.csv
    python runs/eval_extra.py examples --no-tf32          # data for example-waveform figures (GPU)

No figures are made here (2026-11-17): the figures are plotted from the
CSV / npz files below with separate plotting code.

    # quick check: --sets STEAD CEED --max-windows 64 --out results/test_eval_quick

Tests
  - scenarios: the 8 [poison_prob, multiple_prob, noise_prob] cases of the first
    submission, on the same max_windows test windows in every case (augmentation
    fixed per window, seed + index, as eval_test.py `aug`). Synthetic multiples count
    as true picks. Thresholds: clean validation (one threshold per run, margin and
    phase, as a user would set it once).
  - length: clean test windows of each length in lengths (data.length replaced;
    traces cut from their start, as in training). FUFNO at every length;
    PhaseNet, EQTransformer and GPD only where length >= in_samples (3001, 6000,
    400). Edge margin 0 s only (5 s would leave nothing at 10 s). Thresholds: clean
    validation at margin 0 (chosen on 6000-sample windows).
  - overlap: clean test traces of trace_length samples (sets with shorter traces are
    skipped: STEAD). Each is cut into data.length windows with the given overlap
    (window_offsets, last window moved back to the end), every window is z-scored
    per channel as in training and run through each model (baselines with their own
    annotate windowing inside it), and the window curves are combined on the trace
    by each stacking ("avg": nanmean, "max": nanmax over the windows that cover a
    sample). Picks: trigger rule on the stacked trace curve; margins as
    evaluation.margins, on the trace. Overlaps must be multiples of the GPD step (10).
  - examples: per_set clean test windows with a P and an S pick: input, labels, true
    picks, and the P/S curves and selected thresholds of examples.models (seed
    examples.seed).

Files (in --out, default results/test_eval)
  infer:    extra/<test>/<set>_<param>.npz (+ .json), same format as eval_test.py
  score:    extra_scores.csv (every run, set, parameter, margin, phase, tolerance),
            extra_summary.csv (mean +- std over seeds, with "macro" = mean over sets)
  examples: figures/examples/<set>_<window>.npz (see `examples`)
  For figures, from eval_test.py: <set>_stats.csv (dataset histograms), residuals.npz
  (pick-error histograms), pr_curves.csv (PR curves, F1 vs threshold), summary.csv.
"""
from pathlib import Path
import warnings
import argparse
import copy
import json
import time
import sys
import gc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_test as et                 # noqa: E402  (sets the working directory and sys.path)

import run_common as common            # noqa: E402
import pandas as pd                    # noqa: E402
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import yaml                            # noqa: E402

TESTS = ("scenarios", "length", "overlap")
PHASES = et.PHASES


# =============================================================================
# HELPERS
# =============================================================================
def n_windows(args, default):
    """
    Windows per set: --max-windows if given, else the default of the test.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (max_windows).
    default : int
        Default of the test (evaluation.extra).

    Returns
    -------
    int
        Number of windows.
    """
    n = default if args.max_windows is None else args.max_windows

    return n


def save(out_dir, stem, arrays, info):
    """
    Saves the arrays (.npz) and the run information (.json) of one test file.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output folder.
    stem : str
        File name without extension.
    arrays : dict
        Arrays to save (eval_test.store_arrays).
    info : dict
        Run information (eval_test.run_info).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{stem}.npz", **arrays)
    (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=1))
    print(f"wrote {out_dir / stem}.npz ({info.get('minutes', 0)} min)", flush=True)


def run_windows(models, loader, ev):
    """
    True picks and trigger-rule candidates of every model over a loader.

    Parameters
    ----------
    models : dict
        Run name -> (kind, model).
    loader : torch.utils.data.DataLoader
        Test windows.
    ev : dict
        Evaluation settings (peak_min).

    Returns
    -------
    true : dict
        True picks (eval_test.new_store).
    cand : dict
        Candidates per run.
    w : int
        Number of windows.
    """
    true, cand = et.new_store(models)
    w = 0
    with torch.inference_mode():
        for x, y in loader:
            lab = y[:, :2].numpy()
            et.add_true(true, lab, w)
            x = x.to(et.DEVICE, non_blocking=True)
            for k, (kind, model) in models.items():
                c, (first, step) = et.curves(kind, model, x)
                et.add_candidates(cand, k, c, first, step, w, ev["peak_min"])
            w += lab.shape[0]
    del loader
    gc.collect()                                          # free the finished loader's worker pipes now

    return true, cand, w


def fitting_models(models, length):
    """
    Runs that accept windows of `length` samples (a forward pass on zeros).

    Parameters
    ----------
    models : dict
        Run name -> (kind, model).
    length : int
        Window length, in samples.

    Returns
    -------
    dict
        The runs of `models` that accept the length.
    """
    ok = {}
    for k, (kind, model) in models.items():
        if kind != "fufno" and length < model.in_samples:
            continue
        try:
            with torch.inference_mode():
                et.curves(kind, model, torch.zeros(1, 3, length, device=et.DEVICE))
        except (RuntimeError, ValueError, IndexError) as e:
            print(f"   {k}: skipped at {length} samples ({str(e).splitlines()[0]})", flush=True)
            continue
        ok[k] = (kind, model)

    return ok


# =============================================================================
# INFERENCE
# =============================================================================
def infer_scenarios(args, cfg, models, out_dir):
    """
    Scenarios test: the 8 augmentation cases on the same test windows.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (sets, max_windows).
    cfg : dict
        Configuration.
    models : dict
        Run name -> (kind, model).
    out_dir : pathlib.Path
        Output folder (<out>/extra).
    """
    ev = cfg["evaluation"]
    sc = ev["extra"]["scenarios"]
    fs, n = cfg["data"]["fs"], cfg["data"]["length"]
    for set_name in args.sets:
        ds, groups = et.test_dataset(cfg, set_name, "aug", n_windows(args, sc["max_windows"]))
        if len(ds) == 0:
            print(f"skip {set_name}: no windows")
            continue
        for i, (poison, multiple, noise) in enumerate(sc["cases"], 1):
            t0 = time.time()
            ds.poison_prob, ds.multiple_prob, ds.noise_prob = poison, multiple, noise
            print(f"\n{set_name} case {i} (poison {poison}, multiple {multiple}, noise {noise}): "
                  f"{len(ds)} windows", flush=True)
            true, cand, w = run_windows(models, et.loader_of(cfg, ds, ev["batch_size"]), ev)
            info = et.run_info(
                ev,
                test="scenarios",
                set=set_name,
                param=i,
                case=dict(poison_prob=poison, multiple_prob=multiple, noise_prob=noise),
                windows=w,
                runs=list(models),
                minutes=round((time.time() - t0) / 60, 1),
            )
            save(
                out_dir / "scenarios",
                f"{set_name}_case{i}",
                et.store_arrays(true, cand, models, w, n, fs, groups),
                info,
            )


def infer_length(args, cfg, models, out_dir):
    """
    Length test: clean test windows of each length in evaluation.extra.length.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (sets, max_windows).
    cfg : dict
        Configuration.
    models : dict
        Run name -> (kind, model).
    out_dir : pathlib.Path
        Output folder (<out>/extra).
    """
    ev = cfg["evaluation"]
    le = ev["extra"]["length"]
    fs = cfg["data"]["fs"]
    for length in le["lengths"]:
        use = fitting_models(models, length)
        cfg_l = copy.deepcopy(cfg)
        cfg_l["data"]["length"] = int(length)
        for set_name in args.sets:
            t0 = time.time()
            ds, groups = et.test_dataset(cfg_l, set_name, "clean", n_windows(args, le["max_windows"]))
            if len(ds) == 0:
                print(f"skip {set_name} length {length}: no windows")
                continue
            print(f"\n{set_name} length {length}: {len(ds)} windows, {len(use)} runs", flush=True)
            true, cand, w = run_windows(use, et.loader_of(cfg_l, ds, ev["batch_size"]), ev)
            info = et.run_info(
                ev,
                test="length",
                set=set_name,
                param=int(length),
                windows=w,
                runs=list(use),
                minutes=round((time.time() - t0) / 60, 1),
            )
            save(
                out_dir / "length",
                f"{set_name}_L{length}",
                et.store_arrays(true, cand, use, w, int(length), fs, groups),
                info,
            )


def cut_windows(x, starts, width):
    """
    Cuts long traces into windows, each z-scored per channel (population std).

    Parameters
    ----------
    x : torch.Tensor
        Traces, shape (B, 3, N).
    starts : list of int
        Window starts, in samples.
    width : int
        Window length, in samples.

    Returns
    -------
    torch.Tensor
        Windows, shape (B * K, 3, width).
    """
    xw = torch.stack([x[..., s:s + width] for s in starts], dim=1)
    b, k = xw.shape[:2]
    xw = xw.reshape(b * k, x.shape[1], width)
    mu = xw.mean(dim=-1, keepdim=True)
    sd = xw.std(dim=-1, unbiased=False, keepdim=True)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))    # StandardScaler: zero variance -> scale 1
    xw = (xw - mu) / sd

    return xw


def stitch(c, starts, step, how):
    """
    Combines the window curves on the trace.

    Parameters
    ----------
    c : numpy.ndarray
        Window curves, shape (B, K, 2, L).
    starts : list of int
        Window starts, in samples.
    step : int
        Curve step, in samples.
    how : str
        "avg" (nanmean) or "max" (nanmax) over the windows that cover a sample.

    Returns
    -------
    numpy.ndarray
        Trace curves, shape (B, 2, G), on the same step.
    """
    b, k, _, length = c.shape
    idx = [s // step for s in starts]
    stack = np.full((k, b, 2, idx[-1] + length), np.nan, dtype=np.float32)
    for i, s0 in enumerate(idx):
        stack[i, ..., s0:s0 + length] = c[:, i]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # samples no window covers (EQTransformer blinding)
        trace = np.nanmean(stack, axis=0) if how == "avg" else np.nanmax(stack, axis=0)

    return trace


def infer_overlap(args, cfg, models, out_dir):
    """
    Overlap test: long clean test traces cut into overlapping windows, curves
    combined on the trace by each stacking.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (sets, max_windows, trace_batch).
    cfg : dict
        Configuration.
    models : dict
        Run name -> (kind, model).
    out_dir : pathlib.Path
        Output folder (<out>/extra).
    """
    ev = cfg["evaluation"]
    ov = ev["extra"]["overlap"]
    fs, width, n = cfg["data"]["fs"], cfg["data"]["length"], int(ov["trace_length"])

    # Window starts of each overlap; they must be multiples of every curve step
    steps = {k: (m._annotate_args["stride"][1] if kind == "gpd" else 1) for k, (kind, m) in models.items()}
    offsets = {o: et.window_offsets(n, width, o) for o in ov["overlaps"]}
    for o, starts in offsets.items():
        if not 0 <= o < width:
            raise ValueError(f"overlap {o} must be in [0, {width})")
        bad = {k for k, s in steps.items() if any(st % s for st in starts)}
        if bad:
            raise ValueError(f"overlap {o}: window starts {starts} are not multiples of the curve step of {bad}")
    cfg_n = copy.deepcopy(cfg)
    cfg_n["data"]["length"] = n

    for set_name in args.sets:
        t0 = time.time()
        ds, groups = et.test_dataset(cfg_n, set_name, "clean", n_windows(args, ov["max_traces"]))
        if len(ds) == 0:
            print(f"skip {set_name}: no traces of {n} samples")
            continue
        print(f"\n{set_name}: {len(ds)} traces of {n} samples; windows per trace "
              + ", ".join(f"{o}: {len(s)}" for o, s in offsets.items()), flush=True)

        # Candidates per overlap and stacking
        true, _ = et.new_store(models)
        cands = {(o, how): et.new_store(models)[1] for o in offsets for how in ov["stacking"]}
        w = 0
        bs = ev["batch_size"]
        with torch.inference_mode():
            for x, y in et.loader_of(cfg_n, ds, args.trace_batch):
                lab = y[:, :2].numpy()
                et.add_true(true, lab, w)
                x = x.to(et.DEVICE, non_blocking=True)
                b = x.shape[0]
                for o, starts in offsets.items():
                    xw = cut_windows(x, starts, width)
                    for k, (kind, model) in models.items():
                        parts = []
                        for i in range(0, xw.shape[0], bs):
                            c, (first, step) = et.curves(kind, model, xw[i:i + bs])
                            parts.append(c)
                        c = np.concatenate(parts).reshape(b, len(starts), 2, -1)
                        for how in ov["stacking"]:
                            et.add_candidates(
                                cands[(o, how)],
                                k,
                                stitch(c, starts, step, how),
                                first,
                                step,
                                w,
                                ev["peak_min"],
                            )
                w += b

        # One file per overlap and stacking
        minutes = round((time.time() - t0) / 60, 1)
        for (o, how), cand in cands.items():
            info = et.run_info(
                ev,
                test="overlap",
                set=set_name,
                param=int(o),
                stacking=how,
                window_starts=offsets[o],
                traces=w,
                runs=list(models),
                minutes=minutes,
            )
            save(
                out_dir / "overlap",
                f"{set_name}_ov{o}_{how}",
                et.store_arrays(true, cand, models, w, n, fs, groups),
                info,
            )


def infer(args, cfg, bcfg):
    """
    Runs the chosen inference test (or all of them).

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (test, part, runs, out).
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    """
    et.check_pick_rule(cfg["evaluation"])
    models = et.load_models(cfg, bcfg, args.part, args.runs)
    out_dir = Path(args.out) / "extra"
    tests = TESTS if args.test == "all" else [args.test]
    for t in tests:
        {"scenarios": infer_scenarios, "length": infer_length, "overlap": infer_overlap}[t](
            args,
            cfg,
            models,
            out_dir,
        )


# =============================================================================
# SCORES
# =============================================================================
def load_thresholds(out_dir):
    """
    Clean validation thresholds of eval_test.py score.

    Parameters
    ----------
    out_dir : pathlib.Path
        Folder with thresholds.csv.

    Returns
    -------
    dict
        (run, margin, phase) -> threshold.
    """
    f = out_dir / "thresholds.csv"
    if not f.exists():
        sys.exit(f"No {f}: run `python runs/eval_test.py score --out {out_dir}` first")
    t = pd.read_csv(f)
    t = t[t["mode"] == "clean"]
    thr = {(r.run, float(r.margin), r.phase): float(r.thr) for r in t.itertuples()}

    return thr


def score(args, cfg):
    """
    Scores every test file at the validation thresholds, writes the scores and
    their summary, and prints the macro F1 tables.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (out).
    cfg : dict
        Configuration.
    """
    ev = cfg["evaluation"]
    et.check_pick_rule(ev)
    out_dir = Path(args.out)
    thr = load_thresholds(out_dir)

    # Scores of every file, run, margin, phase and tolerance
    rows = []
    for test in TESTS:
        files = sorted((out_dir / "extra" / test).glob("*.npz"))
        margins = ev["extra"]["length"]["margins"] if test == "length" else ev["margins"]
        for path in files:
            info = json.loads(path.with_suffix(".json").read_text())
            f = dict(np.load(path))
            fs, n = float(f["fs"]), int(f["length"])
            groups = list(dict.fromkeys(f["groups"].tolist()))
            gid = np.array([groups.index(g) for g in f["groups"].tolist()])
            tols = [t * fs for t in ev["tolerances"]]
            for run in f["runs"].tolist():
                name, seed = run.rsplit("_", 1)
                for m in margins:
                    lo, hi = m * fs, n - m * fs
                    for p in PHASES:
                        if (run, float(m), p) not in thr:
                            raise KeyError(f"{run}: no clean validation threshold at margin {m} ({p})")
                        t = thr[(run, float(m), p)]
                        n_true, n_pred, tp, res = et.phase_counts(
                            f,
                            run,
                            p,
                            gid,
                            len(groups),
                            lo,
                            hi,
                            np.array([t]),
                            tols,
                            fs,
                            max(tols),
                        )
                        nt, npd = int(n_true.sum()), int(n_pred[:, 0].sum())
                        for k, tol in enumerate(ev["tolerances"]):
                            tpk = int(tp[:, k, 0].sum())
                            prec, rec, f1 = (float(v) for v in et.prf(tpk, npd, nt))
                            rd = res[(k, 0)][1]
                            rows.append(dict(
                                test=test,
                                set=info["set"],
                                param=info["param"],
                                stacking=info.get("stacking", ""),
                                run=run,
                                model=name,
                                seed=int(seed),
                                margin=m,
                                phase=p,
                                tol=tol,
                                thr=t,
                                n_true=nt,
                                tp=tpk,
                                fp=npd - tpk,
                                fn=nt - tpk,
                                precision=prec,
                                recall=rec,
                                f1=f1,
                                res_mean=rd.mean() if len(rd) else np.nan,
                                res_std=rd.std() if len(rd) else np.nan,
                            ))
            print(f"scored {test} {path.stem}", flush=True)
    if not rows:
        sys.exit(f"Nothing to score in {out_dir / 'extra'}")
    scores = pd.DataFrame(rows)
    scores.to_csv(out_dir / "extra_scores.csv", index=False)

    # Summary: mean +- std over seeds, with "macro" = mean over sets
    keys = ["test", "param", "stacking", "model", "seed", "margin", "phase", "tol"]
    macro = scores.groupby(keys, as_index=False)[["precision", "recall", "f1"]].mean()
    macro["set"] = "macro"
    both = pd.concat([scores, macro], ignore_index=True)
    summ = (both.groupby(["test", "set", "param", "stacking", "model", "margin", "phase", "tol"])
            [["precision", "recall", "f1"]].agg(["mean", "std", "count"]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out_dir / "extra_summary.csv", index=False)
    print(f"\nwrote extra_scores.csv, extra_summary.csv in {out_dir}")

    # Printed: macro F1 (mean over seeds), select_tol, first margin of each test, figure models
    show = ev["extra"]["print_models"]
    for test in TESTS:
        m0 = (ev["extra"]["length"]["margins"] if test == "length" else ev["margins"])[0]
        tab = summ[
            (summ["test"] == test)
            & (summ["set"] == "macro")
            & (summ["margin"] == m0)
            & (summ["tol"] == ev["select_tol"])
            & (summ["model"].isin(show))
        ]
        if tab.empty:
            continue
        for how in sorted(tab["stacking"].unique()):
            for p in PHASES:
                piv = tab[(tab["stacking"] == how) & (tab["phase"] == p)].pivot(
                    index="model",
                    columns="param",
                    values="f1_mean",
                )
                print(f"\n{test}{' ' + how if how else ''}, {p}: macro F1 (margin {m0:g} s, "
                      f"tol {ev['select_tol']} s, mean over seeds)")
                print(piv.to_string(float_format=lambda v: f"{v:.3f}"))


# =============================================================================
# EXAMPLES
# =============================================================================
def examples(args, cfg, bcfg):
    """
    Data for example-waveform figures (no plots): per_set clean test windows
    with a P and an S pick, saved as figures/examples/<set>_<window>.npz
    with x (3, N), y (3, N), true picks, and per run <run>__curve (2, L),
    <run>__first_step ([first, step]: curve index i is sample first + step * i) and
    <run>__thr_P / <run>__thr_S (selected clean thresholds, first margin).

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (sets, max_windows, out).
    cfg : dict
        Configuration (evaluation.extra.examples).
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    """
    ev = cfg["evaluation"]
    ex = ev["extra"]["examples"]

    # Runs of the figure models with weights for the examples seed
    models = {}
    for name in ex["models"]:
        if not Path(f"{common.WEIGHTS}model_PS_{name}_{ex['seed']}.pth").exists():
            print(f"skip {name}: no seed {ex['seed']}")
            continue
        models[f"{name}_{ex['seed']}"] = et.load_run(cfg, bcfg, name, ex["seed"])
    thr = load_thresholds(Path(args.out))
    out = Path(args.out) / "figures" / "examples"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    for set_name in args.sets:
        ds, _ = et.test_dataset(cfg, set_name, "clean", n_windows(args, 2000))
        both = [i for i, s in enumerate(ds.samples) if s.get("p_picks") and s.get("s_picks")]
        if not both:
            print(f"skip {set_name}: no window with a P and an S pick")
            continue
        for i in rng.choice(both, size=min(ex["per_set"], len(both)), replace=False):
            item = ds[int(i)]
            if item is None:
                continue
            x, y = item
            arrays = dict(x=x.numpy(), y=y.numpy(), fs=np.array(cfg["data"]["fs"]))
            for j, p in enumerate(PHASES):
                arrays[f"true_{p}"] = np.array(et.bl.picks_from_label(y[j].numpy()), dtype=np.int64)
            with torch.inference_mode():
                for k, (kind, model) in models.items():
                    c, (first, step) = et.curves(kind, model, x[None].to(et.DEVICE))
                    arrays[f"{k}__curve"] = np.nan_to_num(c[0], nan=0.0)
                    arrays[f"{k}__first_step"] = np.array([first, step])
                    for p in PHASES:
                        arrays[f"{k}__thr_{p}"] = np.array(thr.get((k, float(ev["margins"][0]), p), np.nan))
            stem = out / f"{set_name}_{int(i)}"
            np.savez_compressed(f"{stem}.npz", **arrays)
            print(f"wrote {stem}.npz", flush=True)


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
    p.add_argument("command", choices=["infer", "score", "examples"])
    p.add_argument(
        "test",
        nargs="?",
        choices=list(TESTS) + ["all"],
        default="all",
        help="infer: which test (default all)",
    )
    p.add_argument("--sets", nargs="+", default=None, help="test sets (default evaluation.sets)")
    p.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="windows (traces for overlap) per set; default from evaluation.extra",
    )
    p.add_argument("--trace-batch", type=int, default=8, help="overlap: long traces per batch")
    p.add_argument(
        "--part",
        type=et._parse_part,
        default=None,
        metavar="K/N",
        help="infer: only the runs of part K of N (training division); output goes to <out>_partK; "
             "then `eval_test.py merge`",
    )
    p.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="infer: only these runs, <name>_<seed> (e.g. 12_full-shift_42); use a separate --out",
    )
    p.add_argument("--out", default="results/test_eval")
    p.add_argument(
        "--no-tf32",
        action="store_true",
        help="full float32 on the GPU (cuDNN convolutions use TF32 by default)",
    )
    args = p.parse_args()

    return args


def main():
    """
    Runs the infer, score or examples command.
    """
    args = parse_args()
    if args.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    cfg = common.load_config()
    if args.sets is None:
        args.sets = list(cfg["evaluation"]["sets"])
    if args.part is not None and args.command != "infer":
        sys.exit("--part is only for infer")
    if args.command in ("infer", "examples"):
        if args.part is not None:
            args.out = f"{args.out}_part{args.part[0]}"
        bcfg = yaml.safe_load(et.BASELINES_CFG.read_text())
        (infer if args.command == "infer" else examples)(args, cfg, bcfg)
    else:
        score(args, cfg)


if __name__ == "__main__":
    main()
