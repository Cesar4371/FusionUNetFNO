"""
Result figures of the revised manuscript (2026-12-13), in the style of the first
submission's figures (test.pdf, overlaps.pdf, length.pdf, thresholds.pdf,
hist_<set>.pdf, comp_<i>.pdf). Plotting only: every number comes
from the files written by eval_test.py, eval_extra.py and eval_bins.py.

Reads the three result folders and joins them (--dirs):
  results/test_eval            FUFNO, ablations, PhaseNet, EQTransformer, GPD
  results/test_eval_unet       ARRU, EPick
  results/test_eval_original   Original layer, 3 seeds (replaces the 1-seed rows of test_eval)

Figures (to --fig, default results/figures), one file per phase where it applies:
  scenarios   augmentation cases 1-8 (Fig. 10)           scenarios_<P|S>.pdf
  residuals   pick-time residuals per test set (Fig. 11)  residuals_<set>.pdf
  overlap     continuous processing (Fig. 12)             overlap_<avg|max>_<P|S>.pdf
  thresholds  precision / recall / F1 vs threshold (Fig. 13, as the old thresholds.pdf)
                                                          thresholds_<P|S>.pdf
  pr          precision-recall curves (Fig. 13, alternative), selected threshold marked
                                                          pr_<P|S>.pdf
  length      input length (Fig. 14)                      length_<P|S>.pdf
  examples    example windows (Fig. 15)                   examples/<set>_<window>.pdf
  bins        F1 by magnitude / distance / depth (Fig. 16) bins_<set>.pdf
  gate        interpretability (Fig. 17), from runs/measure.py: gate_examples.pdf,
              gate_alpha.pdf, spectral_weights.pdf
  all         every figure above

Line figures: rows precision, recall, F1 (no accuracy: true negatives are not
defined); columns the test sets (+ "macro" with --macro); mean over seeds, with a
+-1 std band if --band. Settings of the main evaluation: clean windows, tolerance
0.5 s, edge margin 5 s (length test: 0 s, as eval_extra.py). The threshold and PR
figures use pr_curves.csv, which is stored at the selection tolerance (0.2 s).

Model sets (--models): "main" (default: the reference models and FUFNO 16/12/6/0),
"ablations" (FUFNO 12 variants), or a list of run names without seed
(e.g. 12_full-shift-crop phasenet-shift-crop).

    python runs/plot_results.py all
    python runs/plot_results.py scenarios overlap --band --macro
    python runs/plot_results.py length --models ablations --fig results/figures/ablations
    python runs/plot_results.py residuals --seed 42 --sets STEAD INSTANCE
    python runs/plot_results.py examples --curves

The example windows need the model curves in results/test_eval/figures/examples/*.npz:
run `python runs/eval_extra.py examples --no-tf32` first (config evaluation.extra.examples).
Bins of ARRU/EPick and of the 3-seed Original need `python runs/eval_bins.py --out
results/test_eval_unet` and `--out results/test_eval_original`.
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common            # noqa: E402  (sets the working directory)

import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
import utils.plot_config as pcfg       # noqa: E402
import pandas as pd                    # noqa: E402
import numpy as np                     # noqa: E402

TAG = "-shift-crop"
SETS = ["STEAD", "CEED", "CREW", "ETHZ", "INSTANCE"]
PHASES = ["P", "S"]
METRICS = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
BLOCKS = [("enc2.block", "Encoder level 2"), ("enc3.block", "Encoder level 3"), ("bottleneck", "Bottleneck")]
# Colours, line styles and plot settings: utils/plot_config.py


# =============================================================================
# DATA
# =============================================================================
def base(run_name):
    """
    Model name without the tag: '12_full-shift-crop' -> '12_full'.

    Parameters
    ----------
    run_name : str
        Model name of a run (without seed).

    Returns
    -------
    str
        Name without TAG.
    """
    name = run_name[:-len(TAG)] if run_name.endswith(TAG) else run_name

    return name


def read_all(dirs, name, model_col="model"):
    """
    Concatenates <dir>/<name> of every folder. A model present in a later folder
    replaces its rows from the earlier ones (Original: 3 seeds in test_eval_original).

    Parameters
    ----------
    dirs : list of str
        Result folders, in order.
    name : str
        CSV file name.
    model_col : str, optional
        Column that names the model. Default is "model".

    Returns
    -------
    pandas.DataFrame
        Joined rows.
    """
    frames = []
    for d in dirs:
        f = Path(d) / name
        if f.exists():
            frames.append(pd.read_csv(f))
    if not frames:
        sys.exit(f"no {name} in {', '.join(map(str, dirs))}")
    out = frames[0]
    for fr in frames[1:]:
        out = pd.concat([out[~out[model_col].isin(set(fr[model_col]))], fr], ignore_index=True)

    return out


def model_styles(arg, available):
    """
    Label, colour and line style of every model of the chosen model set.

    Parameters
    ----------
    arg : list of str
        ["main"], ["ablations"] or run names without seed.
    available : set of str
        Model names in the data.

    Returns
    -------
    dict
        Ordered {run model name: (label, colour, style)}.
    """
    if arg in (["main"], ["ablations"]):
        table = pcfg.MAIN if arg == ["main"] else pcfg.ABLATIONS
        return {k + TAG: v for k, v in table.items() if k + TAG in available}
    styles = {}
    for i, name in enumerate(arg):
        b = base(name)
        styles[name] = (
            pcfg.MAIN.get(b)
            or pcfg.ABLATIONS.get(b)
            or (b.replace("_", " "), pcfg.FALLBACK[i % len(pcfg.FALLBACK)], "-")
        )

    return styles


def setup(args):
    """
    Plot settings: LaTeX text (unless --no-tex) and font sizes.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (no_tex).
    """
    if not args.no_tex:
        pcfg.use_tex()
    pcfg.use_sizes()


def shared_legend(fig, ax):
    """
    One legend for the figure, from the first panel, at the right.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure.
    ax : numpy.ndarray
        Axes of the figure.
    """
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=11, frameon=False)


# =============================================================================
# LINE FIGURES
# =============================================================================
def line_grid(
    df,
    x_col,
    styles,
    sets,
    xlabel,
    path,
    band,
    xticks=None,
    xticklabels=None,
    categorical=False,
    std_suffix="_std",
    mean_suffix="_mean",
):
    """
    Rows precision / recall / F1, columns sets; one line per model.

    Parameters
    ----------
    df : pandas.DataFrame
        Mean and std of the metrics per model, set and x value.
    x_col : str
        Column of the x values.
    styles : dict
        {model: (label, colour, style)}.
    sets : list of str
        Columns of the figure (sets without data are left out).
    xlabel : str
        Label of the x axis.
    path : pathlib.Path
        Output file.
    band : bool
        Draw a +-1 std band.
    xticks : sequence, optional
        Ticks of the x axis. Default is None.
    xticklabels : list of str, optional
        Tick labels (categorical x). Default is None.
    categorical : bool, optional
        Equally spaced x values. Default is False.
    std_suffix, mean_suffix : str, optional
        Suffixes of the std and mean columns.
    """
    sets = [s for s in sets if s in set(df["set"])]
    if not sets:
        print(f"skip {path.name}: no data")
        return
    fig, ax = plt.subplots(
        len(METRICS),
        len(sets),
        figsize=(3.6 * len(sets) + 1.5, 9.5),
        squeeze=False,
    )
    xs = sorted(df[x_col].unique())
    pos = {x: i for i, x in enumerate(xs)} if categorical else None
    for c, s in enumerate(sets):
        d = df[df["set"] == s]
        for r, (m, mlabel) in enumerate(METRICS):
            a = ax[r, c]
            for model, (label, color, ls) in styles.items():
                g = d[d["model"] == model].sort_values(x_col)
                if g.empty:
                    continue
                x = g[x_col].map(pos).to_numpy() if categorical else g[x_col].to_numpy()
                y = g[m + mean_suffix].to_numpy()
                a.plot(x, y, color=color, ls=ls, lw=1.3, marker="o", ms=2.5, label=label)
                if band and m + std_suffix in g:
                    e = g[m + std_suffix].fillna(0).to_numpy()
                    a.fill_between(x, y - e, y + e, color=color, alpha=0.12, lw=0)
            if categorical:
                a.set_xticks(range(len(xs)))
                a.set_xticklabels(xticklabels or [f"{v:g}" for v in xs])
            elif xticks is not None:
                a.set_xticks(xticks)
            a.grid(alpha=0.25, lw=0.5)
            if r == 0:
                a.set_title(s if s != "macro" else "Macro average")
            if r == len(METRICS) - 1:
                a.set_xlabel(xlabel)
            if c == 0:
                a.set_ylabel(mlabel)

    # Legend: first panel plus the models missing from it
    h, l = ax[0, 0].get_legend_handles_labels()
    for a in ax.flat:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=11, frameon=False)
    fig.tight_layout()
    pcfg.save(fig, path)


def extra_frame(args, test, margin):
    """
    Rows of extra_summary.csv for one test, margin and the chosen tolerance.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (dirs, tol).
    test : str
        "scenarios", "length" or "overlap".
    margin : float
        Edge margin, in s.

    Returns
    -------
    pandas.DataFrame
        Selected rows (copy).
    """
    df = read_all(args.dirs, "extra_summary.csv")
    df = df[(df["test"] == test) & np.isclose(df["margin"], margin) & np.isclose(df["tol"], args.tol)]

    return df.copy()


def plot_scenarios(args):
    """
    Augmentation cases 1-8: scenarios_<P|S>.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    """
    df = extra_frame(args, "scenarios", args.margin)
    df["param"] = df["param"].astype(float).astype(int)
    styles = model_styles(args.models, set(df["model"]))
    for ph in PHASES:
        line_grid(
            df[df["phase"] == ph],
            "param",
            styles,
            args.sets + args.macro,
            "Case",
            args.fig / f"scenarios_{ph}.pdf",
            args.band,
            xticks=range(1, 9),
        )


def plot_overlap(args):
    """
    Continuous processing: overlap_<avg|max>_<P|S>.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    """
    df = extra_frame(args, "overlap", args.margin)
    df["param"] = df["param"].astype(float).astype(int)
    styles = model_styles(args.models, set(df["model"]))
    fs = float(common.load_config()["data"]["fs"])
    xs = sorted(df["param"].unique())
    labels = [f"{v / fs:g}" for v in xs]
    for stack in sorted(df["stacking"].dropna().unique()):
        for ph in PHASES:
            d = df[(df["phase"] == ph) & (df["stacking"] == stack)]
            line_grid(
                d,
                "param",
                styles,
                args.sets + args.macro,
                "Overlap [s]",
                args.fig / f"overlap_{stack}_{ph}.pdf",
                args.band,
                categorical=True,
                xticklabels=labels,
            )


def plot_length(args):
    """
    Input length: length_<P|S>.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    """
    df = extra_frame(args, "length", args.length_margin)
    df["param"] = df["param"].astype(float).astype(int)
    styles = model_styles(args.models, set(df["model"]))
    for ph in PHASES:
        line_grid(
            df[df["phase"] == ph],
            "param",
            styles,
            args.sets + args.macro,
            "Length [samples]",
            args.fig / f"length_{ph}.pdf",
            args.band,
            xticks=range(1000, 6001, 1000),
        )


def pr_frame(args):
    """
    pr_curves.csv of the test sets (clean, chosen margin), mean and std over seeds.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (dirs, margin).

    Returns
    -------
    out : pandas.DataFrame
        Mean and std per model, set, phase and threshold.
    tol : float
        Tolerance of pr_curves.csv, in s.
    """
    df = read_all(args.dirs, "pr_curves.csv")
    df = df[(df["mode"] == "clean") & np.isclose(df["margin"], args.margin) & (df["set"] != "val")]
    keys = ["model", "set", "phase", "thr"]
    g = df.groupby(keys)[["precision", "recall", "f1"]]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).reset_index()
    tol = float(df["tol"].iloc[0])

    return out, tol


def plot_thresholds(args):
    """
    Precision / recall / F1 vs threshold: thresholds_<P|S>.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    """
    df, tol = pr_frame(args)
    styles = model_styles(args.models, set(df["model"]))
    for ph in PHASES:
        line_grid(
            df[df["phase"] == ph],
            "thr",
            styles,
            args.sets,
            "Threshold",
            args.fig / f"thresholds_{ph}.pdf",
            args.band,
            xticks=np.arange(0, 1.01, 0.2),
        )
    print(f"thresholds: tolerance {tol:g} s (pr_curves.csv)")


def plot_pr(args):
    """
    Precision-recall curves, validation-selected threshold marked: pr.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    """
    df, tol = pr_frame(args)
    styles = model_styles(args.models, set(df["model"]))

    # Selected thresholds: precision and recall in scores.csv, mean over seeds
    sc = read_all(args.dirs, "scores.csv")
    sc = sc[
        (sc["mode"] == "clean")
        & np.isclose(sc["margin"], args.margin)
        & np.isclose(sc["tol"], tol)
        & (sc["set"] != "val")
    ]
    sel = sc.groupby(["model", "set", "phase"])[["precision", "recall"]].mean()

    sets = [s for s in args.sets if s in set(df["set"])]
    fig, ax = plt.subplots(
        len(PHASES),
        len(sets),
        figsize=(3.6 * len(sets) + 1.5, 6.6),
        squeeze=False,
    )
    for r, ph in enumerate(PHASES):
        for c, s in enumerate(sets):
            a = ax[r, c]
            d = df[(df["set"] == s) & (df["phase"] == ph)]
            for model, (label, color, ls) in styles.items():
                g = d[d["model"] == model].sort_values("thr")
                if g.empty:
                    continue
                a.plot(g["recall_mean"], g["precision_mean"], color=color, ls=ls, lw=1.3, label=label)
                if (model, s, ph) in sel.index:
                    p, rc = sel.loc[(model, s, ph)]
                    a.plot(rc, p, "o", color=color, ms=4, mec="black", mew=0.4)
            a.set_xlim(0, 1)
            a.set_ylim(0, 1.02)
            a.grid(alpha=0.25, lw=0.5)
            if r == 0:
                a.set_title(s)
            if r == len(PHASES) - 1:
                a.set_xlabel("Recall")
            if c == 0:
                a.set_ylabel(f"{ph} precision")
    shared_legend(fig, ax)
    fig.tight_layout()
    pcfg.save(fig, args.fig / "pr.pdf")
    print(f"pr: tolerance {tol:g} s; dots = validation-selected threshold (mean over seeds)")


# =============================================================================
# RESIDUALS (AS hist_<set>.pdf)
# =============================================================================
def plot_residuals(args):
    """
    Pick-time residuals of one seed per test set: residuals_<set>.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (dirs, margin, tol, seed, res_bins, sets).
    """
    res = {}
    for d in args.dirs:
        f = Path(d) / "residuals.npz"
        if f.exists():
            with np.load(f) as z:
                res.update({k: z[k] for k in z.files})       # later folders replace earlier keys
    sc = read_all(args.dirs, "scores.csv")
    sc = sc[(sc["mode"] == "clean") & np.isclose(sc["margin"], args.margin) & np.isclose(sc["tol"], args.tol)]
    styles = model_styles(args.models, set(sc["model"]))
    lim = args.tol
    edges = np.linspace(-lim, lim, args.res_bins + 1)

    for s in args.sets:
        models = [m for m in styles if f"clean|{s}|{m}_{args.seed}|P" in res]
        if not models:
            print(f"skip residuals_{s}: no residuals for seed {args.seed}")
            continue
        fig, ax = plt.subplots(len(models), 2, figsize=(11, 2.3 * len(models)), squeeze=False)
        for r, m in enumerate(models):
            for c, ph in enumerate(PHASES):
                a = ax[r, c]
                dt = res.get(f"clean|{s}|{m}_{args.seed}|{ph}", np.array([]))
                row = sc[(sc["run"] == f"{m}_{args.seed}") & (sc["set"] == s) & (sc["phase"] == ph)]
                n_true = int(row["n_true"].iloc[0]) if len(row) else np.nan
                if len(dt):
                    # Histogram, quartiles and statistics
                    a.hist(
                        dt,
                        bins=edges,
                        weights=np.full(len(dt), 1.0 / len(dt)),
                        edgecolor="black",
                        lw=0.5,
                        color="lightblue",
                    )
                    q1, q2, q3 = np.quantile(dt, [0.25, 0.5, 0.75])
                    a.axvline(q1, color="tomato", ls="--", lw=1.5)
                    a.axvline(q2, color="red", ls="-", lw=1.6)
                    a.axvline(q3, color="tomato", ls="--", lw=1.5)
                    txt = (f"Detected: {len(dt)}/{n_true}\nQ1: {q1:.3f} s\nQ2: {q2:.3f} s\n"
                           f"Q3: {q3:.3f} s\nMean: {dt.mean():.3f} s\nStd: {dt.std():.3f} s")
                    a.text(
                        0.98,
                        0.95,
                        txt,
                        transform=a.transAxes,
                        ha="right",
                        va="top",
                        fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.8, lw=0.5),
                    )
                a.set_xlim(-lim, lim)
                a.set_title(f"{styles[m][0]}: {ph} arrivals", fontsize=11)
                if c == 0:
                    a.set_ylabel("Normalized counts", fontsize=10)
                if r == len(models) - 1:
                    a.set_xlabel("Prediction residual [s]", fontsize=11)
        fig.tight_layout()
        pcfg.save(fig, args.fig / f"residuals_{s}.pdf")


# =============================================================================
# EXAMPLES (AS comp_<i>.pdf)
# =============================================================================
def trigger_picks(curve, thr):
    """
    SeisBench trigger rule: on at thr, off below thr/2, pick at the maximum of each segment.

    Parameters
    ----------
    curve : numpy.ndarray
        Probability curve of one phase.
    thr : float
        Threshold.

    Returns
    -------
    list of int
        Pick indices in the curve.
    """
    picks, i, n = [], 0, len(curve)
    while i < n:
        if curve[i] >= thr:
            j = i
            while j < n and curve[j] >= thr / 2:
                j += 1
            picks.append(i + int(np.argmax(curve[i:j])))
            i = j
        else:
            i += 1

    return picks


def plot_examples(args):
    """
    Example windows: 3 traces with the true picks, then one panel per model with
    the labels and the picks at the selected thresholds: examples/<set>_<window>.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (dirs, margin, models, curves).
    """
    ex_dir = Path(args.dirs[0]) / "figures" / "examples"
    files = sorted(ex_dir.glob("*.npz"))
    if not files:
        sys.exit(f"no examples in {ex_dir}: run `python runs/eval_extra.py examples --no-tf32`")
    thr = read_all(args.dirs, "thresholds.csv", model_col="run")
    thr = thr[(thr["mode"] == "clean") & np.isclose(thr["margin"], args.margin)]
    thr = {(r.run, r.phase): float(r.thr) for r in thr.itertuples()}

    for f in files:
        z = dict(np.load(f))
        fs = float(z["fs"])
        x, y = z["x"], z["y"]
        t = np.arange(x.shape[1]) / fs
        runs = [k[:-len("__curve")] for k in z if k.endswith("__curve")]
        styles = model_styles(args.models, {r.rsplit("_", 1)[0] for r in runs})
        runs = [r for m in styles for r in runs if r.rsplit("_", 1)[0] == m]
        if not runs:
            print(f"skip {f.name}: no model curves (rerun eval_extra.py examples)")
            continue
        n = 3 + 1 + len(runs)                          # 3 traces, a spacer, one panel per model
        fig = plt.figure(figsize=(9, 1.45 * n))
        gs = fig.add_gridspec(n, 1, height_ratios=[1, 1, 1, 0.45] + [1] * len(runs), hspace=0.15)
        true = {ph: z[f"true_{ph}"] / fs for ph in PHASES}

        # Traces with the true picks
        for i, comp in enumerate("ENZ"):
            a = fig.add_subplot(gs[i])
            a.plot(t, x[i], color="k", lw=0.6, alpha=0.65, label=comp)
            for ph, col in zip(PHASES, ["blue", "orange"]):
                for tp in true[ph]:
                    a.axvline(tp, color=col, lw=1.8)
            a.set_ylabel("Norm. amp.", fontsize=10)
            a.legend(loc="upper right", fontsize=9, handlelength=1)
            a.set_xlim(t[0], t[-1])
            if i < 2:
                a.set_xticklabels([])
            else:
                a.set_xlabel("Time [s]")

        # One panel per model: labels, curves (--curves) and picks
        for i, run in enumerate(runs):
            a = fig.add_subplot(gs[4 + i])
            curve = z[f"{run}__curve"]
            first, step = z[f"{run}__first_step"]
            tc = (first + step * np.arange(curve.shape[1])) / fs
            a.plot(t, y[0], color="blue", lw=1.1, alpha=0.6, label="True P")
            a.plot(t, y[1], color="orange", lw=1.1, alpha=0.6, label="True S")
            for j, (ph, col) in enumerate(zip(PHASES, ["blue", "orange"])):
                if args.curves:
                    a.plot(tc, curve[j], color=col, ls="--", lw=1.3, label=f"Pred. {ph}")
                th = thr.get((run, ph), np.nan)
                if np.isfinite(th):
                    for k, pk in enumerate(trigger_picks(curve[j], th)):
                        a.axvline(
                            tc[pk],
                            color=col,
                            ls="--",
                            lw=1.8,
                            label=f"Pred. {ph}" if (k == 0 and not args.curves) else None,
                        )
            a.set_ylim(-0.05, 1.1)
            a.set_xlim(t[0], t[-1])
            a.set_ylabel("Probability", fontsize=10)
            a.text(
                0.015,
                0.88,
                styles[run.rsplit("_", 1)[0]][0],
                transform=a.transAxes,
                va="top",
                fontsize=10,
                bbox=dict(facecolor="white", alpha=0.8, lw=0.5),
            )
            a.legend(loc="upper right", fontsize=8, ncol=2)
            if i < len(runs) - 1:
                a.set_xticklabels([])
            else:
                a.set_xlabel("Time [s]")
        pcfg.save(fig, args.fig / "examples" / f"{f.stem}.pdf")


# =============================================================================
# BINS
# =============================================================================
def plot_bins(args):
    """
    F1 by magnitude / distance / depth: bins_<set>.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (dirs, tol, models, bin_sets, band).
    """
    df = read_all(args.dirs, "bins_summary.csv")
    # pandas reads "n/a" as NaN
    df = df[np.isclose(df["tol"], args.tol) & df["bin"].notna() & (df["bin"].astype(str) != "n/a")]
    styles = model_styles(args.models, set(df["model"]))
    variables = [("magnitude", "Magnitude"), ("distance", "Distance [km]"), ("depth", "Depth [km]")]

    for s in args.bin_sets:
        d = df[df["set"] == s]
        if d.empty:
            print(f"skip bins_{s}: no data")
            continue
        fig, ax = plt.subplots(len(PHASES), len(variables), figsize=(14, 6.6), squeeze=False)
        for c, (var, xlabel) in enumerate(variables):
            dv = d[d["variable"] == var]
            order = dv.drop_duplicates("bin").sort_values("bin_index")["bin"].astype(str).tolist()
            pos = {b: i for i, b in enumerate(order)}
            for r, ph in enumerate(PHASES):
                a = ax[r, c]
                for model, (label, color, ls) in styles.items():
                    g = dv[(dv["model"] == model) & (dv["phase"] == ph)]
                    if g.empty:
                        continue
                    g = g.assign(x=g["bin"].map(pos)).sort_values("x")
                    a.plot(g["x"], g["f1_mean"], color=color, ls=ls, lw=1.3, marker="o", ms=2.5, label=label)
                    if args.band:
                        a.fill_between(
                            g["x"],
                            g["f1_mean"] - g["f1_std"].fillna(0),
                            g["f1_mean"] + g["f1_std"].fillna(0),
                            color=color,
                            alpha=0.12,
                            lw=0,
                        )
                a.set_xticks(range(len(order)))
                a.set_xticklabels([b.replace(">=", r"$\geq$").replace("<", r"$<$") for b in order])
                a.grid(alpha=0.25, lw=0.5)
                if r == len(PHASES) - 1:
                    a.set_xlabel(xlabel)
                if c == 0:
                    a.set_ylabel(f"{ph} F1")
        shared_legend(fig, ax)
        fig.tight_layout()
        pcfg.save(fig, args.fig / f"bins_{s}.pdf")


# =============================================================================
# GATE (FIG. 17)
# =============================================================================
def gate_examples(args, mdir, pc):
    """
    gate_examples.pdf: one example window per test set (columns): Z trace with the
    true picks, alpha(t) of the three hybrid blocks, P/S probabilities (--gate-run).

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (sets, gate_run, gate_index, fig).
    mdir : pathlib.Path
        Output folder of runs/measure.py.
    pc : dict
        Colour of each phase.
    """
    f = mdir / "gate_examples.npz"
    if not f.exists():
        print(f"skip gate_examples: no {f}")
        return
    z = np.load(f)
    sets = [s for s in args.sets if f"{s}__x" in z.files and f"{s}__{args.gate_run}__prob" in z.files]
    if not sets:
        print(f"skip gate_examples: no {args.gate_run} examples in {f}")
        return

    fig, ax = plt.subplots(
        3,
        len(sets),
        figsize=(3.6 * len(sets), 7.0),
        sharex="col",
        squeeze=False,
    )
    for c, s in enumerate(sets):
        i = min(args.gate_index, z[f"{s}__x"].shape[0] - 1)
        x, y = z[f"{s}__x"][i], z[f"{s}__y"][i]
        fs = float(common.load_config()["data"]["fs"])
        t = np.arange(x.shape[-1]) / fs
        picks = {ph: t[int(np.argmax(y[k]))] for k, ph in enumerate(PHASES) if y[k].max() > 0.5}

        # Z trace, and the true picks on every row
        a = ax[0, c]
        a.plot(t, x[2], color="k", lw=0.5, alpha=0.7)
        a.set_title(s)
        for r in range(3):
            for ph, tp in picks.items():
                ax[r, c].axvline(tp, color=pc[ph], lw=1.2, alpha=0.8)

        # Gate alpha(t) of each block
        a = ax[1, c]
        for b, label in BLOCKS:
            k = f"{s}__{args.gate_run}__alpha_{b}"
            if k in z.files:
                al = z[k][i]
                a.plot(
                    np.arange(len(al)) * (x.shape[-1] / len(al)) / fs,
                    al,
                    color=pcfg.BLOCK_COLORS[b],
                    lw=1.0,
                    label=label,
                )
        a.set_ylim(min(0.0, a.get_ylim()[0]), 1.05)

        # P / S probabilities
        a = ax[2, c]
        pr = z[f"{s}__{args.gate_run}__prob"][i]
        for k, ph in enumerate(PHASES):
            a.plot(t, pr[k], color=pc[ph], lw=1.0, label=f"{ph} probability")
        a.set_ylim(-0.05, 1.05)
        a.set_xlabel("Time [s]")
        a.set_xlim(t[0], t[-1])
        for r in range(3):
            ax[r, c].grid(alpha=0.25, lw=0.5)

    ax[0, 0].set_ylabel("Z (norm. amp.)")
    ax[1, 0].set_ylabel(r"Gate $\alpha(t)$")
    ax[2, 0].set_ylabel("Probability")
    h1, l1 = ax[1, 0].get_legend_handles_labels()
    h2, l2 = ax[2, 0].get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.03),
        fontsize=11,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pcfg.save(fig, args.fig / "gate_examples.pdf")


def gate_alpha(args, mdir, models, styles, pc):
    """
    gate_alpha.pdf: mean alpha per block away from picks and within +-0.5 s of P / S;
    points = mean over test sets and seeds, bars = min-max (--gate-models).

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (sets, fig).
    mdir : pathlib.Path
        Output folder of runs/measure.py.
    models : list of str
        Model names with TAG.
    styles : dict
        {model: (label, colour, style)}.
    pc : dict
        Colour of each phase.
    """
    f = mdir / "gate_alpha.csv"
    if not f.exists():
        print(f"skip gate_alpha: no {f}")
        return
    g = pd.read_csv(f)
    g = g[g["set"].isin(args.sets) & g["model"].isin(models)]
    kinds = [
        ("alpha_off_mean", "Away from picks", "o"),
        ("alpha_P_mean", "Near P", "s"),
        ("alpha_S_mean", "Near S", "^"),
    ]
    present = [m for m in models if m in set(g["model"])]
    if not present:
        return

    fig, ax = plt.subplots(
        1,
        len(present),
        figsize=(3.6 * len(present), 3.4),
        sharey=True,
        squeeze=False,
    )
    for c, m in enumerate(present):
        a = ax[0, c]
        d = g[g["model"] == m]
        for j, (col, label, mk) in enumerate(kinds):
            for xb, (b, _) in enumerate(BLOCKS):
                v = d.loc[d["block"] == b, col].dropna()
                if v.empty:
                    continue
                xx = xb + (j - 1) * 0.2
                a.errorbar(
                    xx,
                    v.mean(),
                    yerr=[[v.mean() - v.min()], [v.max() - v.mean()]],
                    fmt=mk,
                    color=["#555555", pc["P"], pc["S"]][j],
                    ms=5,
                    capsize=2,
                    label=label if xb == 0 else None,
                )
        a.set_xticks(range(len(BLOCKS)))
        a.set_xticklabels(["Enc. 2", "Enc. 3", "Bottleneck"])
        a.set_title(styles[m][0])
        a.grid(alpha=0.25, lw=0.5)
    ax[0, 0].set_ylabel(r"Mean gate $\alpha$")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    pcfg.save(fig, args.fig / "gate_alpha.pdf")


def gate_spectra(args, mdir, models, styles):
    """
    spectral_weights.pdf: rms |W(f)| per block over [0, f_cut], mean over seeds,
    knots marked.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (raw_weights, fig).
    mdir : pathlib.Path
        Output folder of runs/measure.py.
    models : list of str
        Model names with TAG.
    styles : dict
        {model: (label, colour, style)}.
    """
    f = mdir / "spectral_weights.csv"
    if not f.exists():
        print(f"skip spectral_weights: no {f}")
        return
    w = pd.read_csv(f)
    w = w[w["model"].isin(models)]

    fig, ax = plt.subplots(1, len(BLOCKS), figsize=(12, 3.4), squeeze=False)
    for c, (b, label) in enumerate(BLOCKS):
        a = ax[0, c]
        for m in models:
            d = w[(w["model"] == m) & (w["block"] == b)]
            if d.empty:
                continue
            mean = d.groupby("freq_hz")["w_rms"].mean()
            yv = mean / mean.mean() if not args.raw_weights else mean
            lab, color, ls = styles[m]
            a.plot(mean.index, yv, color=color, ls=ls, lw=1.3, label=lab)
            knots = d[d["is_knot"].astype(str) == "True"].groupby("freq_hz")["w_rms"].mean()
            ky = knots / mean.mean() if not args.raw_weights else knots
            a.plot(knots.index, ky, "o", color=color, ms=3)
        fcut = w.loc[w["block"] == b, "f_cut"]
        if len(fcut):
            a.set_xlim(0, float(fcut.iloc[0]))
        a.set_title(label)
        a.set_xlabel("Frequency [Hz]")
        a.grid(alpha=0.25, lw=0.5)
    ax[0, 0].set_ylabel(r"rms $|W(f)|$" + ("" if args.raw_weights else " / mean"))
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, -0.08), fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    pcfg.save(fig, args.fig / "spectral_weights.pdf")


def plot_gate(args):
    """
    Three files from runs/measure.py gate / spectra (--measure): gate_examples.pdf,
    gate_alpha.pdf and spectral_weights.pdf.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (measure, gate_models, ...).
    """
    mdir = Path(args.measure)
    models = [m + TAG if not m.endswith(TAG) else m for m in args.gate_models]
    styles = {m: pcfg.MAIN.get(base(m)) or pcfg.ABLATIONS.get(base(m)) or (base(m), "#000000", "-") for m in models}
    pc = {"P": "blue", "S": "orange"}

    gate_examples(args, mdir, pc)
    gate_alpha(args, mdir, models, styles, pc)
    gate_spectra(args, mdir, models, styles)


# =============================================================================
# MAIN
# =============================================================================
FIGURES = {
    "scenarios": plot_scenarios,
    "residuals": plot_residuals,
    "overlap": plot_overlap,
    "thresholds": plot_thresholds,
    "pr": plot_pr,
    "length": plot_length,
    "examples": plot_examples,
    "bins": plot_bins,
    "gate": plot_gate,
}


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
    p.add_argument("figures", nargs="+", choices=list(FIGURES) + ["all"])
    p.add_argument(
        "--dirs",
        nargs="+",
        default=["results/test_eval", "results/test_eval_unet", "results/test_eval_original"],
    )
    p.add_argument("--fig", type=Path, default=Path("results/figures"))
    p.add_argument(
        "--models",
        nargs="+",
        default=["main"],
        help="main, ablations, or run names without seed",
    )
    p.add_argument("--sets", nargs="+", default=SETS)
    p.add_argument(
        "--macro",
        action="store_const",
        const=["macro"],
        default=[],
        help="add a macro-average column to the line figures",
    )
    p.add_argument("--bin-sets", nargs="+", default=["all"], help="bins: 'all' (pooled) and/or test sets")
    p.add_argument("--tol", type=float, default=0.5, help="s")
    p.add_argument("--margin", type=float, default=5.0, help="s, edge margin (not for length)")
    p.add_argument("--length-margin", type=float, default=0.0, help="s, length test")
    p.add_argument("--seed", type=int, default=42, help="residuals: run shown")
    p.add_argument("--res-bins", type=int, default=40)
    p.add_argument("--band", action="store_true", help="+-1 std over seeds")
    p.add_argument("--curves", action="store_true", help="examples: draw the probability curves")
    p.add_argument("--measure", default="results/measure", help="gate: runs/measure.py output")
    p.add_argument("--gate-models", nargs="+", default=["16_full", "12_full", "6_full"])
    p.add_argument("--gate-run", default="12_full-shift-crop_42", help="gate: model of the example windows")
    p.add_argument("--gate-index", type=int, default=0, help="gate: example window per set")
    p.add_argument("--raw-weights", action="store_true", help="gate: |W(f)| not divided by its mean")
    p.add_argument("--no-tex", action="store_true")
    args = p.parse_args()

    return args


def main():
    """
    Makes the chosen figures.
    """
    args = parse_args()
    setup(args)
    todo = list(FIGURES) if "all" in args.figures else args.figures
    for name in todo:
        print(f"-- {name}")
        FIGURES[name](args)


if __name__ == "__main__":
    main()
