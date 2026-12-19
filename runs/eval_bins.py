"""
Test scores by magnitude, epicentral distance and depth (Reviewer 2, 2026-12-01).

No new inference. Reads, from --out (default results/test_eval):
  <set>_clean.npz   true picks and trigger-rule candidates of every run (eval_test.py infer)
  <set>_stats.csv   magnitude / distance / depth per window, same order as the npz windows
  thresholds.csv    threshold of each run, mode, margin and phase, chosen on validation
Settings: configs/fufno.yaml evaluation.bins (bin edges, margin, tolerances).

The counting is eval_test.phase_counts with the window's bin as its group, so a
bin's precision uses the predictions in windows of that bin, and its recall the
true picks in those windows. Clean windows only; the edge margin and the
validation thresholds are those of the main table.

Writes:
  bins_scores.csv    one row per run, set (each test set and "all" = pooled counts
                     over the test sets), variable, bin, phase, tolerance
  bins_summary.csv   mean +- std over seeds per model (n_true is the same for every run)

    python runs/eval_bins.py
    python runs/eval_bins.py --out results/test_eval --sets INSTANCE CEED
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_test as et                  # noqa: E402  (sets the working directory and sys.path)

import run_common as common             # noqa: E402
import pandas as pd                     # noqa: E402
import numpy as np                      # noqa: E402

VARIABLES = ("magnitude", "distance", "depth")


# =============================================================================
# BINS
# =============================================================================
def bin_labels(edges):
    """
    Labels of the bins [e_i, e_i+1) and [e_last, inf), plus "n/a" for missing values.

    Parameters
    ----------
    edges : list of float
        Lower edges of the bins; the first may be -inf.

    Returns
    -------
    list of str
        One label per bin, then "n/a".
    """
    labels = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else np.inf
        if np.isinf(lo):
            labels.append(f"<{hi:g}")
        elif np.isinf(hi):
            labels.append(f">={lo:g}")
        else:
            labels.append(f"{lo:g}-{hi:g}")

    return labels + ["n/a"]


def bin_ids(values, edges):
    """
    Bin index of each value.

    Parameters
    ----------
    values : pandas.Series
        Values of the windows.
    edges : list of float
        Lower edges of the bins.

    Returns
    -------
    numpy.ndarray
        Bin index per value; missing values get the last index (n/a).
    """
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    idx = np.searchsorted(np.asarray(edges, dtype=float), v, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 1)
    idx[np.isnan(v)] = len(edges)

    return idx


# =============================================================================
# MAIN
# =============================================================================
def main():
    """
    Counts the picks per bin of every run and set, and writes the scores
    and their summary over seeds.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--out", default="results/test_eval")
    p.add_argument("--sets", nargs="+", default=None, help="test sets (default: evaluation.sets)")
    args = p.parse_args()

    # Settings
    cfg = common.load_config()
    ev = cfg["evaluation"]
    et.check_pick_rule(ev)
    bc = ev["bins"]
    out = Path(args.out)
    grid = et.pr_grid(ev)
    margin = float(bc["margin"])
    tol_s = [float(t) for t in bc["tolerances"]]
    edges = {v: [float(e) for e in bc[v]] for v in VARIABLES}
    labels = {v: bin_labels(edges[v]) for v in VARIABLES}

    # Validation thresholds: index in the threshold grid per run and phase
    thr = pd.read_csv(out / "thresholds.csv")
    thr = thr[(thr["mode"] == "clean") & np.isclose(thr["margin"], margin)]
    sel = {(r.run, r.phase): int(np.argmin(np.abs(grid - r.thr))) for r in thr.itertuples()}

    # Counts per bin
    sets = args.sets or ev["sets"]
    counts = {}         # (run, set, var, phase, tol) -> (n_true[G], n_pred[G], tp[G])
    for set_name in sets:
        npz, stats = out / f"{set_name}_clean.npz", out / f"{set_name}_stats.csv"
        if not npz.exists() or not stats.exists():
            print(f"skip {set_name}: no {npz.name} or {stats.name}")
            continue
        f = dict(np.load(npz))
        st = pd.read_csv(stats)
        n_win = int(f["n_windows"])
        if len(st) != n_win:
            raise RuntimeError(f"{set_name}: {len(st)} stats rows for {n_win} windows")
        if set_name in bc.get("deg_to_km", {}):
            st["distance"] = pd.to_numeric(st["distance"], errors="coerce") * float(bc["deg_to_km"][set_name])
        fs, n = float(f["fs"]), int(f["length"])
        lo, hi = margin * fs, n - margin * fs
        tols = [t * fs for t in tol_s]
        runs = f["runs"].tolist()
        for var in VARIABLES:
            gid = bin_ids(st[var], edges[var])
            G = len(labels[var])
            for run in runs:
                for ph in et.PHASES:
                    if (run, ph) not in sel:
                        raise KeyError(f"{run} {ph}: no clean threshold at margin {margin:g} in thresholds.csv")
                    j = sel[(run, ph)]
                    n_true, n_pred, tp, _ = et.phase_counts(
                        f,
                        run,
                        ph,
                        gid,
                        G,
                        lo,
                        hi,
                        grid,
                        tols,
                        fs,
                        max(tols),
                    )
                    for k, t in enumerate(tol_s):
                        counts[(run, set_name, var, ph, t)] = (n_true, n_pred[:, j], tp[:, k, j])
        print(f"counted {set_name} ({n_win} windows, {len(runs)} runs)", flush=True)

    if not counts:
        sys.exit(f"nothing to count in {out}")

    # Pooled over the test sets ("all"): sum the counts of each set
    pooled = {}
    for (run, s, var, ph, t), c in counts.items():
        key = (run, "all", var, ph, t)
        pooled[key] = c if key not in pooled else tuple(a + b for a, b in zip(pooled[key], c))
    counts.update(pooled)

    # Scores per run
    rows = []
    for (run, s, var, ph, t), (nt, npd, tp) in counts.items():
        prec, rec, f1 = et.prf(tp, npd, nt)
        model, seed = run.rsplit("_", 1)
        for g, lab in enumerate(labels[var]):
            rows.append(dict(
                run=run,
                model=model,
                seed=int(seed),
                set=s,
                variable=var,
                bin=lab,
                bin_index=g,
                phase=ph,
                tol=t,
                n_true=int(nt[g]),
                n_pred=int(npd[g]),
                tp=int(tp[g]),
                precision=prec[g],
                recall=rec[g],
                f1=f1[g],
            ))
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "bins_scores.csv", index=False)

    # Mean +- std over seeds
    keys = ["model", "set", "variable", "bin", "bin_index", "phase", "tol"]
    summ = scores.groupby(keys)[["precision", "recall", "f1"]].agg(["mean", "std", "count"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    nt = scores.groupby(keys)["n_true"].first().reset_index()
    summ = summ.merge(nt, on=keys).sort_values(keys)
    summ.to_csv(out / "bins_summary.csv", index=False)
    print(f"wrote {out / 'bins_scores.csv'} and {out / 'bins_summary.csv'}")


if __name__ == "__main__":
    main()
