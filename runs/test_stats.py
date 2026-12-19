"""
Magnitude, epicentral distance and depth of the test windows (Fig. 9 data, 2026-12-12).

No inference. Reads <set>_stats.csv from --out (default results/test_eval; written
by eval_test.py infer, clean windows, same windows as the main table). CREW distances
are stored in degrees and are converted to km with evaluation.bins.deg_to_km.
Windows without metadata (STEAD noise traces) are counted but left out of the
statistics. No figures: runs/plot_test_stats.py plots test_stats_windows.csv.

Writes, to --out:
  test_stats_windows.csv   one row per window: dataset, magnitude, distance_km, depth_km
  test_stats_summary.csv   per set and "all" (pooled), per variable: n_windows, n_valid,
                           min, p01, p05, p25, median, p75, p95, p99, max, mean, and the
                           fraction of valid windows in the ranges checked in the text
                           (--mag-range, --dist-max, --depth-max)

    python runs/test_stats.py
    python runs/test_stats.py --mag-range 1 4 --dist-max 200 --depth-max 650
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common             # noqa: E402  (sets the working directory)

import pandas as pd                     # noqa: E402
import numpy as np                      # noqa: E402

COLS = {"magnitude": "magnitude", "distance": "distance_km", "depth": "depth_km"}
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


# =============================================================================
# STATISTICS
# =============================================================================
def describe(values, ranges):
    """
    Statistics of one variable.

    Parameters
    ----------
    values : pandas.Series
        Values of the windows; missing or non-numeric ones are not valid.
    ranges : dict
        {column name: (lo, hi)}; each adds the fraction of valid values in [lo, hi].

    Returns
    -------
    dict
        n_windows and n_valid; with valid values also min, max, mean, the
        QUANTILES (p01, ..., median, ..., p99) and the range fractions.
    """
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    n_win = len(v)
    v = v[np.isfinite(v)]
    row = {"n_windows": n_win, "n_valid": len(v)}
    if len(v) == 0:
        return row

    q = np.quantile(v, QUANTILES)
    row.update({"min": v.min(), "max": v.max(), "mean": v.mean()})
    for p, x in zip(QUANTILES, q):
        row["median" if p == 0.5 else f"p{round(p * 100):02d}"] = x
    for name, (lo, hi) in ranges.items():
        row[name] = float(np.mean((v >= lo) & (v <= hi)))

    return row


# =============================================================================
# MAIN
# =============================================================================
def main():
    """
    Writes the per-window table and the summary statistics.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--out", default="results/test_eval")
    p.add_argument("--sets", nargs="+", default=None, help="test sets (default: evaluation.sets)")
    p.add_argument("--mag-range", nargs=2, type=float, default=[1.0, 4.0])
    p.add_argument("--dist-max", type=float, default=200.0, help="km")
    p.add_argument("--depth-max", type=float, default=650.0, help="km")
    args = p.parse_args()

    cfg = common.load_config()
    ev = cfg["evaluation"]
    deg_to_km = ev["bins"].get("deg_to_km", {})
    out = Path(args.out)

    # Windows of every test set
    frames = []
    for set_name in args.sets or ev["sets"]:
        f = out / f"{set_name}_stats.csv"
        if not f.exists():
            print(f"skip {set_name}: no {f.name}")
            continue
        st = pd.read_csv(f)
        st["dataset"] = set_name        # val_stats mixes sets; test files hold one
        for c in COLS:
            st[c] = pd.to_numeric(st[c], errors="coerce")
        if set_name in deg_to_km:
            st["distance"] = st["distance"] * float(deg_to_km[set_name])
        frames.append(st[["dataset", *COLS]].rename(columns=COLS))
        print(f"read {set_name}: {len(st)} windows")
    if not frames:
        sys.exit(f"no <set>_stats.csv in {out}")

    win = pd.concat(frames, ignore_index=True)
    win.to_csv(out / "test_stats_windows.csv", index=False)

    # Statistics per set and pooled
    lo_m, hi_m = args.mag_range
    ranges = {
        "magnitude": {f"frac_{lo_m:g}_{hi_m:g}": (lo_m, hi_m)},
        "distance": {f"frac_le_{args.dist_max:g}km": (-np.inf, args.dist_max)},
        "depth": {f"frac_le_{args.depth_max:g}km": (-np.inf, args.depth_max)},
    }
    rows = []
    groups = [(s, win[win["dataset"] == s]) for s in win["dataset"].unique()] + [("all", win)]
    for set_name, g in groups:
        for var, col in COLS.items():
            rows.append({"set": set_name, "variable": col, **describe(g[col], ranges[var])})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "test_stats_summary.csv", index=False, float_format="%.4g")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summ.drop(columns=["p01", "p99", "mean"], errors="ignore").to_string(index=False))
    print(f"wrote {out / 'test_stats_windows.csv'} and {out / 'test_stats_summary.csv'}")


if __name__ == "__main__":
    main()
