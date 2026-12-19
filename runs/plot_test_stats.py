"""
Fig. 9: magnitude, epicentral distance and depth of the test windows (2026-12-12).

Reads test_stats_windows.csv (written by runs/test_stats.py; CREW distance already
in km). Same layout as the first submission's figure: three rows, log y-axis for
distance and depth; the histograms are now stacked by test set. Windows without
metadata (STEAD noise) are left out.

    python runs/test_stats.py            # first, writes the data
    python runs/plot_test_stats.py
    python runs/plot_test_stats.py --no-tex --bins 40 --fig results/test_eval/figures/test_stats.png
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common             # noqa: E402  (sets the working directory)

import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
import utils.plot_config as pcfg       # noqa: E402
import pandas as pd                     # noqa: E402
import numpy as np                      # noqa: E402

VARS = [
    ("magnitude", "Magnitude", "Magnitude distribution", False),
    ("distance_km", "Distance [km]", "Distance distribution", True),
    ("depth_km", "Depth [km]", "Depth distribution", True),
]


# =============================================================================
# FIGURE
# =============================================================================
def main():
    """
    Plots the stacked histograms of magnitude, distance and depth per test set.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", default="results/test_eval/test_stats_windows.csv")
    p.add_argument("--fig", default="results/test_eval/figures/test_stats.pdf")
    p.add_argument("--bins", type=int, default=30)
    p.add_argument("--no-tex", action="store_true", help="don't use LaTeX for the text")
    args = p.parse_args()

    if not args.no_tex:
        pcfg.use_tex()

    # Test sets in the order of SET_COLORS, then any other
    win = pd.read_csv(args.data)
    sets = [s for s in pcfg.SET_COLORS if s in set(win["dataset"])] + \
           [s for s in win["dataset"].unique() if s not in pcfg.SET_COLORS]

    fig, ax = plt.subplots(3, figsize=(12, 11))
    for a, (col, xlabel, title, logy) in zip(ax, VARS):
        v = win[col].to_numpy(dtype=float)
        ok = np.isfinite(v)
        edges = np.linspace(v[ok].min(), v[ok].max(), args.bins + 1)
        data = [win.loc[(win["dataset"] == s) & ok, col].to_numpy(dtype=float) for s in sets]
        a.hist(
            data,
            bins=edges,
            stacked=True,
            edgecolor=pcfg.EDGE,
            linewidth=0.5,
            color=[pcfg.SET_COLORS.get(s, "lightgray") for s in sets],
            label=sets,
        )
        a.set_title(title, fontsize=18)
        a.set_xlabel(xlabel, fontsize=14)
        a.set_ylabel("Samples", fontsize=13)
        a.set_xlim(edges[0], edges[-1])
        if logy:
            a.set_yscale("log")
    ax[0].legend(fontsize=12, ncol=len(sets), loc="upper right")

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.4)
    pcfg.save(fig, args.fig)


if __name__ == "__main__":
    main()
