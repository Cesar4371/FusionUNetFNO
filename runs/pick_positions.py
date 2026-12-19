"""
Arrival positions in the training windows, with and without random placement
(shift + crop), for the manuscript sentence "Random placement was essential ...
(STEAD P between 5 and 8 s; 88 % of CEED P between 30 and 35 s)".

Reads only the metadata (no waveforms): the training SeismoDataset is built as
in runs/run_common.make_datasets (same split, exclusions, balance and seed, so
the same windows the reported runs were trained on), and each window's picks are
taken from its index entry.

  without   window-relative picks of the tiled windows (data.tile_offset is
            applied: ETHZ windows start at a per-trace offset)
  with      the same windows after one draw of the random crop (data.crop) and
            the random shift (data.shift), applied to the pick positions with
            the rules of SeismoDataset.__getitem__ / dp.random_shift. Training
            draws new values every epoch; this is one draw per window.

Every pick inside the window is counted (as in the labels), not only the first.

    python runs/pick_positions.py compute        # writes the npz and the summary
    python runs/pick_positions.py plot           # one figure, every histogram

Writes to --out (default results/pick_positions):
  positions.npz           <case>_<dataset>_<phase> arrays, in samples (fs = data.fs)
  positions_summary.csv   count, median, quartiles, 5th/95th percentiles (s) and
                          the share inside --ranges, per case, dataset and phase
  pick_positions.pdf      2 rows (without / with) x one column per dataset
"""
from pathlib import Path
import argparse
import csv
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as rc                # noqa: E402  (sets the working directory and sys.path)

import utils.plot_config as pcfg       # noqa: E402
import numpy as np                     # noqa: E402

CASES = ("without", "with")
PHASES = ("P", "S")


# =============================================================================
# RANDOM PLACEMENT
# =============================================================================
def place(sample, ds, crop_ids, cfg, rng):
    """
    Picks of one window after one crop draw and one shift draw.

    Parameters
    ----------
    sample : dict
        Index entry of the window (start, dataset_id, trace_p, trace_s).
    ds : SeismoDataset
        Training dataset (window length and extended range).
    crop_ids : set of int
        Dataset ids with random crop.
    cfg : dict
        Configuration (data.shift).
    rng : numpy.random.Generator
        Random generator, drawn in the order crop, shift probability, shift.

    Returns
    -------
    p, s : list of int
        P and S picks inside the window, in samples.
    """
    N = ds.length
    start = sample["start"]

    # Random crop: start anywhere in ext_range with a full window (as __getitem__)
    if sample["dataset_id"] in crop_ids:
        lo, hi = ds.ext_range(sample)
        last = hi - N
        if last > lo:
            start = int(rng.integers(lo, last + 1))
    p = [x - start for x in sample["trace_p"] if 0 <= x - start < N]
    s = [x - start for x in sample["trace_s"] if 0 <= x - start < N]

    # Random shift (dp.random_shift on the picks only)
    sh = cfg["data"]["shift"]
    if (p or s) and rng.random() < sh["prob"]:
        first = int(min(p if p else s))
        k_max = min(int(sh["max"]), N - 1 - int(sh["min_after"]) - first)
        if k_max >= 1:
            k = int(rng.integers(1, k_max + 1))
            p = [x + k for x in p if x + k < N]
            s = [x + k for x in s if x + k < N]

    return p, s


# =============================================================================
# COMPUTE
# =============================================================================
def compute(args):
    """
    Writes the pick positions of every case, dataset and phase, and their summary.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (out, ranges).
    """
    cfg = rc.load_config()
    names = [d["name"] for d in cfg["data"]["datasets"]]

    # Same arguments as training; no cache needed (no waveform is read)
    train, _ = rc.make_datasets(
        cfg,
        use_cache=False,
        shift=True,
        crop=True,
    )
    crop_ids = set(rc.dataset_ids(cfg, cfg["data"]["crop"]["datasets"]))
    rng = np.random.default_rng(cfg["seed"])

    # Positions per case, dataset and phase
    pos = {(c, n, ph): [] for c in CASES for n in names for ph in PHASES}
    for smp in train.samples:
        n = names[smp["dataset_id"]]
        pos[("without", n, "P")] += list(smp["p_picks"])
        pos[("without", n, "S")] += list(smp["s_picks"])
        p, s = place(smp, train, crop_ids, cfg, rng)
        pos[("with", n, "P")] += p
        pos[("with", n, "S")] += s

    # Arrays
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {f"{c}_{n}_{ph}": np.asarray(v, dtype=np.float32) for (c, n, ph), v in pos.items()}
    np.savez(
        out / "positions.npz",
        fs=cfg["data"]["fs"],
        length=cfg["data"]["length"],
        datasets=np.array(names),
        **arrays,
    )

    # Summary
    fs = cfg["data"]["fs"]
    ranges = [tuple(float(v) for v in r.split("-")) for r in args.ranges]
    n_windows = {n: sum(1 for s in train.samples if names[s["dataset_id"]] == n) for n in names}
    with open(out / "positions_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        header = [
            "case",
            "dataset",
            "phase",
            "windows",
            "picks",
            "median_s",
            "q25_s",
            "q75_s",
            "p05_s",
            "p95_s",
        ]
        w.writerow(header + [f"share_{a:g}-{b:g}s" for a, b in ranges])
        for (c, n, ph), v in pos.items():
            t = np.asarray(v) / fs
            if not len(t):
                w.writerow([c, n, ph, n_windows[n], 0] + [""] * (5 + len(ranges)))
                continue
            q = np.percentile(t, [50, 25, 75, 5, 95])
            share = [np.mean((t >= a) & (t < b)) for a, b in ranges]
            w.writerow(
                [c, n, ph, n_windows[n], len(t)]
                + [f"{x:.2f}" for x in q]
                + [f"{x:.3f}" for x in share]
            )
    print(f"Wrote {out / 'positions.npz'} and {out / 'positions_summary.csv'}")


# =============================================================================
# PLOT
# =============================================================================
def plot(args):
    """
    Histograms of the pick positions: one row per case, one column per dataset.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (out, bin, show).
    """
    import matplotlib.pyplot as plt
    pcfg.use_tex()

    out = Path(args.out)
    d = np.load(out / "positions.npz")
    fs, length = float(d["fs"]), int(d["length"])
    names = [str(n) for n in d["datasets"]]
    bins = np.arange(0, length / fs + args.bin, args.bin)

    fig, ax = plt.subplots(
        len(CASES),
        len(names),
        figsize=(3.2 * len(names), 5.2),
        sharex=True,
        squeeze=False,
    )
    titles = {"without": "Without random placement", "with": "With random placement"}
    for i, c in enumerate(CASES):
        for j, n in enumerate(names):
            a = ax[i, j]
            for ph in PHASES:
                t = d[f"{c}_{n}_{ph}"] / fs
                a.hist(
                    t,
                    bins=bins,
                    histtype="step",
                    lw=1.4,
                    color=pcfg.PHASE_COLORS[ph],
                    density=True,
                    label=f"{ph} ({len(t):,})".replace(",", "{,}"),
                )
            a.legend(fontsize=8, loc="upper right")
            a.grid(alpha=0.3)

            # Titles on the first row, x labels on the last, y labels on the first column
            if i == 0:
                a.set_title(n, fontsize=12)
            if i == len(CASES) - 1:
                a.set_xlabel("Arrival position in the window [s]", fontsize=10)
                a.set_xticks(np.arange(0, 61, 10))
            if j == 0:
                a.set_ylabel(f"{titles[c]}\nDensity", fontsize=10)

    ax[0, 0].set_xlim(0, length / fs)
    fig.tight_layout()
    fig.savefig(out / "pick_positions.pdf", bbox_inches="tight")
    print(f"Wrote {out / 'pick_positions.pdf'}")
    if args.show:
        plt.show()


# =============================================================================
# MAIN
# =============================================================================
def main():
    """
    Runs the compute or plot step.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("step", choices=["compute", "plot"])
    ap.add_argument("--out", default="results/pick_positions")
    ap.add_argument(
        "--ranges",
        nargs="+",
        default=["5-8", "30-35"],
        help="ranges in s for the share columns of the summary (compute)",
    )
    ap.add_argument("--bin", type=float, default=1.0, help="histogram bin width in s (plot)")
    ap.add_argument("--show", action="store_true", help="also open the figure (plot)")
    args = ap.parse_args()
    compute(args) if args.step == "compute" else plot(args)


if __name__ == "__main__":
    main()
