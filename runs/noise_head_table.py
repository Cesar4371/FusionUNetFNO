"""
Noise-head ablation table: FUFNO 12 with the third (noise) output
(`aux_head`, 3 sigmoid outputs P/S/N) vs without it (`full`, 2 outputs P/S).
Same data, split, augmentation (shift + crop), loss weights and 3 seeds.

No new inference: reads results/test_eval/summary.csv (written by
`eval_test.py score`; mean +- std over seeds, thresholds chosen on validation)
and the parameter counts in results/measure/speed_<host>.csv (`measure.py speed`).

Writes <out>/noise_head.csv (long format) and <out>/noise_head.md
(one table per mode and phase; F1 mean +- std, AP mean, precision/recall, and
the difference aux - full). Default: margin 5 s, tolerance 0.5 s (main protocol).

    python runs/noise_head_table.py
    python runs/noise_head_table.py --tol 0.1 0.2 0.5 --margin 0.0 5.0
"""
from pathlib import Path
import pandas as pd
import argparse

MODELS = {"full": "12_full-shift-crop", "aux_head": "12_aux_head-shift-crop"}
SETS = ["val", "STEAD", "CEED", "INSTANCE", "ETHZ", "CREW", "macro"]


# =============================================================================
# TABLE
# =============================================================================
def main():
    """
    Writes the noise-head comparison as CSV and Markdown.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--summary", default="results/test_eval/summary.csv")
    p.add_argument(
        "--speed",
        default=None,
        help="measure.py speed csv (default: first results/measure/speed_*.csv)",
    )
    p.add_argument("--out", default="results/test_eval")
    p.add_argument("--tol", nargs="+", type=float, default=[0.5])
    p.add_argument("--margin", nargs="+", type=float, default=[5.0])
    args = p.parse_args()

    # Scores of the two models
    root = Path(__file__).resolve().parent.parent
    summ = pd.read_csv(root / args.summary)
    summ = summ[summ.model.isin(MODELS.values()) & summ.tol.isin(args.tol) & summ.margin.isin(args.margin)]
    missing = set(MODELS.values()) - set(summ.model)
    if missing:
        raise SystemExit(f"not in {args.summary}: {sorted(missing)}")
    bad = summ[summ.f1_count != 3]
    if len(bad):
        print(f"warning: {len(bad)} rows without 3 seeds (f1_count != 3)")

    # Parameter counts
    params = {}
    speed = Path(args.speed) if args.speed else next(iter(sorted((root / "results/measure").glob("speed_*.csv"))), None)
    if speed is not None and (root / speed).exists():
        sp = pd.read_csv(root / speed)
        for k, m in MODELS.items():
            v = sp.loc[sp.model == m, "params"]
            if len(v):
                params[k] = int(v.iloc[0])

    # One row per mode, margin, tolerance, phase and set; one column per model
    inv = {v: k for k, v in MODELS.items()}
    summ = summ.assign(variant=summ.model.map(inv))
    cols = ["precision_mean", "recall_mean", "f1_mean", "f1_std", "ap_mean", "f1_count"]
    wide = summ.pivot_table(
        index=["mode", "margin", "tol", "phase", "set"],
        columns="variant",
        values=cols,
    )
    wide.columns = [f"{c}_{v}" for c, v in wide.columns]
    wide = wide.reset_index()
    wide["d_f1"] = wide.f1_mean_aux_head - wide.f1_mean_full
    wide["d_ap"] = wide.ap_mean_aux_head - wide.ap_mean_full
    # Difference larger than the larger of the two seed std's
    wide["d_f1_gt_std"] = wide.d_f1.abs() > wide[["f1_std_full", "f1_std_aux_head"]].max(axis=1)
    wide["set"] = pd.Categorical(wide["set"], SETS, ordered=True)
    wide = wide.sort_values(["mode", "margin", "tol", "phase", "set"])

    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out / "noise_head.csv", index=False)

    # Markdown tables
    lines = [
        "# Noise-head ablation (FUFNO 12, 3 seeds)",
        "",
        f"Source: `{args.summary}`. full = 2 outputs (P, S); aux_head = 3 outputs (P, S, N).",
        "Parameters: " + ", ".join(f"{k} {params[k]:,}" if k in params else f"{k} n/a" for k in MODELS) + ".",
        "F1 mean ± std over seeds; AP mean; P/R = precision/recall mean; Δ = aux_head − full; "
        "* = |ΔF1| larger than both seed std's.",
        "",
    ]
    f = lambda x: f"{x:.3f}"
    for (mode, margin, tol, phase), g in wide.groupby(["mode", "margin", "tol", "phase"], observed=True):
        lines += [
            f"## {mode}, {phase}, margin {margin:g} s, tol {tol:g} s",
            "",
            "| Set | F1 full | F1 aux_head | ΔF1 | AP full | AP aux_head | P/R full | P/R aux_head |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, r in g.iterrows():
            star = "*" if r.d_f1_gt_std else ""
            lines.append(
                f"| {r.set} | {f(r.f1_mean_full)} ± {f(r.f1_std_full)} | {f(r.f1_mean_aux_head)} ± "
                f"{f(r.f1_std_aux_head)} | {r.d_f1:+.3f}{star} | {f(r.ap_mean_full)} | {f(r.ap_mean_aux_head)} | "
                f"{f(r.precision_mean_full)}/{f(r.recall_mean_full)} | "
                f"{f(r.precision_mean_aux_head)}/{f(r.recall_mean_aux_head)} |"
            )
        lines.append("")
    (out / "noise_head.md").write_text("\n".join(lines))
    print(f"wrote {out / 'noise_head.csv'} and {out / 'noise_head.md'}")


if __name__ == "__main__":
    main()
