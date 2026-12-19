"""
Compare the design runs on the VALIDATION split only:
P+S validation loss and pick metrics, so 2- and 3-output models can be compared.

    python runs/eval_design.py                       # every weights/model_PS_12_*-design_42.pth
    python runs/eval_design.py --runs 12_full-design 12_no_aux_head-design
    python runs/eval_design.py --max-windows 2000    # quick check

Per run:
  - loss_PS: BCEWithLogitsLoss(pos_weight = training.loss.pos_weight[:2]) on the P and S
    channels only. For the 2-output runs it equals their logged validation loss
    (up to float rounding), which checks the script.
  - picks: scipy.signal.find_peaks(sigmoid(logit), height=thr, distance=--dmin), one-to-one
    Hungarian matching (scipy.optimize.linear_sum_assignment) on |dt|, accepted if |dt| <= tol.
    Unmatched picks are FP, unmatched labels FN. Thresholds 0.1..0.9, tolerances 0.1/0.2/0.5 s.
  - true picks: peaks (height >= 0.5) of the Gaussian label channels, i.e. the original picks
    and the multiples, rounded to the nearest sample (<= 0.005 s). A pick whose label peak
    sits on the first or last sample is missed (find_peaks ignores edges).
  - residuals: mean and std of (pred - true) in s for the matches at thr 0.5, tol 0.5 s.

  - per dataset (STEAD, CEED, CREW, ETHZ, from each window's dataset_id): the same counts,
    with F1 at the threshold chosen on all validation windows (no per-dataset tuning).

Writes logs/design_eval.csv (one row per run, dataset ('all' or a name), phase, tol, thr)
and prints a summary.
This is a provisional protocol for choosing the design; runs/eval_test.py has the final one.
"""
from pathlib import Path
import argparse
import copy
import glob
import csv
import sys
import re

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common  # noqa: E402  (sets the working directory and sys.path)

from scipy.optimize import linear_sum_assignment     # noqa: E402
from scipy.signal import find_peaks                  # noqa: E402
from torch.utils.data import Subset                  # noqa: E402
import utils.config as uc                            # noqa: E402
import torch.nn as nn                                # noqa: E402
import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRS = np.round(np.arange(0.1, 0.91, 0.1), 2)
TOLS = (0.1, 0.2, 0.5)
PHASES = ("P", "S")
FAR = 1e9                                            # cost of pairs farther apart than tol


# =============================================================================
# RUN NAMES
# =============================================================================
def parse_name(name):
    """
    Base channels, ablation and normalization of a run name.
    '12_full-peak-design' -> (12, 'full', 'peak'). Ablation names have no '-'.

    Parameters
    ----------
    name : str
        Run name, without the seed.

    Returns
    -------
    base_ch : int
        Base channels.
    abl : str
        Ablation name.
    norm : str
        'peak' or 'zscore'.
    """
    m = re.fullmatch(r"(\d+)_([^-]+)(.*)", name)
    if m is None:
        raise ValueError(f"Can't parse run name: {name}")
    base_ch, abl, rest = int(m.group(1)), m.group(2), m.group(3)
    norm = "peak" if "-peak" in rest else "zscore"

    return base_ch, abl, norm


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


# =============================================================================
# MATCHING AND WINDOWS
# =============================================================================
def match(true, pred, tol):
    """
    One-to-one matching of predicted and true picks (Hungarian, on |dt|).

    Parameters
    ----------
    true : numpy.ndarray
        True picks, in samples.
    pred : numpy.ndarray
        Predicted picks, in samples.
    tol : float
        Tolerance, in samples.

    Returns
    -------
    n_match : int
        Number of matches with |dt| <= tol.
    residuals : numpy.ndarray
        pred - true of the matches, in samples.
    """
    if len(true) == 0 or len(pred) == 0:
        return 0, np.empty(0)
    d = pred[None, :] - true[:, None]
    cost = np.where(np.abs(d) <= tol, np.abs(d), FAR)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] <= tol
    n_match = int(ok.sum())
    residuals = d[r[ok], c[ok]]

    return n_match, residuals


def window_groups(ds, names):
    """
    Dataset name of every window, in loader order (the validation loader isn't shuffled).

    Parameters
    ----------
    ds : SeismoDataset or torch.utils.data.Subset
        Validation dataset.
    names : list of str
        Dataset names, indexed by dataset_id.

    Returns
    -------
    list of str
        Dataset name per window.
    """
    idx = list(ds.indices) if isinstance(ds, Subset) else range(len(ds))
    base = ds.dataset if isinstance(ds, Subset) else ds
    groups = [names[base.samples[i]["dataset_id"]] for i in idx]

    return groups


# =============================================================================
# EVALUATION
# =============================================================================
def evaluate(
    model,
    loader,
    groups,
    pos_weight,
    fs,
    dmin,
):
    """
    Validation P+S loss (all windows), and TP / predicted / true pick counts per
    (group, phase, tol, thr), where group 0 is all windows and the others are the
    datasets in `groups`. Residuals (all windows) at thr 0.5 / tol 0.5 s.

    Parameters
    ----------
    model : torch.nn.Module
        Model in evaluation.
    loader : torch.utils.data.DataLoader
        Validation loader (not shuffled).
    groups : list of str
        Dataset name of every window, in loader order.
    pos_weight : torch.Tensor
        Positive weights of the P and S channels, shape (1, 2, 1).
    fs : float
        Sampling rate, in Hz.
    dmin : float
        Minimum distance between peaks, in samples.

    Returns
    -------
    loss : float
        Mean P+S validation loss.
    names : list of str
        Group names ('all' first).
    tp : numpy.ndarray
        True positives, shape (G, 2, len(TOLS), len(THRS)).
    n_pred : numpy.ndarray
        Predicted picks, shape (G, 2, len(THRS)).
    n_true : numpy.ndarray
        True picks, shape (G, 2).
    res : list of numpy.ndarray
        Residuals in s of P and S.
    """
    names = ["all"] + sorted(set(groups), key=groups.index)
    gid = np.array([names.index(g) for g in groups])
    G = len(names)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    tols = [t * fs for t in TOLS]
    tp = np.zeros((G, 2, len(TOLS), len(THRS)), dtype=np.int64)
    n_pred = np.zeros((G, 2, len(THRS)), dtype=np.int64)
    n_true = np.zeros((G, 2), dtype=np.int64)
    res = [[], []]
    i_thr05, i_tol05 = int(np.argmin(np.abs(THRS - 0.5))), TOLS.index(0.5)
    total, n_batches, w = 0.0, 0, 0

    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            logit = model(x)[:, :2]
            total += loss_fn(logit, y[:, :2]).item()
            n_batches += 1
            prob = torch.sigmoid(logit).cpu().numpy()
            lab = y[:, :2].cpu().numpy()
            for b in range(prob.shape[0]):
                gs = (0, gid[w])
                w += 1
                for ph in range(2):
                    true, _ = find_peaks(lab[b, ph], height=0.5)
                    pk, props = find_peaks(prob[b, ph], height=THRS[0], distance=dmin)
                    h = props["peak_heights"]
                    for g in gs:
                        n_true[g, ph] += len(true)
                    for j, thr in enumerate(THRS):
                        # same as find_peaks(height=thr): a peak removed by `distance` is
                        # removed by a higher peak, which is also kept at any higher thr
                        pred = pk[h >= thr]
                        for g in gs:
                            n_pred[g, ph, j] += len(pred)
                        if len(pred) == 0 or len(true) == 0:
                            continue
                        for k, tol in enumerate(tols):
                            m, d = match(true, pred, tol)
                            for g in gs:
                                tp[g, ph, k, j] += m
                            if j == i_thr05 and k == i_tol05:
                                res[ph].append(d)
    if w != len(groups):
        raise RuntimeError(f"Loader gave {w} windows, expected {len(groups)}")
    res = [np.concatenate(r) / fs if r else np.empty(0) for r in res]
    loss = total / n_batches

    return loss, names, tp, n_pred, n_true, res


def prf(tp, n_pred, n_true):
    """
    Precision, recall and F1 from the counts (0 when a count is 0).

    Parameters
    ----------
    tp : int
        True positives.
    n_pred : int
        Predicted picks.
    n_true : int
        True picks.

    Returns
    -------
    p, r, f : float
        Precision, recall and F1.
    """
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0

    return p, r, f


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
    p.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="run names (default: every weights/model_PS_*-design_<seed>.pth)",
    )
    p.add_argument("--seed", type=int, default=42, help="seed in the weight file names")
    p.add_argument("--dmin", type=float, default=0.5, help="find_peaks distance, in s")
    p.add_argument("--max-windows", type=int, default=None, help="first N validation windows only")
    p.add_argument("--out", default=f"{common.LOGS}design_eval.csv")
    args = p.parse_args()

    return args


def print_summary(summary):
    """
    Prints the validation summary and the per-dataset F1 of every run.

    Parameters
    ----------
    summary : list of dict
        One entry per run (run, params, loss_PS, F1, thresholds, residuals, by_dataset).
    """
    print("\nValidation summary (F1 at tol 0.2 s; 'best' = best threshold of 0.1..0.9; residual = mean/std s "
          "at thr 0.5, tol 0.5 s)")
    print(f"{'run':32s} {'params':>8s} {'loss_PS':>9s} | {'F1 P@.5':>7s} {'P best':>6s} {'thr':>4s} | "
          f"{'F1 S@.5':>7s} {'S best':>6s} {'thr':>4s} | {'res P':>13s} {'res S':>13s}")
    for s in summary:
        print(f"{s['run']:32s} {s['params']:8,d} {s['loss_PS']:9.6f} | "
              f"{s['F1_P@0.5']:7.4f} {s['F1_Pbest']:6.4f} {s['thr_P']:4.1f} | "
              f"{s['F1_S@0.5']:7.4f} {s['F1_Sbest']:6.4f} {s['thr_S']:4.1f} | "
              f"{s['res_P'][0]:+.3f}/{s['res_P'][1]:.3f} {s['res_S'][0]:+.3f}/{s['res_S'][1]:.3f}")

    print("\nPer dataset: F1 P / S at tol 0.2 s, at the thresholds chosen on all windows "
          "(mean of P and S in brackets; true picks P/S in the header)")
    dsets = list(summary[0]["by_dataset"])
    bd = summary[0]["by_dataset"]
    print(f"{'run':32s}" + "".join(f" | {d:<19s}" for d in dsets))
    print(f"{'(true picks P/S)':32s}" + "".join(
        f" | {str(bd[d]['P'][1]) + '/' + str(bd[d]['S'][1]):<19s}" for d in dsets
    ))
    for s in summary:
        cells = ""
        for d in dsets:
            fp_, fs_ = s["by_dataset"][d]["P"][0], s["by_dataset"][d]["S"][0]
            cells += f" | {fp_:.3f}/{fs_:.3f} [{(fp_ + fs_) / 2:.3f}]"
        print(f"{s['run']:32s}{cells}")


def main():
    """
    Evaluates every design run on the validation split, writes the CSV and
    prints the summary.
    """
    args = parse_args()

    # Runs
    cfg = common.load_config()
    fs = cfg["data"]["fs"]
    if args.runs is None:
        files = sorted(glob.glob(f"{common.WEIGHTS}model_PS_*-design_{args.seed}.pth"))
        args.runs = [re.fullmatch(rf".*model_PS_(.+)_{args.seed}\.pth", f).group(1) for f in files]
    if not args.runs:
        sys.exit("No design runs found.")
    print(f"runs: {args.runs}", flush=True)

    pos_weight = torch.tensor(
        cfg["training"]["loss"]["pos_weight"][:2],
        device=DEVICE,
    ).view(1, -1, 1)
    ds_names = [d["name"] for d in cfg["data"]["datasets"]]
    loaders, win_groups = {}, {}
    rows, summary = [], []
    for name in args.runs:
        base_ch, abl, norm = parse_name(name)

        # Validation as in the run's training: shifted / cropped windows for -shift / -crop runs
        key = (norm, "-shift" in name, "-crop" in name)
        if key not in loaders:
            _, val = common.make_datasets(
                cfg,
                norm=norm,
                shift=key[1],
                crop=key[2],
            )
            if args.max_windows is not None:
                val = Subset(val, range(min(args.max_windows, len(val))))
            g = torch.Generator().manual_seed(args.seed)
            _, loaders[key] = common.make_loaders(
                cfg,
                val,
                val,
                cfg["training"]["batch_size"],
                g,
            )
            win_groups[key] = window_groups(val, ds_names)

        # Model
        state = torch.load(f"{common.WEIGHTS}model_PS_{name}_{args.seed}.pth", map_location=DEVICE)
        # The design runs were trained before model.use_aux_head (2026-11-11); the weights
        # say whether the run had the third output
        run_cfg = copy.deepcopy(cfg)
        run_cfg["model"]["use_aux_head"] = any(k.startswith("outN.") for k in state)
        model = uc.build_model(
            run_cfg,
            variant=variant_of(cfg, base_ch),
            ablation=abl,
        ).to(DEVICE)
        model.load_state_dict(state)
        n_par = sum(q.numel() for q in model.parameters() if q.requires_grad)
        print(f"\n{name}: {n_par:,} parameters, {model.n_outputs} outputs, norm {norm}", flush=True)

        # Counts
        loss, groups, tp, n_pred, n_true, res = evaluate(
            model,
            loaders[key],
            win_groups[key],
            pos_weight,
            fs,
            args.dmin * fs,
        )

        # Rows of the CSV: every group, phase, tolerance and threshold
        line = {"run": name, "params": n_par, "loss_PS": loss, "by_dataset": {}}
        k02 = TOLS.index(0.2)
        j05 = int(np.argmin(np.abs(THRS - 0.5)))
        for gi, grp in enumerate(groups):
            for ph, phase in enumerate(PHASES):
                for k, tol in enumerate(TOLS):
                    for j, thr in enumerate(THRS):
                        t = tp[gi, ph, k, j]
                        pr, rc, f1 = prf(t, n_pred[gi, ph, j], n_true[gi, ph])
                        rows.append(dict(
                            run=name,
                            dataset=grp,
                            params=n_par,
                            loss_PS=loss,
                            phase=phase,
                            tol=tol,
                            thr=thr,
                            tp=t,
                            fp=n_pred[gi, ph, j] - t,
                            fn=n_true[gi, ph] - t,
                            precision=pr,
                            recall=rc,
                            f1=f1,
                        ))

        # Summary line: F1 at thr 0.5 and at the best threshold, residuals, per dataset
        for ph, phase in enumerate(PHASES):
            fbest = [prf(tp[0, ph, k02, j], n_pred[0, ph, j], n_true[0, ph])[2] for j in range(len(THRS))]
            jb = int(np.argmax(fbest))
            line[f"F1_{phase}@0.5"] = prf(tp[0, ph, k02, j05], n_pred[0, ph, j05], n_true[0, ph])[2]
            line[f"F1_{phase}best"] = fbest[jb]
            line[f"thr_{phase}"] = THRS[jb]
            line[f"res_{phase}"] = (res[ph].mean(), res[ph].std()) if len(res[ph]) else (np.nan, np.nan)
            # Per dataset: F1 at the threshold chosen on all validation windows (no per-dataset tuning)
            for gi, grp in enumerate(groups[1:], start=1):
                line["by_dataset"].setdefault(grp, {})[phase] = (
                    prf(tp[gi, ph, k02, jb], n_pred[gi, ph, jb], n_true[gi, ph])[2],
                    n_true[gi, ph],
                )
        print(f"  loss_PS {loss:.6f}  (true picks P {n_true[0, 0]}, S {n_true[0, 1]})", flush=True)
        summary.append(line)

    # Outputs
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")
    print_summary(summary)


if __name__ == "__main__":
    main()
