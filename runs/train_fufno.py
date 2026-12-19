"""
Train one FUFNO run (training and validation only), as in the training notebook
of the first submission.

    python runs/train_fufno.py --variant 12 --ablation full --seed 42
    python runs/train_fufno.py --variant 12 --ablation modes_auto --seed 42 --tag design
    python runs/train_fufno.py --variant 12 --ablation full --seed 42 --smoke
    python runs/train_fufno.py --variant 12 --ablation full --seed 42 --tag design --norm peak
    python runs/train_fufno.py --variant 12 --ablation aux_head --seed 42 --min-delta 0   # rerun of 2026-11-17
    python runs/train_fufno.py --variant 12 --ablation full --seed 42 --shift --crop     # retrain of 2026-11-21

Files (same names as the notebook; <name> = <base_ch>_<ablation>, plus -<tag> if given):
    logs/train_loss_<name>_<seed>.txt, logs/test_loss_<name>_<seed>.txt   (test = validation)
    logs/best_model_<name>_<seed>.pt                                       (best validation weights)
    weights/model_PS_<name>_<seed>.pth                                     (final = best weights)
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common         # noqa: E402  (sets the working directory and sys.path)

import training.train_test as tt    # noqa: E402
import utils.seeding as us          # noqa: E402
import utils.config as uc           # noqa: E402
import utils.timing as tm           # noqa: E402
import torch.nn as nn               # noqa: E402
import torch                        # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# ARGUMENTS
# =============================================================================
def parse_args():
    """
    Command-line arguments (see the module docstring).

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--variant", type=int, default=None, help="key of `variants` (default: model.variant)")
    p.add_argument("--ablation", default=None, help="key of `ablations` (default: model.ablation)")
    p.add_argument("--seed", type=int, default=None, help="default: first of training.seeds")
    p.add_argument("--tag", default="", help="appended to the file names, e.g. 'design'")
    p.add_argument(
        "--norm",
        choices=["zscore", "peak"],
        default="zscore",
        help="input normalization; 'peak' adds 'peak' to the file names",
    )
    p.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    p.add_argument("--max-samples", type=int, default=None, help="override data.max_samples")
    p.add_argument(
        "--min-delta",
        type=float,
        default=None,
        help="override training.early_stopping.min_delta (used for the 12_aux_head_42 rerun, 2026-11-17)",
    )
    p.add_argument(
        "--shift",
        action="store_true",
        help="random-shift augmentation (data.shift); adds 'shift' to the file names",
    )
    p.add_argument(
        "--crop",
        action="store_true",
        help="random crop of the data.crop datasets (2026-11-21); adds 'crop' to the file names",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="2 epochs on 256 windows, no workers, files tagged 'smoke'; checks that the run works",
    )
    args = p.parse_args()

    return args


# =============================================================================
# TRAINING RUN
# =============================================================================
def main():
    """
    Trains one FUFNO run and saves its best weights to
    weights/model_PS_<name>_<seed>.pth.
    """
    args = parse_args()

    # Run settings
    cfg = common.load_config()
    tr = cfg["training"]
    variant = cfg["model"]["variant"] if args.variant is None else args.variant
    abl = cfg["model"]["ablation"] if args.ablation is None else args.ablation
    seed = tr["seeds"][0] if args.seed is None else args.seed
    epochs = tr["epochs"] if args.epochs is None else args.epochs
    max_samples = args.max_samples
    workers = None
    tag = "-".join(
        t for t in (
            "peak" if args.norm == "peak" else "",
            "shift" if args.shift else "",
            "crop" if args.crop else "",
            args.tag,
        ) if t
    )
    f_eval = tr["f_eval"]
    es = tr["early_stopping"]
    min_delta = es["min_delta"] if args.min_delta is None else args.min_delta
    if args.smoke:
        epochs, max_samples, workers, f_eval = 2, 256, 0, 1
        tag = "-".join(t for t in (tag, "smoke") if t)

    v = cfg["variants"][variant]
    name = f'{v["base_ch"]}_{abl}' + (f"-{tag}" if tag else "")
    print(f"FUFNO run {name}, seed {seed}, {epochs} epochs, min_delta {min_delta:g}, device {DEVICE}", flush=True)

    us.seed_everything(seed)
    g = torch.Generator().manual_seed(seed)

    # Model, loss, optimizer and scheduler
    model = uc.build_model(cfg, variant=variant, ablation=abl).to(DEVICE)
    print(f"parameters: {sum(q.numel() for q in model.parameters()):,}", flush=True)

    pos_weight = torch.tensor(tr["loss"]["pos_weight"][:model.n_outputs], device=DEVICE).view(1, -1, 1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tr["optimizer"]["lr"],
        weight_decay=tr["optimizer"]["weight_decay"],
    )
    sc = tr["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=sc["mode"],
        factor=sc["factor"],
        patience=sc["patience"],
        min_lr=sc["min_lr"],
    )

    timer = tm.TimeRecorder()
    timer.global_start()

    # Data
    train_ds, val_ds = common.make_datasets(
        cfg,
        max_samples,
        norm=args.norm,
        shift=args.shift,
        crop=args.crop,
    )
    train_loader, val_loader = common.make_loaders(
        cfg,
        train_ds,
        val_ds,
        tr["batch_size"],
        g,
        num_workers=workers,
    )

    # Training
    timer.start_training()
    tt.train_model(
        model=model,
        train_loader=train_loader,
        test_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=epochs,
        f_eval=f_eval,
        patience=es["patience"],
        min_delta=min_delta,
        file_n=seed,
        size=name,
        logs=common.LOGS,
    )

    out = f"{common.WEIGHTS}model_PS_{name}_{seed}.pth"
    torch.save(model.state_dict(), out)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    timer.end_training()
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
