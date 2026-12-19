"""
Retrain one baseline from scratch on the FUFNO data (training and validation only):
SeisBench PhaseNet / EQTransformer / GPD, or the ports of ARRU / EPick (models/, 2026-12-01).

    python runs/train_baseline.py --model phasenet --seed 42
    python runs/train_baseline.py --model eqtransformer --seed 43
    python runs/train_baseline.py --model gpd --seed 44 --smoke
    python runs/train_baseline.py --model phasenet --seed 42 --shift --crop   # retrain of 2026-11-21
    python runs/train_baseline.py --model arru --seed 42 --shift --crop       # added 2026-12-01

Settings: runs/baselines.yaml. Data, split, augmentation, seeds: configs/fufno.yaml.
Validation every epoch; the weights with the lowest validation loss are kept.

Files (same format as FUFNO):
    logs/train_loss_<model>_<seed>.txt, logs/test_loss_<model>_<seed>.txt   (test = validation)
    logs/best_model_<model>_<seed>.pt                                       (best validation weights)
    weights/model_PS_<model>_<seed>.pth                                     (final = best weights)

To use the weights later: m = sb_baselines.build_model(name, bcfg) (runs/sb_baselines.py); m.load_state_dict(torch.load(path)).
Inputs at inference must be scaled as in training (StandardScaler per channel, as SeismoDataset does)
before `annotate`, because EQTransformer and GPD normalize over the three channels together.
"""
from pathlib import Path
import argparse
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common         # noqa: E402  (sets the working directory and sys.path)

import utils.seeding as us          # noqa: E402
import sb_baselines as bl           # noqa: E402
import data.loader as dl            # noqa: E402
import torch                        # noqa: E402
import yaml                         # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASELINES_CFG = Path(__file__).resolve().parent / "baselines.yaml"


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
    p.add_argument("--model", required=True, choices=bl.NAMES)
    p.add_argument("--seed", type=int, default=None, help="default: first of training.seeds")
    p.add_argument("--tag", default="", help="appended to the file names")
    p.add_argument("--epochs", type=int, default=None, help="override the paper's epochs")
    p.add_argument("--max-samples", type=int, default=None, help="override data.max_samples")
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
# EPOCH
# =============================================================================
def run_epoch(
        model,
        loader,
        loss,
        optimizer=None,
        step_scheduler=None,
    ):
    """
    One pass over the loader; trains if an optimizer is given.

    Parameters
    ----------
    model : torch.nn.Module
        Baseline model, already on DEVICE, with `annotate_batch_pre`.
    loader : torch.utils.data.DataLoader
        Batches (x, target); a None batch (every item skipped) is ignored.
    loss : callable
        Loss (model, x, target) from sb_baselines.make_loss.
    optimizer : torch.optim.Optimizer or None, optional
        If given, the model is trained. Default is None.
    step_scheduler : torch.optim.lr_scheduler.LRScheduler or None, optional
        Stepped after each update (ARRU, EPick). Default is None.

    Returns
    -------
    float
        Mean batch loss.
    """
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0

    with torch.set_grad_enabled(train):
        for batch in loader:
            if batch is None:      # every item of the batch was skipped
                continue
            x, target = batch
            x = x.to(DEVICE, non_blocking=True)
            target = target.to(DEVICE, non_blocking=True)
            x = model.annotate_batch_pre(x, {})        # normalization of `annotate`
            value = loss(model, x, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                optimizer.step()
                if step_scheduler is not None:
                    step_scheduler.step()
            total += value.item()
            n += 1

    if n == 0:
        raise RuntimeError("no batches: every window was skipped")

    return total / n


# =============================================================================
# TRAINING RUN
# =============================================================================
def main():
    """
    Trains one baseline run and saves its best weights to
    weights/model_PS_<name>_<seed>.pth.
    """
    args = parse_args()

    # Run settings
    cfg = common.load_config()
    bcfg = yaml.safe_load(BASELINES_CFG.read_text())
    c = bcfg[args.model]
    seed = cfg["training"]["seeds"][0] if args.seed is None else args.seed
    epochs = c["epochs"] if args.epochs is None else args.epochs
    max_samples, workers = args.max_samples, None
    tag = "-".join(
        t for t in (
            "shift" if args.shift else "",
            "crop" if args.crop else "",
            args.tag,
        ) if t
    )
    if args.smoke:
        epochs, max_samples, workers = 2, 256, 0
        tag = "-".join(t for t in (tag, "smoke") if t)

    name = args.model + (f"-{tag}" if tag else "")
    print(f"baseline run {name}, seed {seed}, up to {epochs} epochs, device {DEVICE}", flush=True)

    us.seed_everything(seed)
    g = torch.Generator().manual_seed(seed)

    # Model, loss, optimizer and schedulers
    model = bl.build_model(args.model, bcfg).to(DEVICE)
    print(f"parameters: {sum(q.numel() for q in model.parameters()):,}", flush=True)
    loss = bl.make_loss(args.model, bcfg)
    optimizer = bl.make_optimizer(args.model, bcfg, model.parameters())
    scheduler = bl.make_scheduler(args.model, bcfg, optimizer)      # per epoch (PhaseNet, EQTransformer)
    patience = (c.get("early_stopping") or {}).get("patience")

    # Data
    train_ds, val_ds = common.make_datasets(
        cfg,
        max_samples,
        shift=args.shift,
        crop=args.crop,
    )
    train_ds, val_ds = bl.wrap(args.model, train_ds, bcfg), bl.wrap(args.model, val_ds, bcfg)
    batch_size = min(c["batch_size"], len(train_ds)) if args.smoke else c["batch_size"]
    # drop_last: GPD's BatchNorm needs batches > 1
    train_loader, val_loader = common.make_loaders(
        cfg,
        train_ds,
        val_ds,
        batch_size,
        g,
        collate_fn=dl.collate_fn,
        drop_last=True,
        num_workers=workers,
    )
    # Per batch (ARRU, EPick; 2026-12-01). ARRU's total steps = steps of the full `epochs`, as in its code
    step_scheduler = bl.make_step_scheduler(args.model, bcfg, optimizer, len(train_loader), epochs)

    # Loss files: start each run with empty ones
    train_file, val_file = common.loss_files(name, seed)
    best_file = f"{common.LOGS}best_model_{name}_{seed}.pt"
    for f in (train_file, val_file):
        open(f, "w").close()

    # Training, keeping the weights with the lowest validation loss
    best, since_best, t0 = float("inf"), 0, time.time()
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, loss, optimizer, step_scheduler)
        val_loss = run_epoch(model, val_loader, loss)
        with open(train_file, "a") as f:
            f.write(f"{epoch} \t {train_loss:.6f}\n")
        with open(val_file, "a") as f:
            f.write(f"{epoch} \t {val_loss:.6f}\n")

        if scheduler is not None:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"   Epoch {epoch:>3}: Train Loss = {train_loss:.6f}  |  Val Loss = {val_loss:.6f}  "
            f"|  lr {lr:.2e}  |  {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )

        if val_loss < best:
            best, since_best = val_loss, 0
            torch.save(model.state_dict(), best_file)
        else:
            since_best += 1
            if patience is not None and since_best >= patience:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break

    model.load_state_dict(torch.load(best_file, map_location="cpu"))
    print(f"Restored best weights: validation loss {best:.6f}", flush=True)
    out = f"{common.WEIGHTS}model_PS_{name}_{seed}.pth"
    torch.save(model.state_dict(), out)
    print(f"saved {out}; {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
