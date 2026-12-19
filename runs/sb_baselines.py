"""
Baselines retrained on the FUFNO data: SeisBench PhaseNet, EQTransformer, GPD, and
the PyTorch ports of ARRU and EPick (models/arru.py, models/epick.py; added 2026-12-01).

Each wrapper takes the windows of a SeismoDataset (6000 samples, already
augmented and scaled, labels P, S, max(P, S)) and turns them into the input
length and the labels of one model. The input is normalized later, on the
GPU, by the model's own `annotate_batch_pre`, which is what `annotate` does
at inference.

Pick positions are not returned by SeismoDataset, so they are read back from
the Gaussian labels: each run of samples above 0.5 is one arrival, at its
maximum. Arrivals of the same phase are at least `min_shift` (200) samples
apart, so their runs never merge.
"""
from torch.utils.data import Dataset
import torch.nn.functional as F
import seisbench.models as sbm
import numpy as np
import torch

SB_NAMES = ("phasenet", "eqtransformer", "gpd")     # SeisBench models (check-annotate compares with annotate())
PORTED = ("arru", "epick")                          # PyTorch ports in models/ (2026-12-01), not in SeisBench
NAMES = SB_NAMES + PORTED


# =============================================================================
# PICKS FROM LABELS
# =============================================================================
def picks_from_label(label, level=0.5):
    """
    Sample index of each arrival in a Gaussian label: the maximum of each run
    of samples above `level`.

    Parameters
    ----------
    label : numpy.ndarray
        1-D Gaussian label.
    level : float, optional
        Threshold of a run. Default is 0.5.

    Returns
    -------
    list of int
        Sample index of each arrival.
    """
    above = np.flatnonzero(label > level)
    if above.size == 0:
        return []

    runs = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)

    return [int(r[np.argmax(label[r])]) for r in runs]


def detection_label(p_picks, s_picks, n, coda_ratio):
    """
    EQTransformer detection label: 1 from each P to its S plus coda_ratio * (S - P).

    Each P is paired with the first S after it. A P with no S after it (P-only
    copy, or S outside the window) is marked to the end of the window, as the
    original code does when the coda passes the end. An S with no P before it
    (P before the window) is marked from the window start to S plus
    coda_ratio * S. Both cases are assumptions; the original data always have
    both picks.

    Parameters
    ----------
    p_picks : list of int
        P arrivals, in samples.
    s_picks : list of int
        S arrivals, in samples.
    n : int
        Window length.
    coda_ratio : float
        Coda length as a fraction of S - P.

    Returns
    -------
    numpy.ndarray
        Detection label of length n, float32.
    """
    det = np.zeros(n, dtype=np.float32)
    s_sorted = sorted(s_picks)
    used = set()
    for p in sorted(p_picks):
        later = [s for s in s_sorted if s > p]
        if later:
            s = later[0]
            used.add(s)
            det[p:min(n, int(s + coda_ratio * (s - p)))] = 1
        else:
            det[p:] = 1

    first_p = min(p_picks) if p_picks else n
    for s in s_sorted:
        if s not in used and s < first_p:
            det[:min(n, int(s + coda_ratio * s))] = 1

    return det


# =============================================================================
# DATASET WRAPPERS
# =============================================================================
# Wrapper
class _Wrapper(Dataset):
    """
    Holds the SeismoDataset as `.dataset`, so utils.seeding sets its aug_rng.

    Parameters
    ----------
    dataset : data.loader.SeismoDataset
        Wrapped dataset.
    salt : int
        Third seed of the fixed validation RNG, one per wrapper.
    """
    def __init__(self, dataset, salt):
        self.dataset = dataset
        self.salt = salt

    def __len__(self):
        return len(self.dataset)

    def _rng(self, idx):
        """
        Training: the worker's augmentation RNG. Validation: fixed per sample.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        numpy.random.Generator
            RNG of the sample.
        """
        if self.dataset.aug_rng is not None:
            return self.dataset.aug_rng

        return np.random.default_rng([self.dataset.seed, idx, self.salt])


# PhaseNet Windows
class PhaseNetWindows(_Wrapper):
    """
    3001-sample crop; target (P, S, noise) per sample, noise = 1 - P - S.

    Parameters
    ----------
    dataset : data.loader.SeismoDataset
        Wrapped dataset.
    window : int, optional
        Crop length. Default is 3001.
    """
    def __init__(self, dataset, window=3001):
        super().__init__(dataset, salt=1)
        self.window = window

    def __getitem__(self, idx):
        """
        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple of torch.Tensor or None
            (x, target), shapes (3, window) and (3, window); None if the
            SeismoDataset skipped the sample.
        """
        item = self.dataset[idx]
        if item is None:
            return None

        x, y = item
        n, w = x.shape[-1], self.window
        rng = self._rng(idx)
        picks = picks_from_label(y[0].numpy()) + picks_from_label(y[1].numpy())
        if picks:
            # Window around a random arrival, at a random position in the window
            c = picks[rng.integers(len(picks))]
            start = int(rng.integers(max(0, c - w + 1), min(c, n - w) + 1))
        else:
            start = int(rng.integers(0, n - w + 1))
        x = x[:, start:start + w]
        p, s = y[0, start:start + w], y[1, start:start + w]
        noise = torch.clamp(1 - p - s, min=0)
        target = torch.stack([p, s, noise])
        target = target / target.sum(0, keepdim=True)      # P and S may overlap

        return x, target


# EQTransformer Windows
class EQTWindows(_Wrapper):
    """
    Full 6000-sample window; targets (detection, P, S).

    Parameters
    ----------
    dataset : data.loader.SeismoDataset
        Wrapped dataset.
    coda_ratio : float, optional
        Coda length of the detection label, as a fraction of S - P. Default is 0.4.
    """
    def __init__(self, dataset, coda_ratio=0.4):
        super().__init__(dataset, salt=2)
        self.coda_ratio = coda_ratio

    def __getitem__(self, idx):
        """
        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple of torch.Tensor or None
            (x, target), target of shape (3, 6000); None if the SeismoDataset
            skipped the sample.
        """
        item = self.dataset[idx]
        if item is None:
            return None

        x, y = item
        p, s = y[0].numpy(), y[1].numpy()
        det = detection_label(picks_from_label(p), picks_from_label(s), x.shape[-1], self.coda_ratio)

        return x, torch.stack([torch.from_numpy(det), y[0], y[1]])


# EPick Windows
class EPickWindows(_Wrapper):
    """
    Full 6000-sample window; target (noise, P, S) per sample, noise = 1 - P - S
    (EPick class order).

    Parameters
    ----------
    dataset : data.loader.SeismoDataset
        Wrapped dataset.
    """
    def __init__(self, dataset):
        super().__init__(dataset, salt=4)

    def __getitem__(self, idx):
        """
        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple of torch.Tensor or None
            (x, target), target of shape (3, 6000); None if the SeismoDataset
            skipped the sample.
        """
        item = self.dataset[idx]
        if item is None:
            return None

        x, y = item
        p, s = y[0], y[1]
        noise = torch.clamp(1 - p - s, min=0)
        target = torch.stack([noise, p, s])
        target = target / target.sum(0, keepdim=True)      # P and S may overlap

        return x, target


# GPD Windows
class GPDWindows(_Wrapper):
    """
    400-sample window and a class (0 = P, 1 = S, 2 = noise). The class is drawn
    with equal probability among those the trace has: a P or S window is
    centred on a random arrival of that phase, a noise window on a random
    sample whose whole window has P and S labels below `noise_margin`.

    Parameters
    ----------
    dataset : data.loader.SeismoDataset
        Wrapped dataset.
    window : int, optional
        Window length. Default is 400.
    noise_margin : float, optional
        Largest P and S label in a noise window. Default is 0.01.
    """
    def __init__(self, dataset, window=400, noise_margin=0.01):
        super().__init__(dataset, salt=3)
        self.window = window
        self.noise_margin = noise_margin

    def __getitem__(self, idx):
        """
        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple of torch.Tensor or None
            (x, class), x of shape (3, window); None if the SeismoDataset
            skipped the sample or no class fits.
        """
        item = self.dataset[idx]
        if item is None:
            return None

        x, y = item
        n, half = x.shape[-1], self.window // 2
        rng = self._rng(idx)
        options = {}
        for cls in (0, 1):
            centres = [c for c in picks_from_label(y[cls].numpy()) if half <= c <= n - half]
            if centres:
                options[cls] = centres

        # Noise: centres c with labels < margin over [c - half, c + half)
        busy = (torch.maximum(y[0], y[1]) >= self.noise_margin).numpy().astype(np.int64)
        csum = np.concatenate([[0], np.cumsum(busy)])
        c = np.arange(half, n - half + 1)
        quiet = c[(csum[c + half] - csum[c - half]) == 0]
        if quiet.size:
            options[2] = quiet
        if not options:
            return None

        cls = list(options)[rng.integers(len(options))]
        centre = int(options[cls][rng.integers(len(options[cls]))])

        return x[:, centre - half:centre + half], torch.tensor(cls, dtype=torch.long)


# =============================================================================
# MODELS AND LOSSES
# =============================================================================
def build_model(name, bcfg):
    """
    Untrained baseline with the arguments of runs/baselines.yaml.

    Parameters
    ----------
    name : str
        One of NAMES.
    bcfg : dict
        Contents of runs/baselines.yaml.

    Returns
    -------
    torch.nn.Module
        The model, on the CPU.
    """
    args = dict(bcfg[name]["model"])
    if name == "phasenet":
        return sbm.PhaseNet(**args)
    if name == "eqtransformer":
        return sbm.EQTransformer(**args)
    if name == "gpd":
        return sbm.GPD(**args)
    if name == "arru":
        from models.arru import ARRU
        return ARRU(**args)
    if name == "epick":
        from models.epick import EPick
        return EPick(**args)

    raise ValueError(f"unknown baseline {name}")


def wrap(name, dataset, bcfg):
    """
    Wraps a SeismoDataset for one baseline.

    Parameters
    ----------
    name : str
        One of NAMES.
    dataset : data.loader.SeismoDataset
        Dataset to wrap.
    bcfg : dict
        Contents of runs/baselines.yaml.

    Returns
    -------
    torch.utils.data.Dataset
        The wrapper of the model (ARRU uses PhaseNetWindows).
    """
    c = bcfg[name]
    if name in ("phasenet", "arru"):        # ARRU: 2001-sample crop, targets (P, S, noise)
        return PhaseNetWindows(dataset, window=c["window"])
    if name == "epick":
        return EPickWindows(dataset)
    if name == "eqtransformer":
        return EQTWindows(dataset, coda_ratio=c["coda_ratio"])
    if name == "gpd":
        return GPDWindows(dataset, window=c["window"], noise_margin=c["noise_margin"])

    raise ValueError(f"unknown baseline {name}")


def make_loss(name, bcfg):
    """
    Training loss of one baseline.

    Parameters
    ----------
    name : str
        One of NAMES.
    bcfg : dict
        Contents of runs/baselines.yaml.

    Returns
    -------
    callable
        loss(model, x, target) on a normalized batch.
    """
    if name == "phasenet":
        def loss(model, x, target):
            # Cross entropy per sample with probability targets, averaged
            return F.cross_entropy(model(x, logits=True), target)

    elif name == "eqtransformer":
        w = bcfg[name]["loss_weights"]

        def loss(model, x, target):
            outs = model(x, logits=True)        # detection, P, S
            return sum(
                wi * F.binary_cross_entropy_with_logits(o, target[:, i])
                for i, (wi, o) in enumerate(zip(w, outs))
            )

    elif name == "gpd":
        def loss(model, x, target):
            return F.cross_entropy(model(x, logits=True), target)

    elif name == "arru":
        def loss(model, x, target):
            # CategoricalCrossentropy(reduction=NONE) per sample, summed over batch and
            # time, divided by the batch size (opt_model_gpus.py)
            ce = F.cross_entropy(model(x, logits=True), target, reduction="none")      # (B, L)
            return ce.sum() / x.shape[0]

    elif name == "epick":
        wd = bcfg[name]["weight_decay"]

        def loss(model, x, target):
            # Sparse softmax CE mean over batch x samples (here with probability targets),
            # plus weight_decay * sum(w^2) / 2 over the conv kernels (tf.nn.l2_loss)
            ce = F.cross_entropy(model(x, logits=True), target)
            l2 = sum((w ** 2).sum() for w in model.l2_parameters()) / 2
            return ce + wd * l2

    else:
        raise ValueError(f"unknown baseline {name}")

    return loss


# =============================================================================
# OPTIMIZERS AND SCHEDULERS
# =============================================================================
def make_optimizer(name, bcfg, params):
    """
    Adam for every model except ARRU (RAdam). eps from baselines.yaml when
    given (torch default 1e-8).

    Parameters
    ----------
    name : str
        One of NAMES.
    bcfg : dict
        Contents of runs/baselines.yaml.
    params : iterable
        Model parameters.

    Returns
    -------
    torch.optim.Optimizer
        The optimizer.
    """
    o = bcfg[name]["optimizer"]
    kw = {"lr": o["lr"]}
    if "eps" in o:
        kw["eps"] = o["eps"]
    if o["name"] == "RAdam":
        # torch RAdam rectifies when rho_t > 5; tfa when rho_t >= 5 (differs only at the boundary step)
        return torch.optim.RAdam(params, **kw)

    return torch.optim.Adam(params, **kw)


def make_scheduler(name, bcfg, optimizer):
    """
    Per-epoch learning-rate schedule (call .step() after each epoch).

    Parameters
    ----------
    name : str
        One of NAMES.
    bcfg : dict
        Contents of runs/baselines.yaml.
    optimizer : torch.optim.Optimizer
        Optimizer of the model.

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler or None
        ExponentialLR (PhaseNet), step LambdaLR (EQTransformer), or None.
    """
    c = bcfg[name]
    if name == "phasenet":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=c["lr_decay_per_epoch"])

    if name == "eqtransformer":
        steps = c["lr_steps"]

        def factor(epoch):      # epoch counted from 0, as in Keras
            f = 1.0
            for after, value in steps:
                if epoch > after:
                    f = value
            return f

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    return None


def make_step_scheduler(
        name,
        bcfg,
        optimizer,
        steps_per_epoch,
        epochs,
    ):
    """
    Per-batch learning-rate schedule (call .step() after each optimizer step).

    ARRU: tfa RectifiedAdam(total_steps, warmup_proportion, min_lr): linear warm-up from 0 to lr
    over warmup_proportion * total_steps, then linear decay to min_lr at total_steps
    (total_steps = steps of `epochs`, as train_steps in the code). EPick: lr * rate^floor(step / every).
    The factor of update k (k = 1, 2, ...) is used for that update, as tfa's local_step = iterations + 1.

    Parameters
    ----------
    name : str
        One of NAMES.
    bcfg : dict
        Contents of runs/baselines.yaml.
    optimizer : torch.optim.Optimizer
        Optimizer of the model.
    steps_per_epoch : int
        Training batches per epoch.
    epochs : int
        Number of epochs of the run.

    Returns
    -------
    torch.optim.lr_scheduler.LambdaLR or None
        Schedule of ARRU or EPick; None for the other models.
    """
    c = bcfg[name]
    if name == "arru":
        lr, total = c["optimizer"]["lr"], steps_per_epoch * epochs
        warm = total * c["warmup_proportion"]
        decay = max(total - warm, 1)

        def factor(i):
            k = i + 1
            if k <= warm:
                return k / warm
            return 1.0 + (c["min_lr"] / lr - 1.0) * min(k - warm, decay) / decay

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    if name == "epick":
        every, rate = c["lr_decay"]["every_steps"], c["lr_decay"]["rate"]
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: rate ** (i // every))

    return None
