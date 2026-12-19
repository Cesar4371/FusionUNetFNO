"""
Shared pieces of the training scripts in runs/: project paths, the train and
validation datasets, the data loaders and the loss-file format.

The datasets are built exactly as in the training notebook of the first
submission, so FUFNO and the baselines see the same events, split and augmentation.
"""
from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)                       # logs/, weights/, splits/ and configs/ are relative paths
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# glibc malloc: keep freed blocks up to 32 MB in the heap and don't return free
# memory below 1 GB to the system. Without this, the many large numpy arrays made
# per window are mmap'ed and unmapped each time, and the DataLoader workers spent
# about 2/3 of their CPU time in page faults (2026-11-08 check: 5.6 M faults/s,
# 11 min/epoch). Only memory allocation changes, not the data or the results.
# glibc reads these at process start, so they act on the DataLoader workers
# (new processes) and, through run_queue.py, on the training process itself.
MALLOC_ENV = {"MALLOC_MMAP_THRESHOLD_": "33554432", "MALLOC_TRIM_THRESHOLD_": "1073741824"}
for _k, _v in MALLOC_ENV.items():
    os.environ.setdefault(_k, _v)

from sklearn.preprocessing import StandardScaler    # noqa: E402
from torch.utils.data import DataLoader             # noqa: E402
import utils.seeding as us                          # noqa: E402
import utils.config as uc                           # noqa: E402
import data.loader as dl                            # noqa: E402

CONFIG = ROOT / "configs" / "fufno.yaml"
LOGS = "./logs/"
WEIGHTS = "./weights/"


# =============================================================================
# CONFIGURATION
# =============================================================================
def load_config(path=CONFIG):
    """
    Reads the project configuration.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Path to the YAML file. Default is configs/fufno.yaml.

    Returns
    -------
    dict
        Configuration dictionary.
    """
    cfg = uc.load_config(str(path))

    return cfg


def cache_prefix(cfg, split):
    """
    Prefix of the window cache files written by runs/cache_windows.py.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    split : str
        "train" or "val".

    Returns
    -------
    str
        <data.cache_dir>/windows_<split>.
    """
    prefix = str(Path(cfg["data"]["cache_dir"]) / f"windows_{split}")

    return prefix


def dataset_ids(cfg, names):
    """
    Indices in data.datasets of the given dataset names.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    names : list of str
        Dataset names; an unknown name raises an error.

    Returns
    -------
    list of int
        Index of each name.
    """
    order = [d["name"] for d in cfg["data"]["datasets"]]
    missing = [n for n in names if n not in order]
    if missing:
        raise ValueError(f"Not in data.datasets: {missing}")

    return [order.index(n) for n in names]


# =============================================================================
# DATASETS
# =============================================================================
def make_datasets(
        cfg,
        max_samples=None,
        use_cache=True,
        norm="zscore",
        shift=False,
        crop=False,
    ):
    """
    Train and validation SeismoDataset, as in the first submission's training notebook.

    Parameters
    ----------
    cfg : dict
        configs/fufno.yaml.
    max_samples : int or None, optional
        Total number of windows (train + validation). None uses
        data.max_samples; train gets training.split.train_frac of it.
        Default is None.
    use_cache : bool, optional
        Read the raw windows from data.cache_dir (runs/cache_windows.py)
        instead of the HDF5 files. Only with max_samples=None, because the
        cache holds the data.max_samples windows; smoke runs read the HDF5
        files. Default is True.
    norm : str, optional
        "zscore" or "peak" (see `dataset_kwargs`). Default is "zscore".
    shift : bool, optional
        Random-shift augmentation (data.shift) on train and validation; the
        test datasets of eval_test.py never get it. Default is False.
    crop : bool, optional
        Random crop (data.crop, 2026-11-21) of the windows of data.crop.datasets,
        on train and validation (validation: fixed per window). Never on test
        sets. Default is False.

    Returns
    -------
    train, val : data.loader.SeismoDataset
        Training and validation datasets.
    """
    dt, tr = cfg["data"], cfg["training"]
    cached = use_cache and max_samples is None and dt.get("cache_dir") is not None
    total = dt["max_samples"] if max_samples is None else max_samples

    common = dataset_kwargs(cfg, norm)
    if shift:
        sh = dt["shift"]
        common.update(
            shift_prob=sh["prob"],
            shift_max=sh["max"],
            shift_min_after=sh["min_after"],
        )
    if crop:
        cr = dt["crop"]
        common.update(
            crop_jitter=cr["jitter"],
            crop_ids=dataset_ids(cfg, cr["datasets"]),
        )

    n_train = int(tr["split"]["train_frac"] * total)
    train = dl.SeismoDataset(
        **common,
        split="train",
        max_samples=n_train,
        cache_prefix=cache_prefix(cfg, "train") if cached else None,
    )
    val = dl.SeismoDataset(
        **common,
        split="val",
        max_samples=total - n_train,
        cache_prefix=cache_prefix(cfg, "val") if cached else None,
    )

    return train, val


def dataset_kwargs(
        cfg,
        norm="zscore",
        datasets=None,
        excluded_events=None,
        balance=None,
    ):
    """
    SeismoDataset arguments shared by training, validation and test
    (runs/eval_test.py).

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    norm : str, optional
        "zscore" (StandardScaler per window) or "peak" (peak normalization).
        Default is "zscore".
    datasets : list of dict or None, optional
        `datasets` argument of SeismoDataset. If None, the data.datasets
        entries, with their excluded events and data.tile_offset. Default is None.
    excluded_events : list of set or None, optional
        Event IDs to skip, one set per dataset. Replaced when `datasets` is
        None. Default is None.
    balance : optional
        If None, uses data.balance. Default is None.

    Returns
    -------
    dict
        Keyword arguments of SeismoDataset.
    """
    if norm not in ("zscore", "peak"):
        raise ValueError(f"Unknown norm: {norm}")

    dt = cfg["data"]
    extra = {}
    if datasets is None:
        datasets = uc.build_datasets(cfg)
        excluded_events = uc.load_excluded([d["name"] for d in dt["datasets"]])
        # data.tile_offset (2026-11-21): ETHZ train/validation windows start at a
        # per-trace offset, so P (60.0 s after every trace start) is inside a window
        offsets = dt.get("tile_offset") or {}
        if offsets:
            ids = dataset_ids(cfg, list(offsets))
            extra["tile_offset"] = {i: tuple(int(v) for v in offsets[n]) for i, n in zip(ids, offsets)}

    kwargs = dict(
        **extra,
        datasets=datasets,
        length=dt["length"],
        fs=dt["fs"],
        sigma=dt["sigma"],
        poison_prob=dt["poison_prob"],
        multiple_prob=dt["multiple_prob"],
        p_only_prob=dt["p_only_prob"],
        noise_prob=dt["noise_prob"],
        max_multiples=dt["max_multiples"],
        min_shift=dt["min_shift"],
        p_only_len=dt["p_only_len"],
        balance=dt["balance"] if balance is None else balance,
        seed=cfg["seed"],
        scaler=StandardScaler() if norm == "zscore" else None,
        peak_norm=norm == "peak",
        excluded_events=excluded_events,
        pick_merge=dt["pick_merge"],
    )

    return kwargs


# =============================================================================
# LOADERS
# =============================================================================
def make_loaders(
        cfg,
        train,
        val,
        batch_size,
        generator,
        collate_fn=None,
        drop_last=False,
        num_workers=None,
    ):
    """
    Train and validation DataLoaders with the loader settings of the config.
    Training workers get their own augmentation RNG; validation keeps the
    augmentation fixed per sample (utils.seeding).

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    train, val : torch.utils.data.Dataset
        Training and validation datasets.
    batch_size : int
        Batch size of both loaders.
    generator : torch.Generator
        Generator of the training shuffle.
    collate_fn : callable or None, optional
        Collate function of both loaders. Default is None.
    drop_last : bool, optional
        Drop the last incomplete training batch. Default is False.
    num_workers : int or None, optional
        Workers per loader. If None, uses loader.num_workers. Default is None.

    Returns
    -------
    train_loader, val_loader : torch.utils.data.DataLoader
        Training (shuffled) and validation loaders.
    """
    ld = cfg["loader"]
    workers = ld["num_workers"] if num_workers is None else num_workers
    extra = {}
    if workers > 0:
        extra = dict(persistent_workers=ld["persistent_workers"])

    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=ld["pin_memory"],
        prefetch_factor=ld["prefetch_factor_train"] if workers > 0 else None,
        shuffle=True,
        generator=generator,
        worker_init_fn=us.train_worker_init,
        collate_fn=collate_fn,
        drop_last=drop_last,
        **extra,
    )
    val_loader = DataLoader(
        val,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=ld["pin_memory"],
        prefetch_factor=ld["prefetch_factor_test"] if workers > 0 else None,
        shuffle=False,
        worker_init_fn=us.eval_worker_init,
        collate_fn=collate_fn,
        **extra,
    )

    return train_loader, val_loader


# =============================================================================
# LOSS FILES
# =============================================================================
def loss_files(size, file_n, logs=LOGS):
    """
    Loss files of a run, with the same names as
    training.train_test.train_model.

    Parameters
    ----------
    size : int or str
        Run name.
    file_n : int
        Seed or file index.
    logs : str, optional
        Folder of the files. Default is LOGS.

    Returns
    -------
    tuple of str
        (train_loss_<size>_<file_n>.txt, test_loss_<size>_<file_n>.txt).
    """
    train_file = f"{logs}train_loss_{size}_{file_n}.txt"
    test_file = f"{logs}test_loss_{size}_{file_n}.txt"

    return train_file, test_file
