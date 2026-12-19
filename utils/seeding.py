from torch.utils.data import get_worker_info
import numpy as np
import random
import torch


# ============================================================
# GLOBAL SEED
# ============================================================
def seed_everything(seed):
    """
    Seeds python, numpy and torch (CPU and CUDA) and makes cuDNN
    deterministic.

    Parameters
    ----------
    seed : int
        Global seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATALOADER WORKERS
# ============================================================
def _base_dataset(dataset):
    """
    Unwraps torch Subset (random_split) and other wrappers down to the
    SeismoDataset.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Dataset of the worker.

    Returns
    -------
    SeismoDataset
        The innermost dataset.
    """
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset

    return dataset


def train_worker_init(worker_id):
    """
    worker_init_fn for the training DataLoader. Gives each worker its own
    augmentation RNG, seeded from the worker seed that torch derives from the
    DataLoader generator, so augmentations change every epoch and the run is
    reproducible.

    Parameters
    ----------
    worker_id : int
        Worker index (unused; the seed comes from get_worker_info).
    """
    info = get_worker_info()
    seed = info.seed % 2**32
    random.seed(seed)
    np.random.seed(seed)
    _base_dataset(info.dataset).aug_rng = np.random.default_rng(seed)


def eval_worker_init(worker_id):
    """
    worker_init_fn for validation/test DataLoaders. Keeps augmentations fixed
    per sample (seed + idx), so every model sees the same waveforms.

    Parameters
    ----------
    worker_id : int
        Worker index (unused; the seed comes from get_worker_info).
    """
    info = get_worker_info()
    seed = info.seed % 2**32
    random.seed(seed)
    np.random.seed(seed)
    _base_dataset(info.dataset).aug_rng = None
