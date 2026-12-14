"""Seed every random number generator the pipeline uses."""

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (when installed) PyTorch.

    Full bitwise determinism on GPU is not guaranteed; the seed makes splits and
    CPU runs reproducible, and the metadata records the seed for every run.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # the data tooling works without PyTorch
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - no GPU in development
        torch.cuda.manual_seed_all(seed)
