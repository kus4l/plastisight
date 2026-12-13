"""Fix random seeds so runs can be repeated (reproducibility rule 4).

We seed Python's ``random``, NumPy and, if installed, PyTorch. Full GPU determinism can make
training slower, so it is behind a flag (``deterministic`` in base.yaml).
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every random number generator we use."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"seed must be an int, got {seed!r}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # torch is optional for the light modules and tests
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Needed by some CUDA ops for deterministic results.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_rng(seed: int) -> np.random.Generator:
    """A separate NumPy generator, used where we want randomness that does not touch global state
    (for example data splits and bootstrap resampling)."""
    return np.random.default_rng(seed)
