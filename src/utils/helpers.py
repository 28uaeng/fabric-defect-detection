"""Shared utilities: paths, seeds, environment setup."""
import os
import random
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("FABRIC_PROJECT_ROOT", Path(__file__).resolve().parents[2]))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_experiment_dir(name):
    return PROJECT_ROOT / "experiments" / name


def get_data_dir(subdir=""):
    return PROJECT_ROOT / "data" / subdir
