"""Shared utilities: paths, seeds, environment setup."""
import random
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT = Path(r"D:\大创\中期\fabric-defect-detection")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_experiment_dir(name):
    return PROJECT_ROOT / "experiments" / name


def get_data_dir(subdir=""):
    return PROJECT_ROOT / "data" / subdir
