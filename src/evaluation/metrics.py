"""Detection and denoising evaluation metrics."""
import numpy as np


def compute_psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(mse))


def compute_map(pr, gt, iou=0.5):
    """Placeholder for mAP calculation."""
    return 0.0
