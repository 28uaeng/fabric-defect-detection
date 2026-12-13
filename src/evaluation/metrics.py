"""Detection and denoising evaluation metrics."""
from __future__ import annotations

import numpy as np


def compute_psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(mse))


def compute_map(predictions, ground_truth, iou=0.5):
    """Compute COCO-style AP with pycocotools.

    ``predictions`` and ``ground_truth`` should be COCO-style dictionaries.
    This wrapper is intentionally explicit about the dependency instead of
    returning a misleading placeholder value.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError(
            "pycocotools is required for COCO mAP. "
            "Install it with: pip install pycocotools"
        ) from exc

    coco_gt = COCO()
    coco_gt.dataset = ground_truth
    coco_gt.createIndex()

    coco_pred = coco_gt.loadRes(predictions)
    evaluator = COCOeval(coco_gt, coco_pred, "bbox")
    evaluator.params.iouThrs = [iou]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return float(evaluator.stats[0])
