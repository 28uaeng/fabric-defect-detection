"""Class-balanced BCE utilities for long-tailed fabric defect detection."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_label_file(path: Path, num_classes: int) -> list[int]:
    """Parse class ids from one YOLO label file with strict validation."""
    class_ids = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"Invalid YOLO label in {path}:{line_number}: expected 5 fields"
            )
        class_id = int(float(parts[0]))
        if not 0 <= class_id < num_classes:
            raise ValueError(
                f"Class id {class_id} outside 0..{num_classes - 1} "
                f"in {path}:{line_number}"
            )
        for value in parts[1:]:
            float(value)
        class_ids.append(class_id)
    return class_ids


def count_dataset_instances(
    images_dir: Path,
    num_classes: int,
    labels_dir: Path | None = None,
) -> dict:
    """Count training instances over image entries, including backgrounds."""
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Training image directory not found: {images_dir}")
    labels_dir = Path(labels_dir) if labels_dir is not None else images_dir.parent / "labels"

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"No images found in: {images_dir}")

    counts = [0] * num_classes
    labeled_images = 0
    background_images = 0
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            background_images += 1
            continue
        class_ids = parse_label_file(label_path, num_classes)
        if class_ids:
            labeled_images += 1
        else:
            background_images += 1
        for class_id in class_ids:
            counts[class_id] += 1

    return {
        "images": len(image_paths),
        "labeled_images": labeled_images,
        "background_images": background_images,
        "boxes": sum(counts),
        "class_counts": counts,
    }


def compute_class_weights(
    class_counts: Sequence[int],
    power: float = 0.5,
    min_weight: float = 0.5,
    max_weight: float = 3.0,
) -> dict[str, torch.Tensor]:
    """Compute inverse-frequency class weights clipped to a fixed range."""
    if power <= 0:
        raise ValueError("power must be positive.")
    if min_weight <= 0:
        raise ValueError("min_weight must be positive.")
    if max_weight < min_weight:
        raise ValueError("max_weight must be greater than or equal to min_weight.")
    if not class_counts:
        raise ValueError("class_counts must not be empty.")

    normalized_counts = [int(count) for count in class_counts]
    if any(count <= 0 for count in normalized_counts):
        missing = [
            index for index, count in enumerate(normalized_counts) if count <= 0
        ]
        raise ValueError(f"Training labels are missing classes: {missing}")

    total_boxes = sum(normalized_counts)
    num_classes = len(normalized_counts)
    raw_weights = [
        (total_boxes / (num_classes * count)) ** power
        for count in normalized_counts
    ]
    clipped_weights = [
        min(max(weight, min_weight), max_weight) for weight in raw_weights
    ]
    return {
        "raw_weights": torch.tensor(raw_weights, dtype=torch.float32),
        "weights": torch.tensor(clipped_weights, dtype=torch.float32),
    }


class ClassBalancedBCEWithLogitsLoss(nn.Module):
    """BCE with per-class positive-term weights for soft YOLO targets.

    PyTorch's ``pos_weight`` multiplies only the target-positive term of BCE.
    Negative terms stay unchanged, preventing rare-class background anchors from
    being amplified together with the rare positive anchors.
    """

    def __init__(self, class_weights: torch.Tensor) -> None:
        super().__init__()
        weights = torch.as_tensor(class_weights, dtype=torch.float32)
        if weights.ndim != 1 or weights.numel() == 0:
            raise ValueError("class_weights must be a non-empty 1D tensor.")
        if not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("class_weights must contain finite positive values.")
        self.register_buffer("pos_weight", weights.clone())

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if input.shape[-1] != self.pos_weight.numel():
            raise ValueError(
                f"Expected {self.pos_weight.numel()} classes in input, "
                f"got shape {tuple(input.shape)}"
            )
        return F.binary_cross_entropy_with_logits(
            input,
            target,
            reduction="none",
            pos_weight=self.pos_weight.to(device=input.device, dtype=input.dtype),
        )
