"""Deterministic repeat-factor sampling for long-tailed detection datasets."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import torch
from torch.utils.data import Sampler


def extract_image_classes(label: dict) -> set[int]:
    """Return the unique class ids present in one YOLO label dictionary."""
    values = label.get("cls")
    if values is None or len(values) == 0:
        return set()
    if hasattr(values, "reshape"):
        values = values.reshape(-1).tolist()
    return {int(value) for value in values}


def build_repeat_plan(
    labels: Sequence[dict],
    num_classes: int,
    target_images: int,
    max_repeat: int,
) -> tuple[list[int], dict]:
    """Build repeat indices and an auditable class-coverage report."""
    if target_images < 1:
        raise ValueError("target_images must be positive.")
    if max_repeat < 1:
        raise ValueError("max_repeat must be positive.")
    if not labels:
        raise ValueError("Cannot build a repeat plan for an empty dataset.")

    image_classes = [extract_image_classes(label) for label in labels]
    for classes in image_classes:
        invalid = [class_id for class_id in classes if not 0 <= class_id < num_classes]
        if invalid:
            raise ValueError(f"Class ids outside range 0..{num_classes - 1}: {invalid}")

    image_counts: Counter[int] = Counter()
    for classes in image_classes:
        image_counts.update(classes)

    missing_classes = [class_id for class_id in range(num_classes) if image_counts[class_id] == 0]
    if missing_classes:
        raise ValueError(f"Training labels are missing classes: {missing_classes}")

    expanded_indices: list[int] = []
    repeat_factors: list[int] = []
    effective_counts: Counter[int] = Counter()
    repeat_histogram: Counter[int] = Counter()
    background_images = 0

    for index, classes in enumerate(image_classes):
        repeat = 1
        if classes:
            rarest_count = min(image_counts[class_id] for class_id in classes)
            repeat = min(max_repeat, max(1, math.ceil(target_images / rarest_count)))
            effective_counts.update({class_id: repeat for class_id in classes})
        else:
            background_images += 1

        expanded_indices.extend([index] * repeat)
        repeat_factors.append(repeat)
        repeat_histogram[repeat] += 1

    total_before = len(labels)
    total_after = len(expanded_indices)
    report = {
        "method": "repeat_factor_class_balance",
        "target_images_per_class": target_images,
        "max_repeat": max_repeat,
        "images_before": total_before,
        "images_after": total_after,
        "added_image_samples": total_after - total_before,
        "expansion_ratio": total_after / total_before,
        "background_images": background_images,
        "background_fraction_before": background_images / total_before,
        "background_fraction_after": background_images / total_after,
        "repeat_histogram": {
            str(repeat): count for repeat, count in sorted(repeat_histogram.items())
        },
        "class_image_counts_before": {
            str(class_id): image_counts[class_id] for class_id in range(num_classes)
        },
        "class_image_counts_after": {
            str(class_id): effective_counts[class_id] for class_id in range(num_classes)
        },
        "minimum_class_images_after": min(effective_counts.values()),
        "maximum_repeat_used": max(repeat_factors),
    }
    return expanded_indices, report


class RepeatedIndicesSampler(Sampler[int]):
    """Shuffle a fixed expanded index list with a reproducible epoch seed."""

    def __init__(self, indices: Sequence[int], seed: int = 0) -> None:
        self.indices = [int(index) for index in indices]
        if not self.indices:
            raise ValueError("Sampler indices must not be empty.")
        if any(index < 0 for index in self.indices):
            raise ValueError("Indices must be non-negative dataset indices.")
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1
        order = torch.randperm(len(self.indices), generator=generator).tolist()
        return (self.indices[position] for position in order)

    def __len__(self) -> int:
        return len(self.indices)
