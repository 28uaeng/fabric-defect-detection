import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fabric_data.repeat_sampler import RepeatedIndicesSampler, build_repeat_plan


def make_label(*class_ids):
    if not class_ids:
        return {"cls": torch.empty((0, 1))}
    return {"cls": torch.tensor([[float(class_id)] for class_id in class_ids])}


class RepeatSamplerTests(unittest.TestCase):
    def test_build_repeat_plan_preserves_every_image_and_boosts_rare_classes(self):
        labels = [
            make_label(0),
            make_label(0),
            make_label(0),
            make_label(0),
            make_label(0),
            make_label(1, 2),
            make_label(1),
            make_label(2),
            make_label(),
        ]
        indices, report = build_repeat_plan(
            labels,
            num_classes=3,
            target_images=4,
            max_repeat=3,
        )

        self.assertEqual(report["images_before"], 9)
        self.assertEqual(report["images_after"], len(indices))
        self.assertEqual(set(indices), set(range(len(labels))))
        self.assertEqual(report["class_image_counts_before"]["2"], 2)
        self.assertEqual(report["class_image_counts_after"]["2"], 4)
        self.assertEqual(report["minimum_class_images_after"], 4)
        self.assertEqual(report["background_images"], 1)
        self.assertEqual(report["background_fraction_after"], 1 / len(indices))
        self.assertEqual(report["maximum_repeat_used"], 2)

    def test_sampler_is_deterministic_and_repeats_required_indices(self):
        indices = [0, 0, 1, 2, 2, 2]
        first = RepeatedIndicesSampler(indices, seed=7)
        second = RepeatedIndicesSampler(indices, seed=7)
        order_a = list(first)
        order_b = list(second)
        self.assertEqual(order_a, order_b)
        self.assertEqual(sorted(order_a), sorted(indices))
        self.assertEqual(len(first), len(indices))
        self.assertEqual(sorted(list(first)), sorted(indices))


if __name__ == "__main__":
    unittest.main()
