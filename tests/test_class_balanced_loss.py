import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fabric_models.class_balanced_loss import (
    ClassBalancedBCEWithLogitsLoss,
    compute_class_weights,
    count_dataset_instances,
)


class ClassBalancedLossTests(unittest.TestCase):
    def test_count_dataset_instances_includes_background_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()
            (images / "a.jpg").write_bytes(b"")
            (images / "b.png").write_bytes(b"")
            (images / "background.jpg").write_bytes(b"")
            (labels / "a.txt").write_text(
                "0 0.5 0.5 0.1 0.1\n2 0.25 0.25 0.1 0.1\n",
                encoding="utf-8",
            )
            (labels / "b.txt").write_text(
                "0 0.4 0.4 0.2 0.2\n0 0.6 0.6 0.1 0.1\n",
                encoding="utf-8",
            )
            result = count_dataset_instances(images, num_classes=3)

        self.assertEqual(result["images"], 3)
        self.assertEqual(result["labeled_images"], 2)
        self.assertEqual(result["background_images"], 1)
        self.assertEqual(result["boxes"], 4)
        self.assertEqual(result["class_counts"], [3, 0, 1])

    def test_invalid_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()
            (images / "bad.jpg").write_bytes(b"")
            (labels / "bad.txt").write_text(
                "3 0.5 0.5 0.1 0.1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "outside 0..2"):
                count_dataset_instances(images, num_classes=3)

    def test_inverse_frequency_sqrt_weights_are_clipped(self):
        result = compute_class_weights(
            [100, 1, 25, 4],
            power=0.5,
            min_weight=0.5,
            max_weight=3.0,
        )
        expected_raw = [
            math.sqrt(130 / 400),
            math.sqrt(130 / 4),
            math.sqrt(130 / 100),
            math.sqrt(130 / 16),
        ]
        expected_clipped = [min(max(value, 0.5), 3.0) for value in expected_raw]
        torch.testing.assert_close(
            result["raw_weights"],
            torch.tensor(expected_raw),
            rtol=1e-6,
            atol=1e-6,
        )
        torch.testing.assert_close(
            result["weights"],
            torch.tensor(expected_clipped),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertEqual(result["weights"][1].item(), 3.0)

    def test_class_balanced_bce_weights_only_positive_terms(self):
        logits = torch.zeros(1, 1, 2, requires_grad=True)
        targets = torch.tensor([[[1.0, 0.0]]])
        weights = torch.tensor([0.5, 2.0])
        loss_fn = ClassBalancedBCEWithLogitsLoss(weights)
        actual = loss_fn(logits, targets)
        expected = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=weights,
        )
        torch.testing.assert_close(actual, expected)
        self.assertAlmostEqual(actual[0, 0, 0].item(), 0.5 * math.log(2), places=6)
        self.assertAlmostEqual(actual[0, 0, 1].item(), math.log(2), places=6)

    def test_class_balanced_bce_rejects_missing_class_weight(self):
        loss_fn = ClassBalancedBCEWithLogitsLoss(torch.ones(3))
        with self.assertRaisesRegex(ValueError, "Expected 3 classes"):
            loss_fn(torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))


if __name__ == "__main__":
    unittest.main()
