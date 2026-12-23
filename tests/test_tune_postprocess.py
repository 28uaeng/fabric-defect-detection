import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.tune_postprocess import (
    apply_agnostic_nms,
    apply_nms,
    count_matches,
    group_ground_truth,
    group_predictions,
    make_folds,
)


class TunePostprocessTests(unittest.TestCase):
    def test_make_folds_covers_every_image_once(self):
        labels = {
            f"image_{index}": [{"class_id": 0, "bbox": (0, 0, 10, 10)}]
            for index in range(11)
        }
        folds = make_folds(labels, num_folds=5, seed=0)
        flattened = [image_id for fold in folds for image_id in fold]
        self.assertEqual(len(flattened), len(labels))
        self.assertEqual(set(flattened), set(labels))

    def test_agnostic_nms_suppresses_cross_class_overlap(self):
        predictions = {
            "image": [
                {
                    "image_id": "image",
                    "class_id": 0,
                    "bbox": (0, 0, 10, 10),
                    "score": 0.9,
                },
                {
                    "image_id": "image",
                    "class_id": 1,
                    "bbox": (0, 0, 10, 10),
                    "score": 0.8,
                },
            ]
        }
        kept = apply_agnostic_nms(["image"], predictions, 0.25, 0.5)
        self.assertEqual(len(kept["image"]), 1)
        self.assertEqual(kept["image"][0]["class_id"], 0)

    def test_guarded_conflict_nms_only_suppresses_weak_cross_class_box(self):
        predictions = {
            "weak_conflict": [
                {
                    "image_id": "weak_conflict",
                    "class_id": 0,
                    "bbox": (0, 0, 10, 10),
                    "score": 0.9,
                },
                {
                    "image_id": "weak_conflict",
                    "class_id": 1,
                    "bbox": (0, 0, 10, 10),
                    "score": 0.2,
                },
            ],
            "moderate_conflict": [
                {
                    "image_id": "moderate_conflict",
                    "class_id": 0,
                    "bbox": (0, 0, 10, 10),
                    "score": 0.9,
                },
                {
                    "image_id": "moderate_conflict",
                    "class_id": 1,
                    "bbox": (0, 0, 10, 10),
                    "score": 0.3,
                },
            ],
        }
        kept = apply_nms(
            ["weak_conflict", "moderate_conflict"],
            predictions,
            confidence=0.16,
            nms_iou=0.5,
            policy="guarded_conflict",
        )
        self.assertEqual(len(kept["weak_conflict"]), 1)
        self.assertEqual(len(kept["moderate_conflict"]), 2)

    def test_matching_counts_correct_class_true_positive(self):
        labels = {
            "image": [
                {"class_id": 0, "bbox": (0, 0, 10, 10)},
                {"class_id": 1, "bbox": (20, 0, 10, 10)},
            ]
        }
        predictions = [
            {
                "image_id": "image",
                "class_id": 0,
                "bbox": (0, 0, 10, 10),
                "score": 0.9,
            },
            {
                "image_id": "image",
                "class_id": 0,
                "bbox": (20, 0, 10, 10),
                "score": 0.8,
            },
        ]
        grouped_predictions = group_predictions(predictions)
        grouped_gt = group_ground_truth(labels)
        true_positives, predicted, ground_truth = count_matches(
            ["image"],
            grouped_predictions,
            grouped_gt,
        )
        self.assertEqual(true_positives, 1)
        self.assertEqual(predicted, 2)
        self.assertEqual(ground_truth, 2)


if __name__ == "__main__":
    unittest.main()
