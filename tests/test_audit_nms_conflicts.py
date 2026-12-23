import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.audit_nms_conflicts import (
    audit_ground_truth_overlap,
    audit_policy,
)
from scripts.tune_postprocess import group_ground_truth, group_predictions


class AuditNmsConflictsTests(unittest.TestCase):
    def test_ground_truth_audit_counts_only_cross_class_overlap(self):
        labels = {
            "overlap": [
                {"class_id": 0, "bbox": (0, 0, 10, 10)},
                {"class_id": 1, "bbox": (0, 0, 10, 10)},
            ],
            "same_class": [
                {"class_id": 0, "bbox": (0, 0, 10, 10)},
                {"class_id": 0, "bbox": (0, 0, 10, 10)},
            ],
        }
        result = audit_ground_truth_overlap(labels, 0.4, {0: "A", 1: "B"})
        self.assertEqual(result["cross_class_pairs"], 1)
        self.assertEqual(result["image_ids"], ["overlap"])
        self.assertAlmostEqual(result["max_iou"], 1.0)

    def test_agnostic_nms_loses_true_positive_that_guarded_rule_preserves(self):
        labels = {
            "weak_conflict": [
                {"class_id": 0, "bbox": (0, 0, 10, 10)},
                {"class_id": 1, "bbox": (0, 0, 10, 10)},
            ],
            "moderate_conflict": [
                {"class_id": 0, "bbox": (0, 0, 10, 10)},
                {"class_id": 1, "bbox": (0, 0, 10, 10)},
            ],
        }
        predictions = [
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
        ]
        grouped_predictions = group_predictions(predictions)
        grouped_gt = group_ground_truth(labels)
        image_ids = list(labels)
        names = {0: "A", 1: "B"}

        agnostic = audit_policy(
            image_ids,
            grouped_predictions,
            grouped_gt,
            overlap_image_ids=set(labels),
            names=names,
            confidence=0.16,
            nms_iou=0.5,
            policy="agnostic",
            high_confidence=0.5,
            weak_confidence=0.25,
        )
        guarded = audit_policy(
            image_ids,
            grouped_predictions,
            grouped_gt,
            overlap_image_ids=set(labels),
            names=names,
            confidence=0.16,
            nms_iou=0.5,
            policy="guarded_conflict",
            high_confidence=0.5,
            weak_confidence=0.25,
        )

        self.assertEqual(agnostic["after_nms"]["true_positives"], 2)
        self.assertEqual(
            agnostic["baseline_matched_true_positives_lost"]["cross_class"],
            2,
        )
        self.assertEqual(guarded["after_nms"]["true_positives"], 3)
        self.assertEqual(
            guarded["baseline_matched_true_positives_lost"]["cross_class"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
