import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import evaluate_experiment as evaluator


class EvaluateExperimentTests(unittest.TestCase):
    def test_box_iou(self):
        self.assertAlmostEqual(
            evaluator.box_iou((0, 0, 2, 2), (1, 1, 2, 2)),
            1 / 7,
        )

    def test_recall_at_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            images_dir = tmp_path / "images"
            images_dir.mkdir()
            from PIL import Image

            Image.new("RGB", (10, 10), "white").save(images_dir / "img1.jpg")
            labels = {
                "img1": [
                    {
                        "class_id": 1,
                        "bbox": (0.2, 0.2, 0.4, 0.4),
                    }
                ]
            }
            predictions = [
                {
                    "image_id": "img1",
                    "category_id": 2,
                    "bbox": [0, 0, 5, 5],
                    "score": 0.9,
                },
                {
                    "image_id": "img1",
                    "category_id": 2,
                    "bbox": [8, 8, 1, 1],
                    "score": 0.1,
                },
            ]
            recall = evaluator.compute_recall_at_threshold(
                predictions,
                labels,
                images_dir,
                confidence=0.25,
                iou_threshold=0.5,
            )
            self.assertEqual(recall["1"], 1.0)

    def test_group_metrics(self):
        per_class = {
            0: {"AP50": 0.8},
            1: {"AP50": 0.2},
            2: {"AP50": 0.4},
        }
        recall = {"0": 0.9, "1": 0.1, "2": 0.5}
        counts = Counter({0: 300, 1: 10, 2: 50})
        grouped = evaluator.group_metrics(per_class, recall, counts, 50, 200)
        self.assertEqual(grouped["tail"]["class_count"], 1)
        self.assertEqual(grouped["mid"]["class_count"], 1)
        self.assertEqual(grouped["head"]["class_count"], 1)
        self.assertAlmostEqual(grouped["tail"]["macro_AP50"], 0.2)

    def test_parse_box_metrics(self):
        box = SimpleNamespace(
            ap_class_index=[0, 1],
            names={0: "a", 1: "b"},
            ap50=[0.8, 0.4],
            ap=[0.5, 0.2],
            p=[0.9, 0.7],
            r=[0.8, 0.6],
            f1=[0.85, 0.65],
            map50=0.6,
            map=0.35,
            mp=0.8,
            mr=0.7,
        )
        result = SimpleNamespace(box=box, speed={"inference": 1.0})
        summary, per_class = evaluator.parse_box_metrics(
            result, Counter({0: 10, 1: 5}), 20
        )
        self.assertEqual(summary["images"], 20)
        self.assertEqual(summary["instances"], 15)
        self.assertAlmostEqual(per_class[0]["AP50"], 0.8)
        self.assertAlmostEqual(per_class[0]["AP50_95"], 0.5)


if __name__ == "__main__":
    unittest.main()
