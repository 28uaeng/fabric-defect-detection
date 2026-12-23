import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_errors import analyze_model, load_labels, load_predictions


class AnalyzeErrorsTests(unittest.TestCase):
    def test_error_categories_and_threshold_sweep(self):
        labels = {
            "tp": [{"class_id": 0, "bbox": (0, 0, 10, 10)}],
            "low_conf": [{"class_id": 0, "bbox": (0, 0, 10, 10)}],
            "localized": [{"class_id": 0, "bbox": (0, 0, 10, 10)}],
            "confused": [{"class_id": 1, "bbox": (0, 0, 10, 10)}],
            "missed": [{"class_id": 0, "bbox": (0, 0, 10, 10)}],
            "background": [],
        }
        predictions = [
            {"image_id": "tp", "class_id": 0, "bbox": (0, 0, 10, 10), "score": 0.9},
            {"image_id": "low_conf", "class_id": 0, "bbox": (0, 0, 10, 10), "score": 0.1},
            {"image_id": "localized", "class_id": 0, "bbox": (6, 0, 10, 10), "score": 0.8},
            {"image_id": "confused", "class_id": 0, "bbox": (0, 0, 10, 10), "score": 0.8},
            {"image_id": "background", "class_id": 0, "bbox": (50, 50, 10, 10), "score": 0.8},
        ]
        result = analyze_model(
            "synthetic",
            labels,
            predictions,
            num_classes=2,
            confidence=0.25,
            low_confidence=0.05,
            iou_threshold=0.5,
        )
        class_zero = result["per_class"]["0"]
        class_one = result["per_class"]["1"]

        self.assertEqual(class_zero["tp_at_conf"], 1)
        self.assertEqual(class_zero["fn_low_conf_correct"], 1)
        self.assertEqual(class_zero["fn_localization"], 1)
        self.assertEqual(class_one["fn_high_conf_class_confusion"], 1)
        self.assertEqual(class_zero["fn_missed"], 1)
        self.assertEqual(result["at_confidence"]["true_positives"], 1)
        self.assertEqual(result["at_confidence"]["predictions"], 4)
        self.assertEqual(result["error_totals"]["fp_background"], 1)
        self.assertGreater(result["best_micro_f1"]["f1"], result["at_confidence"]["f1"])
        self.assertGreaterEqual(result["best_micro_f1"]["true_positives"], 2)

    def test_prediction_category_ids_are_converted_to_zero_based(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "image_id": "image",
                            "category_id": 2,
                            "bbox": [1, 2, 3, 4],
                            "score": 0.8,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            predictions = load_predictions(path)
        self.assertEqual(predictions[0]["class_id"], 1)

    def test_load_labels_includes_normal_images_without_label_files(self):
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels_dir = root / "labels"
            images_dir = root / "images"
            labels_dir.mkdir()
            images_dir.mkdir()
            Image.new("RGB", (10, 10), "white").save(images_dir / "defect.jpg")
            Image.new("RGB", (10, 10), "white").save(images_dir / "background.jpg")
            (labels_dir / "defect.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n",
                encoding="utf-8",
            )
            labels = load_labels(labels_dir, 10, 10)
        self.assertEqual(set(labels), {"defect", "background"})
        self.assertEqual(len(labels["defect"]), 1)
        self.assertEqual(labels["background"], [])


if __name__ == "__main__":
    unittest.main()
