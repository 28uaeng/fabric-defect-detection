import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import validate_experiment as validator


class ValidateExperimentTests(unittest.TestCase):
    def test_config_requires_seed_and_outputs(self):
        config = {
            "name": "test",
            "type": "yolo",
            "data": "data.yaml",
            "model": "model.pt",
            "epochs": 1,
            "batch": 1,
            "imgsz": 1280,
            "seed": 0,
            "device": 0,
            "workers": 1,
            "depends_on": [],
            "required_outputs": ["results.csv"],
        }
        self.assertEqual(validator.validate_config(config), [])

        bad_config = dict(config)
        bad_config["seed"] = None
        errors = validator.validate_config(bad_config)
        self.assertTrue(any("seed" in error for error in errors))

    def test_python_config_requires_script(self):
        config = {
            "name": "test",
            "type": "python",
            "depends_on": [],
            "required_outputs": ["results.json"],
        }
        errors = validator.validate_config(config)
        self.assertTrue(any("script" in error for error in errors))

    def test_validate_does_not_require_completion_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            experiments_dir = Path(tmp)
            exp_dir = experiments_dir / "exp001_test"
            exp_dir.mkdir()
            (exp_dir / "config.yaml").write_text(
                "\n".join(
                    [
                        "name: test",
                        "type: yolo",
                        "data: data.yaml",
                        "model: model.pt",
                        "epochs: 1",
                        "batch: 1",
                        "imgsz: 640",
                        "seed: 0",
                        "device: -1",
                        "workers: 0",
                        "depends_on: []",
                        "required_outputs:",
                        "  - results.csv",
                        "  - weights/best.pt",
                    ]
                ),
                encoding="utf-8",
            )
            (exp_dir / "command.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            (exp_dir / "logs").mkdir()
            (exp_dir / "logs" / "train.log").write_text("ok", encoding="utf-8")
            (exp_dir / "results.csv").write_text(
                "epoch,mAP50(B)\n1,0.5\n", encoding="utf-8"
            )
            (exp_dir / "weights").mkdir()
            (exp_dir / "weights" / "best.pt").write_bytes(b"fake")

            with patch.object(validator, "EXPERIMENTS_DIR", experiments_dir):
                code, errors = validator.validate("exp001_test")

            self.assertEqual(code, 0, errors)
            self.assertFalse((exp_dir / ".complete").exists())


if __name__ == "__main__":
    unittest.main()
