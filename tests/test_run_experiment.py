import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import run_experiment as runner


class FakeProcess:
    def __init__(self, stdout, exp_dir):
        self.exp_dir = exp_dir
        self.stdout = iter([b"fake training output\n"])

    def __enter__(self):
        (self.exp_dir / "results.csv").write_text(
            "epoch,mAP50(B)\n1,0.25\n", encoding="utf-8"
        )
        weights = self.exp_dir / "weights"
        weights.mkdir(exist_ok=True)
        (weights / "best.pt").write_bytes(b"fake-weights")
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def wait(self):
        return 0


class RunExperimentTests(unittest.TestCase):
    def test_build_yolo_command_reuses_experiment_directory(self):
        config = {
            "type": "yolo",
            "model": "yolov12n.pt",
            "data": "data/tianchi_fabric/data_v2.yaml",
            "epochs": 1,
            "batch": 1,
            "imgsz": 1280,
            "seed": 0,
            "patience": 1,
            "close_mosaic": 1,
            "device": 0,
            "workers": 1,
            "rect": True,
            "exist_ok": False,
            "optimizer": "SGD",
            "lr0": 0.001,
            "cos_lr": True,
            "warmup_epochs": 3,
        }
        command = runner.build_command(config, "exp_test")
        self.assertIn("exist_ok=True", command)
        self.assertIn("optimizer=SGD", command)
        self.assertIn("lr0=0.001", command)
        self.assertIn("cos_lr=True", command)
        self.assertIn("warmup_epochs=3", command)
        self.assertIn("name=exp_test", command)
        self.assertIn("project=experiments", command)
        self.assertNotIn("name=exp_test2", command)
        data_argument = next(item for item in command if item.startswith("data="))
        self.assertTrue(Path(data_argument.removeprefix("data=")).is_absolute())

    def test_build_yolo_command_supports_custom_trainer_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            script = tmp_root / "scripts" / "train_custom.py"
            script.parent.mkdir(parents=True)
            script.write_text("print('custom')\n", encoding="utf-8")
            config = {
                "type": "yolo",
                "trainer_script": "scripts/train_custom.py",
            }
            with patch.object(runner, "ROOT", tmp_root):
                command = runner.build_command(config, "exp_custom")
            self.assertEqual(command, [sys.executable, str(script.resolve()), "exp_custom"])

    def test_stopped_marker_blocks_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            (exp_dir / ".stopped").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "marked stopped"):
                runner.check_running_state(exp_dir)

    def test_end_to_end_markers_require_validation_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            exp_dir = tmp_root / "exp001_test"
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
                        "rect: true",
                        "seed: 0",
                        "patience: 1",
                        "close_mosaic: 1",
                        "device: -1",
                        "workers: 0",
                        "exist_ok: false",
                        "depends_on: []",
                        "required_outputs:",
                        "  - results.csv",
                        "  - weights/best.pt",
                    ]
                ),
                encoding="utf-8",
            )

            def fake_popen(command, **kwargs):
                return FakeProcess(kwargs.get("stdout"), exp_dir)

            with patch.object(runner, "EXPERIMENTS_DIR", tmp_root):
                with patch.object(runner, "ROOT", tmp_root):
                    with patch.object(runner, "parse_args", return_value=Namespace(experiment_id="exp001_test")):
                        with patch.object(runner.subprocess, "Popen", side_effect=fake_popen):
                            with patch.object(runner.subprocess, "run", return_value=Namespace(returncode=0)):
                                with patch.object(runner.os, "name", "nt"):
                                    self.assertEqual(runner.main(), 0)

            self.assertTrue((exp_dir / ".complete").exists())
            self.assertFalse((exp_dir / ".running").exists())
            self.assertFalse((exp_dir / ".validation_failed").exists())
            self.assertIn(
                b"fake training output",
                (exp_dir / "logs" / "train.log").read_bytes(),
            )

    def test_start_failure_cleans_running_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            exp_dir = tmp_root / "exp001_test"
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
                        "patience: 1",
                        "close_mosaic: 1",
                        "device: -1",
                        "workers: 0",
                        "exist_ok: false",
                        "depends_on: []",
                        "required_outputs:",
                        "  - results.csv",
                    ]
                ),
                encoding="utf-8",
            )

            with patch.object(runner, "EXPERIMENTS_DIR", tmp_root):
                with patch.object(runner, "ROOT", tmp_root):
                    with patch.object(
                        runner,
                        "parse_args",
                        return_value=Namespace(experiment_id="exp001_test"),
                    ):
                        with patch.object(
                            runner.subprocess,
                            "Popen",
                            side_effect=FileNotFoundError("yolo"),
                        ):
                            self.assertEqual(runner.main(), 127)

            self.assertFalse((exp_dir / ".running").exists())
            self.assertTrue((exp_dir / ".failed").exists())
            self.assertFalse((exp_dir / ".complete").exists())


if __name__ == "__main__":
    unittest.main()
