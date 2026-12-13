"""
Environment check script.
Run this on AutoDL (or any machine) to verify project setup before training.

Usage:
    python scripts/check_env.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
errors = []


def check(condition, msg):
    if condition:
        print(f"  [OK] {msg}")
    else:
        print(f"  [FAIL] {msg}")
        errors.append(msg)


def main():
    print("=" * 50)
    print("  Environment Check — Fabric Defect Detection")
    print("=" * 50)

    # Python
    print(f"\n[Python {sys.version_info.major}.{sys.version_info.minor}]")
    check(sys.version_info >= (3, 9), "Python >= 3.9")

    # PyTorch + CUDA
    print("\n[PyTorch]")
    try:
        import torch
        print(f"  PyTorch {torch.__version__}")
        check(torch.cuda.is_available(), "CUDA available")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    except ImportError:
        check(False, "PyTorch installed")

    # Ultralytics
    print("\n[Ultralytics]")
    try:
        import ultralytics
        print(f"  YOLO v{ultralytics.__version__}")
        check(True, "Ultralytics installed")
        import importlib.util
        spec = importlib.util.find_spec("ultralytics")
        check(
            spec is not None and "yolov12" in str(spec.origin),
            "Using project yolov12/ fork",
        )
    except ImportError:
        check(False, "Ultralytics installed (pip install ultralytics)")

    # Paths
    print("\n[Project Structure]")
    check((PROJECT_ROOT / "yolov12").exists(), "yolov12/ codebase")
    check((PROJECT_ROOT / "data" / "tianchi_fabric").exists(), "data/tianchi_fabric/ dataset")
    data_root = PROJECT_ROOT / "data" / "tianchi_fabric"
    check((data_root / "data_v2.yaml").exists(), "data/tianchi_fabric/data_v2.yaml")
    check((data_root / "train_v2" / "images").exists(), "train_v2 images")
    check((data_root / "valid_v2" / "images").exists(), "valid_v2 images")
    check((PROJECT_ROOT / "data" / "tianchi_fabric" / "test" / "images").exists(), "test images")

    # Data YAML content
    print("\n[Dataset Config]")
    try:
        import yaml
        with open(
            PROJECT_ROOT / "data" / "tianchi_fabric" / "data_v2.yaml",
            encoding="utf-8",
        ) as f:
            cfg = yaml.safe_load(f)
        print(f"  Classes: {cfg['nc']} — {cfg['names']}")
        print(f"  Train: {cfg['train']}")
        print(f"  Valid: {cfg['val']}")
        print(f"  Test: {cfg['test']}")
    except Exception as e:
        check(False, f"read data_v2.yaml: {e}")

    print("\n[Dataset Quality]")
    quality_report = PROJECT_ROOT / "reports" / "data_quality_report.json"
    check(quality_report.exists(), "reports/data_quality_report.json")
    if quality_report.exists():
        try:
            import json
            with quality_report.open(encoding="utf-8") as f:
                report = json.load(f)
            check(report.get("valid") is True, "dataset quality report is valid")
        except Exception as e:
            check(False, f"read dataset quality report: {e}")

    print(f"\n{'=' * 50}")
    if errors:
        print(f"  {len(errors)} issue(s) found — fix before training")
        for e in errors:
            print(f"    - {e}")
        raise SystemExit(1)
    print("  All checks passed! Ready to train.")
    print(f"{'=' * 50}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
