"""
YOLOv12n baseline training script

Usage (on AutoDL with GPU):
    cd /root/autodl-tmp/fabric-defect-detection
    python scripts/train_yolov12n.py

Or directly with yolo CLI:
    cd /root/autodl-tmp/fabric-defect-detection/yolov12
    yolo train \
        model=yolov12n.pt \
        data=../data/tianchi_fabric/data.yaml \
        epochs=100 batch=16 imgsz=640 \
        device=0 \
        project=../experiments \
        name=tianchi_yolov12n_baseline \
        exist_ok=True
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
YOLO_DIR = PROJECT_ROOT / "yolov12"
DATA_YAML = PROJECT_ROOT / "data" / "tianchi_fabric" / "data.yaml"
EXP_DIR = PROJECT_ROOT / "experiments" / "tianchi_yolov12n_baseline"


def check_paths():
    """Verify all required paths exist."""
    assert YOLO_DIR.exists(), f"YOLOv12 directory not found: {YOLO_DIR}"
    assert DATA_YAML.exists(), f"Dataset config not found: {DATA_YAML}"
    print(f"[OK] YOLOv12:     {YOLO_DIR}")
    print(f"[OK] Dataset:     {DATA_YAML}")
    print(f"[OK] Output dir:  {EXP_DIR}")


def main():
    print("=" * 60)
    print("  YOLOv12n Baseline Training — Fabric Defect Detection")
    print("=" * 60)

    check_paths()

    cmd = [
        sys.executable, "-m", "ultralytics", "cfg", "train",
        "model=yolov12n.pt",
        f"data={DATA_YAML.as_posix()}",
        "epochs=100",
        "batch=16",
        "imgsz=640",
        "device=0",
        "workers=4",
        "optimizer=auto",
        f"project={EXP_DIR.parent.as_posix()}",
        "name=tianchi_yolov12n_baseline",
        "exist_ok=True",
        "patience=20",
    ]

    print(f"\nRunning command:")
    print("  " + " ".join(cmd))
    print()

    # Run from yolov12/ directory
    result = subprocess.run(cmd, cwd=str(YOLO_DIR))

    if result.returncode == 0:
        print(f"\nTraining completed successfully!")
        print(f"Results saved to: {EXP_DIR}")
    else:
        print(f"\nTraining failed with exit code {result.returncode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
