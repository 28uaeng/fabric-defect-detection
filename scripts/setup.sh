#!/bin/bash
# ============================================================
# One-shot setup for AutoDL instance
# Usage on new instance:
#   cd ~/autodl-tmp/fabric-defect-detection
#   bash scripts/setup.sh
#   python scripts/run_experiment.py exp001_tianchi_yolov12n_baseline_1280
# ============================================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

echo ""
echo "=========================================="
echo "  Fabric Defect Detection - Setup"
echo "=========================================="
echo ""

echo "[1/6] Removing official ultralytics..."
pip uninstall ultralytics -y 2>/dev/null || true
echo "  OK"

echo "[2/6] Installing YOLOv12 custom fork..."
cd yolov12 && pip install -e . -q && cd "$PROJECT_DIR"
echo "  OK"

echo "[3/6] Installing project dependencies..."
pip install -r requirements.txt -q
pip install huggingface_hub pyyaml timm pycocotools supervision opencv-python -q
echo "  OK"

echo "[4/6] Setting up Arial font..."
mkdir -p ~/.config/yolov12
if wget -q --timeout=5 https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf   -O ~/.config/yolov12/Arial.ttf 2>/dev/null; then
  echo "  Downloaded from GitHub"
else
  FONT=$(find /usr/share/fonts -name "*.ttf" 2>/dev/null | head -1)
  if [ -n "$FONT" ]; then
    cp "$FONT" ~/.config/yolov12/Arial.ttf
    echo "  Used system font: $FONT"
  else
    echo "  No system font found; font check may fail."
  fi
fi

echo "[5/6] Preparing class-aware dataset split..."
if [ ! -f "data/tianchi_fabric/data_v2.yaml" ]; then
  python "$PROJECT_DIR/scripts/split_tianchi_v2.py"
fi
python "$PROJECT_DIR/scripts/check_data.py"

echo "[6/6] Verifying environment..."
python "$PROJECT_DIR/scripts/check_env.py"

echo ""
echo "=========================================="
echo "  Setup complete!"
echo "  Next: python scripts/run_experiment.py exp001_tianchi_yolov12n_baseline_1280"
echo "=========================================="
