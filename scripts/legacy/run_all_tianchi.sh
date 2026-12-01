#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PROJ="$ROOT/experiments"
LOG_DIR="$ROOT/logs"
mkdir -p "$PROJ" "$LOG_DIR"

run_experiment() {
  local name="$1"
  shift
  echo "----------------------------------------"
  echo "[RUN] $name"
  echo "----------------------------------------"
  "$@" 2>&1 | tee "$LOG_DIR/${name}.log"
}

# A1: baseline
if [ -f "$PROJ/tianchi_yolov12n_baseline/weights/best.pt" ]; then
  echo "[SKIP] A1 already exists"
else
  run_experiment A1_tianchi_yolov12n_baseline \
    yolo detect train \
      model=yolov12n.pt \
      data=data/tianchi_fabric/data.yaml \
      epochs=100 batch=32 imgsz=640 \
      project="$PROJ" name=tianchi_yolov12n_baseline \
      device=0 workers=8 exist_ok=True
fi

# B1: GAN denoising
if [ -f "$PROJ/tianchi_gan_v1/weights/best_gen.pt" ]; then
  echo "[SKIP] B1 already exists"
else
  run_experiment B1_tianchi_gan_v1 \
    python scripts/train_gan_denoising.py \
      --config src/configs/gan_denoising_tianchi.yaml
fi

# B2: dual branch
if [ -f "$PROJ/tianchi_dual_branch_v1/weights/best.pt" ]; then
  echo "[SKIP] B2 already exists"
else
  run_experiment B2_tianchi_dual_branch_v1 \
    python scripts/train_dual_branch.py \
      --yolo_weights experiments/tianchi_yolov12n_baseline/weights/best.pt \
      --data data/tianchi_fabric/data.yaml \
      --epochs 100 --batch 32 \
      --output_name tianchi_dual_branch_v1
fi

# B3: contrastive pretraining
if [ -f "$PROJ/tianchi_contrastive_v1/encoder_q.pt" ]; then
  echo "[SKIP] B3 already exists"
else
  run_experiment B3_tianchi_contrastive_v1 \
    python scripts/train_contrastive.py \
      --data_root data/tianchi_fabric/train/images \
      --epochs 200 --batch 128 \
      --output_name tianchi_contrastive_v1
fi

# A2: improved baseline
if [ -f "$PROJ/tianchi_yolov12n_improved/weights/best.pt" ]; then
  echo "[SKIP] A2 already exists"
else
  run_experiment A2_tianchi_yolov12n_improved \
    yolo detect train \
      model=experiments/tianchi_yolov12n_baseline/weights/best.pt \
      data=data/tianchi_fabric/data.yaml \
      epochs=200 batch=32 imgsz=640 \
      mosaic=1.0 mixup=0.2 auto_augment=randaugment \
      project="$PROJ" name=tianchi_yolov12n_improved \
      device=0 workers=8 exist_ok=True
fi

# C1: dual branch + contrastive
if [ -f "$PROJ/tianchi_dual_branch_contrast_v1/weights/best.pt" ]; then
  echo "[SKIP] C1 already exists"
else
  run_experiment C1_tianchi_dual_branch_contrast_v1 \
    python scripts/train_dual_branch.py \
      --yolo_weights experiments/tianchi_yolov12n_baseline/weights/best.pt \
      --contrast_weights experiments/tianchi_contrastive_v1/encoder_q.pt \
      --data data/tianchi_fabric/data.yaml \
      --epochs 100 --batch 32 \
      --output_name tianchi_dual_branch_contrast_v1
fi

# C2: GAN + dual branch
if [ -f "$PROJ/tianchi_gan_dual_branch_v1/weights/best.pt" ]; then
  echo "[SKIP] C2 already exists"
else
  run_experiment C2_tianchi_gan_dual_branch_v1 \
    python scripts/train_gan_dual_branch.py \
      --yolo_weights experiments/tianchi_yolov12n_baseline/weights/best.pt \
      --gan_weights experiments/tianchi_gan_v1/weights/best_gen.pt \
      --data data/tianchi_fabric/data.yaml \
      --epochs 100 --batch 32 \
      --output_name tianchi_gan_dual_branch_v1
fi

# C3: full three-tier pipeline
if [ -f "$PROJ/tianchi_three_tier_v1/weights/best.pt" ]; then
  echo "[SKIP] C3 already exists"
else
  run_experiment C3_tianchi_three_tier_v1 \
    python scripts/train_gan_dual_branch.py \
      --yolo_weights experiments/tianchi_yolov12n_baseline/weights/best.pt \
      --gan_weights experiments/tianchi_gan_v1/weights/best_gen.pt \
      --contrast_weights experiments/tianchi_contrastive_v1/encoder_q.pt \
      --data data/tianchi_fabric/data.yaml \
      --epochs 100 --batch 32 \
      --output_name tianchi_three_tier_v1
fi

echo "----------------------------------------"
echo "Experiment status"
echo "----------------------------------------"
for exp in \
  tianchi_yolov12n_baseline \
  tianchi_yolov12n_improved \
  tianchi_dual_branch_v1 \
  tianchi_gan_v1 \
  tianchi_contrastive_v1 \
  tianchi_dual_branch_contrast_v1 \
  tianchi_gan_dual_branch_v1 \
  tianchi_three_tier_v1
do
  if [ -f "$PROJ/$exp/weights/best.pt" ] || \
     [ -f "$PROJ/$exp/weights/best_gen.pt" ] || \
     [ -f "$PROJ/$exp/encoder_q.pt" ]; then
    echo "  [DONE] $exp"
  else
    echo "  [MISSING] $exp"
  fi
done
