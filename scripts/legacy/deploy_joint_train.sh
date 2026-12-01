#!/bin/bash
# ============================================================
# One-click: Environment Setup + Joint GAN-YOLO Training
# Upload to AutoDL and run: bash scripts/deploy_joint_train.sh
# LEGACY: 该脚本面向已删除的 fabric-v8 实验，当前重跑请使用 scripts/run_all_tianchi.sh。
# ============================================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

echo "=========================================="
echo "  Fabric Defect Detection - Training"
echo "  Project: $PROJECT_DIR"
echo "=========================================="

# ============================================================
# Step 1: Install dependencies
# ============================================================
echo ""
echo "[1/5] Setting up Python environment..."
echo "  (full pip output visible below for debugging)"
echo ""

# Fix NumPy 1.x vs 2.x conflict (common on AutoDL)
echo "  -> Downgrading NumPy to v1.x (compatible with PyTorch)..."
pip install "numpy<2.0.0"

# Remove official ultralytics (conflicts with YOLOv12 fork)
echo ""
echo "  -> Removing official ultralytics..."
pip uninstall ultralytics -y 2>/dev/null || true

# Install YOLOv12 custom fork from local source
echo ""
echo "  -> Installing YOLOv12 custom fork..."
cd yolov12
pip install -e . --no-deps
cd "$PROJECT_DIR"

# Install YOLOv12 pinned dependencies individually (skip torch to avoid conflicts)
echo ""
echo "  -> Installing YOLOv12 dependencies..."
cd yolov12
grep -v "^torch\|^torchvision\|^flash_attn\|^numpy" requirements.txt > /tmp/yolo_reqs.txt
pip install -r /tmp/yolo_reqs.txt
cd "$PROJECT_DIR"

# Install project-level dependencies
echo ""
echo "  -> Installing project-level dependencies..."
pip install -r requirements.txt

# Additional safety: ensure key packages are present
echo ""
echo "  -> Verifying key packages..."
pip install huggingface_hub opencv-python scikit-learn scikit-image tensorboard

echo ""
echo "  -> Setup complete"

# ============================================================
# Step 2: Verify environment
# ============================================================
echo ""
echo "[2/5] Verifying environment..."
python "$PROJECT_DIR/scripts/check_env.py"

# ============================================================
# Step 3: Write corrected training script
# ============================================================
echo ""
echo "[3/5] Writing train_joint_gan_yolo.py (v2 fix)..."

cat > "$PROJECT_DIR/scripts/train_joint_gan_yolo.py" << 'PYEOF'
import sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ultralytics import YOLO
from src.models.gan_denoising import MultiChannelGAN

gen = None
noise_std = 0.05

def on_start(trainer):
    global gen, noise_std
    trainer.model.gen = gen
    trainer.model.gen.train()
    trainer.model.denoise_noise_std = noise_std
    gan_lr = trainer.args.lr0 * 0.1
    trainer.optimizer.add_param_group({"params": gen.parameters(), "lr": gan_lr})
    trainer.optimizer.param_groups[-1]["initial_lr"] = gan_lr
    orig_fwd = trainer.model.forward
    def gan_fwd(x, *a, **kw):
        is_dict = isinstance(x, dict)
        img = x["img"] if is_dict else x
        if trainer.model.gen.training and trainer.model.denoise_noise_std > 0:
            img = (img + torch.randn_like(img) * trainer.model.denoise_noise_std).clamp(0, 1)
        xg = img * 2 - 1
        dr = trainer.model.gen.generators[0](xg[:, 0:1])
dg = trainer.model.gen.generators[1](xg[:, 1:2])
db = trainer.model.gen.generators[2](xg[:, 2:3])
        denoised = (torch.cat([dr, dg, db], dim=1) + 1) / 2
        if is_dict:
            x["img"] = denoised
            return orig_fwd(x, *a, **kw)
        return orig_fwd(denoised, *a, **kw)
    trainer.model.forward = gan_fwd
    print(f"[Joint GAN-YOLO] GAN injected. noise_std={noise_std}, "
          f"GAN params={sum(p.numel() for p in gen.parameters()):,}, GAN lr={gan_lr:.6f}")

def main(args):
    global gen, noise_std
    noise_std = args.noise_intensity
    device = f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu"
    print(f"[Joint GAN-YOLO] Device: {device}")

    gen = MultiChannelGAN(in_channels=1, out_channels=1, num_res_blocks=9, shared_weights=False)
    sd = torch.load(args.gan_weights, map_location="cpu")
    if isinstance(sd, dict) and "generator" in sd:
        gen.load_state_dict(sd["generator"])
        print(f"[Joint GAN-YOLO] GAN loaded from checkpoint (epoch {sd.get('epoch', '?')})")
    else:
        gen.load_state_dict(sd)
        print("[Joint GAN-YOLO] GAN loaded from state_dict")
    gen = gen.to(device)

    model = YOLO(args.yolo_weights)
    print(f"[Joint GAN-YOLO] YOLO loaded from: {args.yolo_weights}")
    model.add_callback("on_train_start", on_start)

    model.train(
        data=str(ROOT / args.data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        device=args.device, lr0=args.lr, project=str(ROOT / "experiments"),
        name=args.output_name, exist_ok=True, patience=0, close_mosaic=0, save=True, plots=True,
    )
    exp_dir = ROOT / "experiments" / args.output_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save(gen.state_dict(), exp_dir / "gan_generator.pt")
    print(f"[Joint GAN-YOLO] Done! GAN saved: {exp_dir / 'gan_generator.pt'}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--yolo_weights", default="experiments/yolov12n_baseline/weights/best.pt")
    p.add_argument("--gan_weights", default="experiments/gan_denoising_v1/weights/best_gen.pt")
    p.add_argument("--data", default="data/fabric-v8/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--noise_intensity", type=float, default=0.05)
    p.add_argument("--output_name", default="joint_gan_yolo_v2")
    args = p.parse_args()
    main(args)
PYEOF

echo "  -> Written ($(wc -l < "$PROJECT_DIR/scripts/train_joint_gan_yolo.py") lines)"
chmod +x "$PROJECT_DIR/scripts/train_joint_gan_yolo.py"

# ============================================================
# Step 4: Verify syntax
# ============================================================
echo ""
echo "[4/5] Verifying Python syntax..."
python -m py_compile "$PROJECT_DIR/scripts/train_joint_gan_yolo.py"
echo "  -> Syntax OK"

# ============================================================
# Check pretrained weights
# ============================================================
YOLO_WG="$PROJECT_DIR/experiments/yolov12n_baseline/weights/best.pt"
GAN_WG="$PROJECT_DIR/experiments/gan_denoising_v1/weights/best_gen.pt"

echo ""
echo "  Checking pretrained weights..."
for f in "$YOLO_WG" "$GAN_WG"; do
    if [ -f "$f" ]; then
        echo "    [OK] $(basename $(dirname $(dirname $f)))/$(basename $(dirname $f))/$(basename $f) ($(du -h "$f" | cut -f1))"
    else
        echo "    [MISSING] $f - upload your weight files first!"
        exit 1
    fi
done

# ============================================================
# Step 5: Run training
# ============================================================
echo ""
echo "[5/5] Starting joint GAN + YOLOv12n training..."
echo "  Output: experiments/joint_gan_yolo_v2/"
echo "  Config: epochs=50 batch=16 noise=0.05 patience=0"
echo ""
echo "=========================================="
echo "  Training log below (~30 min on RTX 4090)"
echo "=========================================="
echo ""

exec python "$PROJECT_DIR/scripts/train_joint_gan_yolo.py"
