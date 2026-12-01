"""Dual-branch CNN + YOLOv12n joint training.

Trains a ResNet18 local branch with orthogonal fusion, jointly with YOLOv12n.

Architecture:
  Input → LocalBranch (ResNet18) → local texture features
  Input → OrthogonalFusion(local_feat, input) → enhanced image
  Enhanced → YOLOv12n → detection

Usage on AutoDL:
    cd /root/autodl-tmp/fabric-defect-detection
    python scripts/train_dual_branch.py
"""
import sys, torch, torch.nn.functional as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.models.dual_branch import DualBranchFusion

fusion_module = None


def on_start(trainer):
    """Inject dual-branch fusion into YOLO."""
    global fusion_module

    trainer.model.fusion = fusion_module
    trainer.model.fusion.train()

    cnn_lr = trainer.args.lr0 * 0.1
    trainer.optimizer.add_param_group({
        "params": fusion_module.parameters(),
        "lr": cnn_lr,
    })
    trainer.optimizer.param_groups[-1]["initial_lr"] = cnn_lr

    orig_fwd = trainer.model.forward

    def dual_fwd(x, *a, **kw):
        """CNN enhancement → orthogonal fusion → YOLO."""
        is_dict = isinstance(x, dict)
        img = x["img"] if is_dict else x

        enhanced = trainer.model.fusion(img)

        # Preserve gradients during training, detach during val for plotting
        if is_dict:
            x["img"] = enhanced
            return orig_fwd(x, *a, **kw)
        else:
            return orig_fwd(enhanced, *a, **kw)

    trainer.model.forward = dual_fwd

    n = sum(p.numel() for p in fusion_module.parameters())
    trainable = sum(p.numel() for p in fusion_module.parameters() if p.requires_grad)
    print(f"[Dual-Branch] Fusion injected. "
          f"Params: {n:,} ({n/1e6:.1f}M), trainable: {trainable:,}, "
          f"CNN lr={cnn_lr:.6f}")


def main(args):
    global fusion_module

    device = f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu"
    print(f"[Dual-Branch] Device: {device}")

    # Load dual-branch fusion (ResNet18 + OrthogonalFusion)
    fusion_module = DualBranchFusion(pretrained_cnn=(args.contrast_weights is None))
    if args.contrast_weights:
        sd = torch.load(args.contrast_weights, map_location="cpu")
        local_sd = fusion_module.local_branch.state_dict()
        mapping = {}
        for k, v in sd.items():
            mapped = k
            if k.startswith("conv1."):
                mapped = "stem.0." + k[6:]
            elif k.startswith("bn1."):
                mapped = "stem.1." + k[4:]
            elif k.startswith("fc."):
                continue
            if mapped in local_sd:
                mapping[mapped] = v
        for k, v in mapping.items():
            local_sd[k].copy_(v)
        fusion_module.local_branch.load_state_dict(local_sd, strict=False)
        for name, p in fusion_module.local_branch.named_parameters():
            p.requires_grad = "layer3" in name or "layer4" in name or "agg" in name
        print("[Dual-Branch] Contrastive weights loaded:", args.contrast_weights)

    fusion_module = fusion_module.to(device)
    print(f"[Dual-Branch] Fusion loaded on {next(fusion_module.parameters()).device}")

    # Load YOLO from baseline weights
    model = YOLO(args.yolo_weights)
    print(f"[Dual-Branch] YOLO loaded from: {args.yolo_weights}")

    model.add_callback("on_train_start", on_start)

    model.train(
        data=str(ROOT / args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        lr0=args.lr,
        project=str(ROOT / "experiments"),
        name=args.output_name,
        exist_ok=True,
        patience=0,
        close_mosaic=0,
        save=True,
        plots=True,
    )

    exp_dir = ROOT / "experiments" / args.output_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save(fusion_module.state_dict(), exp_dir / "dual_branch_fusion.pt")
    print(f"[Dual-Branch] Fusion weights saved: {exp_dir / 'dual_branch_fusion.pt'}")
    print("[Dual-Branch] Done!")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Dual-Branch CNN + YOLOv12n Training")
    p.add_argument("--yolo_weights",
                   default="experiments/tianchi_yolov12n_baseline/weights/best.pt")
    p.add_argument("--data", default="data/tianchi_fabric/data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default="32")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--pretrained_cnn", action="store_true", default=True,
                   help="Use ImageNet-pretrained ResNet18")
    p.add_argument("--contrast_weights", default=None,
                   help="Path to contrastive pretrained encoder_q.pt")
    p.add_argument("--output_name", default="tianchi_dual_branch_v1")
    args = p.parse_args()
    main(args)
