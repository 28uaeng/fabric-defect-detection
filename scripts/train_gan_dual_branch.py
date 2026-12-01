"""GAN to DualBranchFusion to YOLOv12n pipeline training.

Architecture:
  Input (640x640)
    -> Gaussian noise (training only)
    -> GAN denoising (resize 256 -> MultiChannelGAN -> upsample to 640)
    -> DualBranchFusion (ResNet18 local features + OrthogonalFusion)
    -> YOLOv12n detection

Gradients NOT detached; end-to-end fine-tuning of GAN + CNN.

Example A (Tier 1+2): GAN + Dual-Branch (ImageNet CNN init)
  python scripts/train_gan_dual_branch.py --output_name tianchi_gan_dual_branch_v1

Example B (Tier 1+2+3): GAN + Dual-Branch (contrastive CNN init)
  python scripts/train_gan_dual_branch.py --contrast_weights experiments/tianchi_contrastive_v1/encoder_q.pt --output_name tianchi_gan_dual_branch_contrast_v1

Baselines:
  tianchi_dual_branch_v1          - Tier 2 only, no GAN
  tianchi_dual_branch_contrast_v1 - Tier 2+3, no GAN
"""
import sys
import torch
import torch.nn.functional as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.models.gan_denoising import MultiChannelGAN
from src.models.dual_branch import DualBranchFusion

gen = None
fusion_module = None
noise_std = 0.05
gan_input_size = 256


def on_train_start(trainer):
    global gen, fusion_module, noise_std, gan_input_size

    trainer.model.gen = gen
    trainer.model.fusion = fusion_module
    trainer.model.gen.train()
    trainer.model.fusion.train()
    trainer.model.denoise_noise_std = noise_std
    trainer.model.gan_input_size = gan_input_size

    gan_lr = trainer.args.lr0 * 0.05
    trainer.optimizer.add_param_group({
        "params": gen.parameters(),
        "lr": gan_lr,
    })
    trainer.optimizer.param_groups[-1]["initial_lr"] = gan_lr

    cnn_lr = trainer.args.lr0 * 0.1
    trainer.optimizer.add_param_group({
        "params": fusion_module.parameters(),
        "lr": cnn_lr,
    })
    trainer.optimizer.param_groups[-1]["initial_lr"] = cnn_lr

    orig_fwd = trainer.model.forward

    def combined_fwd(x, *a, **kw):
        is_dict = isinstance(x, dict)
        img = x["img"] if is_dict else x
        orig_dtype = img.dtype

        if torch.is_grad_enabled() and trainer.model.denoise_noise_std > 0:
            noise = torch.randn_like(img) * trainer.model.denoise_noise_std
            img_noisy = (img + noise).clamp(0, 1)
        else:
            img_noisy = img

        _, _, h, w = img_noisy.shape
        need_resize = (h != gan_input_size or w != gan_input_size)
        if need_resize:
            img_small = F.interpolate(
                img_noisy, size=(gan_input_size, gan_input_size),
                mode="bilinear", align_corners=False)
        else:
            img_small = img_noisy

        xg = img_small * 2 - 1
        dr = trainer.model.gen.generators[0](xg[:, 0:1])
        dg = trainer.model.gen.generators[1](xg[:, 1:2])
        db = trainer.model.gen.generators[2](xg[:, 2:3])
        denoised_small = torch.cat([dr, dg, db], dim=1)

        if torch.isnan(denoised_small).any() or torch.isinf(denoised_small).any():
            print("[WARNING] GAN NaN/Inf, fallback to input")
            denoised_small = xg

        denoised_small = ((denoised_small + 1) / 2).clamp(0, 1).to(dtype=orig_dtype)

        if need_resize:
            denoised = F.interpolate(
                denoised_small, size=(h, w),
                mode="bilinear", align_corners=False)
        else:
            denoised = denoised_small

        del img_small, xg, dr, dg, db, denoised_small, img_noisy

        enhanced = trainer.model.fusion(denoised)

        if is_dict:
            x["img"] = enhanced
            return orig_fwd(x, *a, **kw)
        else:
            return orig_fwd(enhanced, *a, **kw)

    trainer.model.forward = combined_fwd

    gan_params = sum(p.numel() for p in gen.parameters())
    cnn_params = sum(p.numel() for p in fusion_module.parameters())
    cnn_trainable = sum(p.numel() for p in fusion_module.parameters() if p.requires_grad)
    print(f"[GAN+Dual-Branch] GAN->DualBranch->YOLO injected")
    print(f"  GAN params: {gan_params:,} ({gan_params/1e6:.1f}M), lr={gan_lr:.6f}")
    print(f"  CNN params: {cnn_params:,} ({cnn_params/1e6:.1f}M), trainable: {cnn_trainable:,}, lr={cnn_lr:.6f}")
    print(f"  Noise std: {noise_std}, GAN input: {gan_input_size}x{gan_input_size}")


def main(args):
    global gen, fusion_module, noise_std, gan_input_size

    noise_std = args.noise_intensity
    gan_input_size = args.gan_input_size
    device = f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu"
    print(f"[GAN+Dual-Branch] Device: {device}")

    gen = MultiChannelGAN(in_channels=1, out_channels=1,
                          num_res_blocks=9, shared_weights=False)
    sd = torch.load(args.gan_weights, map_location="cpu")
    if isinstance(sd, dict) and "generator" in sd:
        gen.load_state_dict(sd["generator"])
        print(f"[GAN+Dual-Branch] GAN loaded (epoch {sd.get('epoch', '?')})")
    else:
        gen.load_state_dict(sd)
        print("[GAN+Dual-Branch] GAN loaded from state_dict")
    gen = gen.to(device)

    fusion_module = DualBranchFusion(pretrained_cnn=(args.contrast_weights is None))
    if args.contrast_weights:
        sd_contrast = torch.load(args.contrast_weights, map_location="cpu")
        local_sd = fusion_module.local_branch.state_dict()
        mapping = {}
        for k, v in sd_contrast.items():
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
        print(f"[GAN+Dual-Branch] Contrastive weights loaded: {args.contrast_weights}")
    else:
        print("[GAN+Dual-Branch] ImageNet-pretrained CNN (no contrastive)")

    fusion_module = fusion_module.to(device)

    model = YOLO(args.yolo_weights)
    print(f"[GAN+Dual-Branch] YOLO loaded from: {args.yolo_weights}")

    model.add_callback("on_train_start", on_train_start)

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
    torch.save(gen.state_dict(), exp_dir / "gan_generator.pt")
    torch.save(fusion_module.state_dict(), exp_dir / "dual_branch_fusion.pt")
    print(f"[GAN+Dual-Branch] Done! GAN saved: {exp_dir / 'gan_generator.pt'}")
    print(f"[GAN+Dual-Branch] Done! Fusion saved: {exp_dir / 'dual_branch_fusion.pt'}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="GAN + Dual-Branch + YOLOv12n Training")
    p.add_argument("--yolo_weights",
                   default="experiments/tianchi_yolov12n_baseline/weights/best.pt")
    p.add_argument("--gan_weights",
                   default="experiments/tianchi_gan_v1/weights/best_gen.pt")
    p.add_argument("--contrast_weights", default=None,
                   help="Path to contrastive encoder_q.pt (Tier 3 init)")
    p.add_argument("--data", default="data/tianchi_fabric/data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--noise_intensity", type=float, default=0.05)
    p.add_argument("--gan_input_size", type=int, default=256)
    p.add_argument("--output_name", default="tianchi_gan_dual_branch_v1")
    args = p.parse_args()
    main(args)
