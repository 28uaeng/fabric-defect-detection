"""Joint GAN + YOLOv12n training (v3 fix).

Key fixes from v2:
1. GAN input resolution normalization (256x256) avoids OOM and BN mismatch
2. torch.is_grad_enabled() for noise decision (more robust)
3. NaN/Inf guard on GAN output
4. Structured diagnostic logging
"""
import sys
import torch
import torch.nn.functional as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.models.gan_denoising import MultiChannelGAN

gen = None
noise_std = 0.05
gan_input_size = 256
gan_output_clip = 0.02


def on_start(trainer):
    global gen, noise_std, gan_input_size, gan_output_clip

    trainer.model.gen = gen
    trainer.model.gen.train()
    trainer.model.denoise_noise_std = noise_std
    trainer.model.gan_input_size = gan_input_size
    trainer.model.gan_output_clip = gan_output_clip

    gan_lr = trainer.args.lr0 * 0.1
    trainer.optimizer.add_param_group({"params": gen.parameters(), "lr": gan_lr})
    trainer.optimizer.param_groups[-1]["initial_lr"] = gan_lr

    orig_fwd = trainer.model.forward

    def gan_fwd(x, *a, **kw):
        is_dict = isinstance(x, dict)
        img = x["img"] if is_dict else x
        orig_dtype = img.dtype

        if torch.is_grad_enabled() and trainer.model.denoise_noise_std > 0:
            noise = torch.randn_like(img) * trainer.model.denoise_noise_std
            img = (img + noise).clamp(0, 1)

        _, _, h, w = img.shape
        need_resize = (h != gan_input_size or w != gan_input_size)

        if need_resize:
            img_small = F.interpolate(img, size=(gan_input_size, gan_input_size),
                                      mode="bilinear", align_corners=False)
        else:
            img_small = img

        xg = img_small * 2 - 1
        dr = trainer.model.gen.generators[0](xg[:, 0:1])
        dg = trainer.model.gen.generators[1](xg[:, 1:2])
        db = trainer.model.gen.generators[2](xg[:, 2:3])
        denoised_small = torch.cat([dr, dg, db], dim=1)

        denoised_small = torch.where(
            denoised_small.abs() < gan_output_clip, xg, denoised_small)

        if torch.isnan(denoised_small).any() or torch.isinf(denoised_small).any():
            print("[WARNING] GAN NaN/Inf, fallback to input")
            denoised_small = xg

        denoised_small = (denoised_small + 1) / 2
        denoised_small = denoised_small.clamp(0, 1).to(dtype=orig_dtype)

        if need_resize:
            denoised = F.interpolate(denoised_small, size=(h, w),
                                     mode="bilinear", align_corners=False)
        else:
            denoised = denoised_small

        del img_small, xg, dr, dg, db, denoised_small

        if is_dict:
            x["img"] = denoised.detach()
            return orig_fwd(x, *a, **kw)
        else:
            return orig_fwd(denoised, *a, **kw)

    trainer.model.forward = gan_fwd
    save_dir = Path(trainer.save_dir)
    (save_dir / 'weights').mkdir(parents=True, exist_ok=True)
    n = sum(p.numel() for p in gen.parameters())
    print(f"[Joint GAN-YOLO] GAN injected. noise_std={noise_std}, "
          f"GAN params={n:,} ({n/1e6:.1f}M), GAN lr={gan_lr:.6f}, "
          f"input_size={gan_input_size}x{gan_input_size}")


def main(args):
    global gen, noise_std, gan_input_size, gan_output_clip

    noise_std = args.noise_intensity
    gan_input_size = args.gan_input_size
    gan_output_clip = args.gan_output_clip
    device = f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu"
    print(f"[Joint GAN-YOLO] Device: {device}")

    gen = MultiChannelGAN(in_channels=1, out_channels=1,
                          num_res_blocks=9, shared_weights=False)
    sd = torch.load(args.gan_weights, map_location="cpu")
    if isinstance(sd, dict) and "generator" in sd:
        gen.load_state_dict(sd["generator"])
        print(f"[Joint GAN-YOLO] GAN loaded (epoch {sd.get('epoch', '?')})")
    else:
        gen.load_state_dict(sd)
        print("[Joint GAN-YOLO] GAN loaded from state_dict")
    gen = gen.to(device)

    model = YOLO(args.yolo_weights)
    print(f"[Joint GAN-YOLO] YOLO loaded from: {args.yolo_weights}")

    model.add_callback("on_train_start", on_start)
    model.train(
        data=str(ROOT / args.data), epochs=args.epochs, batch=args.batch,
        imgsz=args.imgsz, device=args.device, lr0=args.lr,
        project=str(ROOT / "experiments"), name=args.output_name,
        exist_ok=True, patience=0, close_mosaic=0, save=True, plots=True)

    exp_dir = ROOT / "experiments" / args.output_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save(gen.state_dict(), exp_dir / "gan_generator.pt")
    print(f"[Joint GAN-YOLO] Done! GAN saved: {exp_dir / 'gan_generator.pt'}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Joint GAN + YOLOv12n Training (v3)")
    p.add_argument("--yolo_weights", default="experiments/tianchi_yolov12n_baseline/weights/best.pt")
    p.add_argument("--gan_weights", default="experiments/tianchi_gan_v1/weights/best_gen.pt")
    p.add_argument("--data", default="data/tianchi_fabric/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--noise_intensity", type=float, default=0.05)
    p.add_argument("--gan_input_size", type=int, default=256)
    p.add_argument("--gan_output_clip", type=float, default=0.02)
    p.add_argument("--output_name", default="tianchi_joint_gan_yolo_v3")
    args = p.parse_args()
    main(args)
