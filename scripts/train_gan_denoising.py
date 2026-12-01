"""
Training script for Multi-channel GAN Denoising

Usage:
    python scripts/train_gan_denoising.py

Trains the denoising GAN on the Tianchi fabric dataset with synthetic noise.
"""
import os, sys, argparse, yaml, time, random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.gan_denoising import (
    MultiChannelGAN, PatchGANDiscriminator, CompositeLoss,
)
from src.models.gan_denoising.model import GANLoss
from src.utils.helpers import set_seed, get_experiment_dir


# ──────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────

class FabricDenoiseDataset(Dataset):
    """Load fabric images and create noisy/clean pairs."""

    def __init__(self, root, split='train', img_size=256, noise_intensity=0.1):
        self.img_dir = Path(root) / split / 'images'
        self.img_size = img_size
        self.noise_intensity = noise_intensity
        self.paths = sorted(list(self.img_dir.glob('*.jpg')) + list(self.img_dir.glob('*.png')))
        self.to_tensor = transforms.ToTensor()
        print(f'  [{split}] {len(self.paths)} images from {self.img_dir}')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.paths[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.astype(np.float32) / 127.5 - 1.0          # [0,255] -> [-1, 1]

        # Add Gaussian noise
        noise = np.random.normal(0, self.noise_intensity, img.shape).astype(np.float32)
        noisy = np.clip(img + noise, -1.0, 1.0)

        # To tensor: (H,W,3) -> (3,H,W)
        clean = torch.from_numpy(img.transpose(2, 0, 1)).float()
        noisy = torch.from_numpy(noisy.transpose(2, 0, 1)).float()
        return noisy, clean


# ──────────────────────────────────────────────
#  Training helpers
# ──────────────────────────────────────────────

def compute_psnr(img1, img2):
    """PSNR between two tensors in [-1, 1]."""
    mse = torch.mean((img1.cpu() - img2.cpu()) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(2.0 / torch.sqrt(mse)).item()


def save_sample(generator, noisy, clean, path):
    """Save a grid of noisy -> denoised -> clean for visual comparison."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    device = next(generator.parameters()).device
    noisy = noisy.to(device)
    clean = clean.to(device)
    denoised_rgb = generator.denoise(noisy.unsqueeze(0))
    denoised = denoised_rgb.squeeze(0).detach().cpu()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ['Noisy Input', 'Denoised Output', 'Clean Target']
    imgs = [noisy, denoised, clean]
    for ax, title, img in zip(axes, titles, imgs):
        img_np = img.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np + 1) / 2                      # [-1,1] -> [0,1]
        img_np = np.clip(img_np, 0, 1)
        ax.imshow(img_np)
        ax.set_title(f'{title}\nPSNR: {compute_psnr(img, clean):.2f}')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


# ──────────────────────────────────────────────
#  Main training function
# ──────────────────────────────────────────────

def train(args):
    set_seed(args.seed)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() and args.device >= 0 else 'cpu')
    print(f'Using device: {device}')

    # Data
    data_root = ROOT / args.data_root
    print('Loading datasets...')
    train_dataset = FabricDenoiseDataset(data_root, 'train', args.image_size, args.noise_intensity)
    val_dataset   = FabricDenoiseDataset(data_root, 'valid', args.image_size, args.noise_intensity)

    train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_dataset, args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Models
    print('Building models...')
    generator = MultiChannelGAN(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        num_res_blocks=args.num_res_blocks,
        shared_weights=args.shared_weights,
    ).to(device)

    discriminator = PatchGANDiscriminator(in_channels=3).to(device)   # full RGB

    # Losses
    composite_loss = CompositeLoss(
        lambda_mse=args.lambda_mse,
        lambda_perc=args.lambda_perceptual,
        lambda_adv=args.lambda_adv,
    ).to(device)
    d_loss_fn = GANLoss(mode='vanilla')

    # Optimizers
    opt_g = optim.Adam(generator.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    opt_d = optim.Adam(discriminator.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    # Output
    exp_dir = ROOT / args.output_dir
    exp_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = exp_dir / 'weights'
    weights_dir.mkdir(exist_ok=True)
    samples_dir = exp_dir / 'samples'
    samples_dir.mkdir(exist_ok=True)

    # Save config
    with open(exp_dir / 'config.yaml', 'w') as f:
        yaml.dump(vars(args), f)

    # Training loop
    print(f'\\nStarting training for {args.epochs} epochs...')
    print(f'  Output: {exp_dir}')
    best_psnr = 0.0

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        epoch_stats = {'g_total': [], 'g_mse': [], 'g_perc': [], 'g_adv': [], 'd_real': [], 'd_fake': []}

        for batch_idx, (noisy, clean) in enumerate(train_loader):
            noisy, clean = noisy.to(device), clean.to(device)
            bs = noisy.size(0)

            # ── Train Discriminator ──
            opt_d.zero_grad()
            with torch.no_grad():
                r_ch, g_ch, b_ch = noisy[:, 0:1], noisy[:, 1:2], noisy[:, 2:3]
                fake_r, fake_g, fake_b = generator(r_ch, g_ch, b_ch)
                fake_rgb = torch.cat([fake_r, fake_g, fake_b], dim=1).detach()

            pred_real = discriminator(clean)
            d_real_loss = d_loss_fn(pred_real, target_is_real=True)

            pred_fake = discriminator(fake_rgb)
            d_fake_loss = d_loss_fn(pred_fake, target_is_real=False)

            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_loss.backward()
            opt_d.step()

            # ── Train Generator ──
            opt_g.zero_grad()
            r_ch, g_ch, b_ch = noisy[:, 0:1], noisy[:, 1:2], noisy[:, 2:3]
            fake_r, fake_g, fake_b = generator(r_ch, g_ch, b_ch)
            fake_rgb = torch.cat([fake_r, fake_g, fake_b], dim=1)

            pred_fake_for_g = discriminator(fake_rgb)
            g_losses = composite_loss(fake_rgb, clean, d_pred_fake=pred_fake_for_g)

            g_losses['total'].backward()
            opt_g.step()

            # Logging
            epoch_stats['g_total'].append(g_losses['total'].item())
            epoch_stats['g_mse'].append(g_losses['mse'].item())
            epoch_stats['g_perc'].append(g_losses['perceptual'].item())
            epoch_stats['g_adv'].append(g_losses['adversarial'].item())
            epoch_stats['d_real'].append(d_real_loss.item())
            epoch_stats['d_fake'].append(d_fake_loss.item())

        # ── Validation ──
        if epoch % args.val_interval == 0 or epoch == 1:
            generator.eval()
            val_psnrs = []
            with torch.no_grad():
                for noisy, clean in val_loader:
                    noisy, clean = noisy.to(device), clean.to(device)
                    denoised = generator.denoise(noisy)
                    psnr = compute_psnr(denoised, clean)
                    val_psnrs.append(psnr)
            avg_psnr = np.mean(val_psnrs)

            # Save sample images
            if epoch % (args.val_interval * 2) == 0 or epoch == 1:
                noisy_sample, clean_sample = next(iter(val_loader))
                save_sample(generator, noisy_sample[0], clean_sample[0],
                          samples_dir / f'epoch_{epoch:04d}.png')

        # ── Print stats ──
        avg_g_total = np.mean(epoch_stats['g_total'])
        avg_g_mse   = np.mean(epoch_stats['g_mse'])
        avg_g_perc  = np.mean(epoch_stats['g_perc'])
        avg_g_adv   = np.mean(epoch_stats['g_adv'])
        avg_d_real  = np.mean(epoch_stats['d_real'])
        avg_d_fake  = np.mean(epoch_stats['d_fake'])

        log = (f'Epoch {epoch:3d}/{args.epochs} | '
               f'G: {avg_g_total:.3f} (MSE:{avg_g_mse:.3f} P:{avg_g_perc:.3f} A:{avg_g_adv:.3f}) | '
               f'D: real:{avg_d_real:.3f} fake:{avg_d_fake:.3f}')
        if epoch % args.val_interval == 0 or epoch == 1:
            log += f' | PSNR: {avg_psnr:.2f}'
        print(log)

        # ── Save checkpoint ──
        if epoch % args.save_interval == 0:
            ckpt = {
                'epoch': epoch,
                'generator': generator.state_dict(),
                'discriminator': discriminator.state_dict(),
                'opt_g': opt_g.state_dict(),
                'opt_d': opt_d.state_dict(),
                'psnr': avg_psnr if 'avg_psnr' in dir() else 0.0,
            }
            torch.save(ckpt, weights_dir / f'epoch_{epoch:04d}.pt')

        if 'avg_psnr' in dir() and avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save(generator.state_dict(), weights_dir / 'best_gen.pt')
            torch.save(discriminator.state_dict(), weights_dir / 'best_disc.pt')

    print(f'\nTraining complete! Best PSNR: {best_psnr:.2f}')
    print(f'Results saved to: {exp_dir}')


# ──────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multi-channel GAN Denoising')
    parser.add_argument('--config', type=str, default=ROOT / 'src' / 'configs' / 'gan_denoising_tianchi.yaml',
                       help='Path to config YAML')
    parser.add_argument('--device', type=int, default=0, help='GPU device (-1 for CPU)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--epochs', type=int, default=None, help='Override epochs from config')

    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg.items():
        if not hasattr(args, k) or getattr(args, k) is None:
            setattr(args, k, v)

    # Convert relative paths to absolute
    if not Path(args.data_root).is_absolute():
        args.data_root = str(ROOT / args.data_root)
    if not Path(args.output_dir).is_absolute():
        args.output_dir = str(ROOT / args.output_dir)

    train(args)
