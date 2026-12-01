"""MoCo contrastive pretraining for fabric defect images.

Trains a ResNet18 encoder with MoCo contrastive learning on unlabeled
fabric images. The pretrained encoder weights can be transferred to
the dual-branch detection model's LocalBranch.

Usage:
    python scripts/train_contrastive.py
    python scripts/train_dual_branch.py --contrast_weights experiments/tianchi_contrastive_v1/encoder_q.pt
"""
import sys, os, math
import torch
import torch.nn as nn
import torchvision.models as models
from pathlib import Path
from PIL import Image
from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.contrastive import MoCo


class FabricImageDataset(Dataset):
    """Load fabric images for unsupervised contrastive learning.
    Uses only images (no labels needed), applies strong augmentations.
    """
    def __init__(self, root, img_size=224):
        self.paths = sorted(
            list(Path(root).rglob("*.jpg")) + list(Path(root).rglob("*.png"))
        )
        print(f"[Contrastive] Found {len(self.paths)} images in {root}")

        # MoCo-style augmentations (SimCLR-style strong aug)
        self.aug = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.2, 1.0)),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([T.GaussianBlur(23, sigma=(0.1, 2.0))], p=0.5),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        q = self.aug(img)
        k = self.aug(img)
        return q, k

    def __len__(self):
        return len(self.paths)


def train(args):
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu")
    print(f"[Contrastive] Device: {device}")

    # Data
    dataset = FabricImageDataset(args.data_root, args.img_size)
    loader = DataLoader(dataset, args.batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    # Model
    model = MoCo(
        base_encoder=models.resnet18,  # use default resnet18
        dim=args.moco_dim,
        K=args.moco_k,
        m=args.moco_m,
        T=args.moco_t,
    ).to(device)
    print(f"[Contrastive] MoCo: dim={args.moco_dim}, K={args.moco_k}, "
          f"m={args.moco_m}, T={args.moco_t}")

    # Optimizer
    optimizer = torch.optim.SGD(model.encoder_q.parameters(), lr=args.lr,
                                 momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Output dir
    exp_dir = ROOT / "experiments" / args.output_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Train
    print(f"[Contrastive] Training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for i, (im_q, im_k) in enumerate(loader):
            im_q, im_k = im_q.to(device), im_k.to(device)
            loss = model(im_q, im_k)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        lr_now = scheduler.get_last_lr()[0]
        print(f"  Epoch {epoch:3d}/{args.epochs} | loss={avg_loss:.4f} | lr={lr_now:.6f}")

        # Save checkpoint
        if epoch % args.save_interval == 0 or epoch == args.epochs:
            torch.save({
                "epoch": epoch,
                "loss": avg_loss,
                "encoder_q": model.get_encoder_state_dict(),
                "optimizer": optimizer.state_dict(),
            }, exp_dir / f"checkpoint_{epoch:04d}.pt")

    # Save final encoder weights for transfer
    torch.save(model.get_encoder_state_dict(), exp_dir / "encoder_q.pt")
    print(f"[Contrastive] Done! Encoder weights saved: {exp_dir / 'encoder_q.pt'}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="MoCo Contrastive Pretraining")
    p.add_argument("--data_root", default="data/tianchi_fabric/train/images")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--moco_dim", type=int, default=128)
    p.add_argument("--moco_k", type=int, default=4096)
    p.add_argument("--moco_m", type=float, default=0.999)
    p.add_argument("--moco_t", type=float, default=0.07)
    p.add_argument("--save_interval", type=int, default=50)
    p.add_argument("--output_name", default="tianchi_contrastive_v1")
    args = p.parse_args()

    # Convert relative data_root to absolute
    if not Path(args.data_root).is_absolute():
        args.data_root = str(ROOT / args.data_root)

    train(args)
