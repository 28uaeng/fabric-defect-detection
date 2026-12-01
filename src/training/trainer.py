"""Unified PyTorch training loop with checkpointing."""
import torch
from pathlib import Path


class Trainer:
    """Generic PyTorch trainer with checkpoint and logging support."""

    def __init__(self, model, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(device)
        self.device = device

    def save_checkpoint(self, path, epoch, optimizer, metrics):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": metrics,
            },
            path,
        )
