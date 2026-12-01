"""MoCo-style contrastive learning for fabric defect detection.

Architecture:
  Image x
    |-- Aug1 -> Encoder_q (gradient) -> Projection -> query q
    |-- Aug2 -> Encoder_k (momentum) -> Projection -> key k+
                                                    |
                                            Queue (negatives) -> k-
                                                    |
                                            InfoNCE Loss

Usage:
  moco = MoCo(ResNet18, dim=128, K=4096, m=0.999, T=0.07)
  loss = moco(im_q, im_k)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ProjectionHead(nn.Module):
    """MLP projection head: maps features to contrastive space."""
    def __init__(self, in_dim=512, hidden_dim=2048, out_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
        )

    def forward(self, x):
        return F.normalize(self.mlp(x), dim=1)


class MoCo(nn.Module):
    """MoCo v1/v2-style contrastive learning.

    Args:
        base_encoder: encoder class (e.g., ResNet18)
        dim: feature dimension (default: 128)
        K: queue size (default: 4096)
        m: momentum coefficient (default: 0.999)
        T: temperature (default: 0.07)
    """
    def __init__(self, base_encoder=models.resnet18, dim=128, K=4096, m=0.999, T=0.07):
        super().__init__()
        self.K = K
        self.m = m
        self.T = T

        # Create encoders
        self.encoder_q = base_encoder(num_classes=dim)
        self.encoder_k = base_encoder(num_classes=dim)

        # Replace final layer with projection head
        feat_dim = self.encoder_q.fc.in_features
        self.encoder_q.fc = ProjectionHead(feat_dim, 2048, dim)
        self.encoder_k.fc = ProjectionHead(feat_dim, 2048, dim)

        # Initialize momentum encoder with query encoder weights
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # Create the queue
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        """Momentum update of encoder_k: theta_k = m*theta_k + (1-m)*theta_q."""
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """Update queue with current batch keys."""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        # Replace the keys at ptr (replace full queue when K % batch == 0)
        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

    @torch.no_grad()
    def _batch_shuffle_ddp(self, x):
        """Batch shuffle for contrastive learning."""
        batch_size = x.shape[0]
        idx_shuffle = torch.randperm(batch_size).to(x.device)
        return x[idx_shuffle], idx_shuffle

    def forward(self, im_q, im_k):
        """Compute contrastive loss.

        Args:
            im_q: augmented query images (B, 3, H, W)
            im_k: augmented key images (B, 3, H, W)
        Returns:
            loss: InfoNCE loss
        """
        batch_size = im_q.shape[0]

        # Compute query features
        q = self.encoder_q(im_q)  # (B, dim)
        q = F.normalize(q, dim=1)

        # Compute key features
        with torch.no_grad():
            self._momentum_update()
            k = self.encoder_k(im_k)  # (B, dim)
            k = F.normalize(k, dim=1)

        # InfoNCE loss: log-softmax over positive + queue negatives
        # positive logits: (B, 1)
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # negative logits: (B, K)
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])
        # logits: (B, 1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T

        # Labels: positive is first
        labels = torch.zeros(batch_size, dtype=torch.long, device=q.device)
        loss = F.cross_entropy(logits, labels)

        # Update queue
        self._dequeue_and_enqueue(k)

        return loss

    def get_encoder_state_dict(self):
        """Return encoder_q state dict for transfer to detection model."""
        return self.encoder_q.state_dict()
