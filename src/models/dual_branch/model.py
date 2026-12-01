"""CNN-YOLOv12 dual-branch orthogonal fusion model."""
import torch.nn as nn


class OrthogonalFusion(nn.Module):
    """Feature orthogonal fusion to decorrelate local and global features."""

    def __init__(self, dim=512):
        super().__init__()
        self.dim = dim

    def forward(self, local_feat, global_feat):
        return local_feat + global_feat


class DualBranchModel(nn.Module):
    """CNN branch + YOLOv12 branch with orthogonal fusion."""

    def __init__(self):
        super().__init__()
        self.cnn_branch = None
        self.fusion = OrthogonalFusion()

    def forward(self, x):
        return x
"""CNN-YOLOv12 dual-branch orthogonal fusion model.

Architecture:
  Input → LocalBranch (ResNet18) → local texture features
  Input → OrthogonalFusion(local_feat, input) → enhanced image
  Enhanced → YOLOv12n → detection

The orthogonal projection decorrelates local features from global image content,
ensuring the CNN branch adds complementary information not captured by YOLO.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class LocalBranch(nn.Module):
    """ResNet18-based local texture feature extractor.

    Extracts multi-scale local features and aggregates them into
    a per-pixel enhancement map at input resolution.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        resnet = models.resnet18(weights="DEFAULT" if pretrained else None)

        # Freeze early layers (general features) but keep later layers trainable
        self.stem = nn.Sequential(
            resnet.conv1,   # 3→64, 7x7, stride 2
            resnet.bn1,
            resnet.relu,
            resnet.maxpool, # 64ch, 160x160 at 640 input
        )
        self.layer1 = resnet.layer1  # 64ch, 160x160
        self.layer2 = resnet.layer2  # 128ch, 80x80
        self.layer3 = resnet.layer3  # 256ch, 40x40
        self.layer4 = resnet.layer4  # 512ch, 20x20

        # Feature aggregation head: compress multi-scale features to 3ch enhancement
        self.agg = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1),   # → 3ch output
            nn.Tanh(),             # output in [-1, 1]
        )

    def forward(self, x):
        """Extract local texture enhancement.

        Args:
            x: input image (B, 3, H, W) in [0, 1]
        Returns:
            enhancement map (B, 3, H, W) in [-1, 1]
        """
        # Downsample through ResNet
        f = self.stem(x)     # (B, 64, H/4, W/4)
        f = self.layer1(f)   # (B, 64, H/4, W/4)
        f = self.layer2(f)   # (B, 128, H/8, W/8)
        f = self.layer3(f)   # (B, 256, H/16, W/16)
        f = self.layer4(f)   # (B, 512, H/32, W/32)

        # Aggregate and upsample back to input resolution
        f = self.agg(f)      # (B, 3, H/32, W/32)
        f = F.interpolate(f, size=x.shape[2:], mode="bilinear", align_corners=False)
        return f  # (B, 3, H, W) in [-1, 1]


class OrthogonalFusion(nn.Module):
    """Orthogonal projection via Gram-Schmidt decorrelation.

    Projects local enhancement onto the orthogonal complement of the
    original image, removing redundant components. Then adds it back
    to produce a fused image with ONLY complementary information.
    """
    def __init__(self):
        super().__init__()
        # Learnable channel-wise projection
        self.proj = nn.Conv2d(3, 3, 1, bias=False)

    def forward(self, local_feat, global_feat):
        """Fuse local enhancement with global features (original image).

        Args:
            local_feat: (B, C, H, W) - CNN local enhancement
            global_feat: (B, C, H, W) - original image (global context)
        Returns:
            fused: (B, C, H, W) - original + orthogonal local enhancement
        """
        # Project local features
        l = self.proj(local_feat)

        # Gram-Schmidt orthogonalization
        # l_orth = l - (l·g / ||g||²) * g
        b, c, h, w = l.shape
        l_flat = l.reshape(b, -1)
        g_flat = global_feat.reshape(b, -1)

        dot = (l_flat * g_flat).sum(dim=1, keepdim=True)  # (B, 1)
        g_norm_sq = (g_flat * g_flat).sum(dim=1, keepdim=True).clamp(min=1e-8)
        l_orth_flat = l_flat - (dot / g_norm_sq) * g_flat
        l_orth = l_orth_flat.reshape(b, c, h, w)

        # Fuse: global (original) + orthogonal local
        return global_feat + l_orth


class DualBranchFusion(nn.Module):
    """Complete dual-branch fusion module: LocalBranch + OrthogonalFusion."""
    def __init__(self, pretrained_cnn=True):
        super().__init__()
        self.local_branch = LocalBranch(pretrained=pretrained_cnn)
        self.fusion = OrthogonalFusion()

    def forward(self, x):
        """Enhance input image with complementary local features.

        Args:
            x: input image (B, 3, H, W) in [0, 1]
        Returns:
            enhanced image (B, 3, H, W) in [0, 1]
        """
        # Extract local texture enhancement
        local_enhance = self.local_branch(x)  # [-1, 1]

        # Map input to [-1, 1] for fusion
        x_norm = x * 2 - 1

        # Orthogonal fusion: original + complementary local features
        fused = self.fusion(local_enhance, x_norm)  # [-1, 1]

        # Clamp and map back to [0, 1]
        fused = fused.clamp(-1, 1)
        return (fused + 1) / 2

    def load_pretrained_resnet(self):
        """Load pretrained ResNet18 weights into local branch."""
        pass  # Done in __init__ via weights="DEFAULT"
