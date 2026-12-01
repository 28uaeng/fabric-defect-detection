"""Multi-channel GAN image denoising model.

Generator:   U-Net (enc -> 9xResBlock -> dec, skip connections)
Discriminator: PatchGAN (70x70 receptive field)
Loss: L_total = 100*L_MSE + 10*L_perceptual + 1*L_adv
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Tuple


class ResidualBlock(nn.Module):
    """Conv -> BN -> ReLU -> Conv -> BN + skip."""
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
    def forward(self, x):
        return F.relu(x + self.block(x))


class UNetGenerator(nn.Module):
    """U-Net single-channel generator (encoder -> resblock -> decoder)."""
    def __init__(self, in_channels=1, out_channels=1, num_res_blocks=9):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.bottleneck = nn.Sequential(*[ResidualBlock(256) for _ in range(num_res_blocks)])
        self.dec1 = nn.Sequential(nn.Conv2d(256+128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.dec2 = nn.Sequential(nn.Conv2d(128+64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.dec3 = nn.Sequential(nn.Conv2d(64+in_channels, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.out = nn.Sequential(nn.Conv2d(32, out_channels, 7, padding=3), nn.Tanh())
    def _bottleneck_forward(self, x):
        return self.bottleneck(x)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = torch.utils.checkpoint.checkpoint(self._bottleneck_forward, e3, use_reentrant=False)
        u1 = F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([u1, e2], dim=1))
        u2 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([u2, e1], dim=1))
        u3 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        d3 = self.dec3(torch.cat([u3, x], dim=1))
        return self.out(d3)


class PatchGANDiscriminator(nn.Module):
    """PatchGAN discriminator with optional spectral normalization.
    Output: NxN patch probability map."""
    def __init__(self, in_channels=1, use_sn=False):
        super().__init__()
        def _conv(c_in, c_out, k, s=1, p=0, bias=False, sn=False):
            c = nn.Conv2d(c_in, c_out, k, stride=s, padding=p, bias=bias)
            return nn.utils.spectral_norm(c) if sn else c
        self.layers = nn.Sequential(
            _conv(in_channels, 64, 4, s=2, p=1, sn=use_sn), nn.LeakyReLU(0.2, inplace=True),
            _conv(64, 128, 4, s=2, p=1, sn=use_sn), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            _conv(128, 256, 4, s=2, p=1, sn=use_sn), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            _conv(256, 512, 4, s=1, p=1, sn=use_sn), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),
            _conv(512, 1, 4, s=1, p=1),
        )
    def forward(self, x):
        return self.layers(x)


class MultiChannelGAN(nn.Module):
    """Process R/G/B channels independently through three generators."""
    def __init__(self, in_channels=1, out_channels=1, num_res_blocks=9, shared_weights=False):
        super().__init__()
        if shared_weights:
            gen = UNetGenerator(in_channels, out_channels, num_res_blocks)
            self.generators = nn.ModuleList([gen, gen, gen])
        else:
            self.generators = nn.ModuleList([UNetGenerator(in_channels, out_channels, num_res_blocks) for _ in range(3)])
    def forward(self, r, g, b):
        return (self.generators[0](r), self.generators[1](g), self.generators[2](b))
    def denoise(self, rgb):
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        rh, gh, bh = self.forward(r, g, b)
        return torch.cat([rh, gh, bh], dim=1)


class PerceptualLoss(nn.Module):
    """VGG-19 perceptual (content) loss."""
    def __init__(self, layer=35):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        for p in vgg.parameters():
            p.requires_grad = False
        self.features = vgg[:layer].eval()
    def forward(self, inp, target):
        mean = torch.tensor([0.485, 0.456, 0.406], device=inp.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=inp.device).view(1, 3, 1, 1)
        if inp.size(1) == 1:
            inp, target = inp.repeat(1, 3, 1, 1), target.repeat(1, 3, 1, 1)
        norm = lambda t: ((t + 1) / 2 - mean) / std
        return F.mse_loss(self.features(norm(inp)), self.features(norm(target)))


class GANLoss(nn.Module):
    """Standard GAN loss (BCEWithLogits or LSGAN) with optional label smoothing."""
    def __init__(self, mode='vanilla', label_smoothing=0.0):
        super().__init__()
        self.mode = mode
        self.label_smoothing = label_smoothing
    def forward(self, pred, target_is_real):
        target = torch.ones_like(pred) * (1 - self.label_smoothing) if target_is_real else torch.zeros_like(pred)
        if self.mode == 'vanilla':
            return F.binary_cross_entropy_with_logits(pred, target)
        elif self.mode == 'lsgan':
            return F.mse_loss(pred, target)
        raise ValueError('Unknown GAN mode: %s' % self.mode)


class CompositeLoss(nn.Module):
    """L_total = 100*L_MSE + 10*L_perceptual + 1*L_adv"""
    def __init__(self, lambda_mse=100.0, lambda_perc=10.0, lambda_adv=1.0):
        super().__init__()
        self.lambda_mse = lambda_mse
        self.lambda_perceptual = lambda_perc
        self.lambda_adv = lambda_adv
        self.mse_loss = nn.MSELoss()
        self.perceptual_loss = PerceptualLoss()
        self.gan_loss = GANLoss(mode='vanilla')
    def forward(self, denoised, clean, d_pred_fake=None):
        losses = {
            'mse': self.mse_loss(denoised, clean),
            'perceptual': self.perceptual_loss(denoised, clean),
        }
        if d_pred_fake is not None:
            losses['adversarial'] = self.gan_loss(d_pred_fake, True)
        else:
            losses['adversarial'] = torch.tensor(0.0, device=denoised.device)
        losses['total'] = self.lambda_mse * losses['mse'] + self.lambda_perceptual * losses['perceptual'] + self.lambda_adv * losses['adversarial']
        return losses
