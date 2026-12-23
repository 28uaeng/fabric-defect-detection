"""Neck building blocks for directional fabric defect features."""
from __future__ import annotations

import copy
from collections.abc import Iterable

import torch
from torch import nn


class MSPC(nn.Module):
    """Multi-scale strip convolution with a conservative 3x3 identity start.

    The module is initialized from an existing 3x3 convolution: the 3x3 branch
    receives the original weights and normalization statistics, while the
    horizontal and vertical strip branches start at zero.
    """

    def __init__(self, c1: int, c2: int, stride: int = 1, act: bool = True) -> None:
        super().__init__()
        self.conv_3 = nn.Conv2d(
            c1,
            c2,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.conv_h = nn.Conv2d(
            c1,
            c2,
            kernel_size=(1, 3),
            stride=stride,
            padding=(0, 1),
            bias=False,
        )
        self.conv_v = nn.Conv2d(
            c1,
            c2,
            kernel_size=(3, 1),
            stride=stride,
            padding=(1, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    @classmethod
    def from_conv(cls, conv: nn.Module, act: bool = True) -> "MSPC":
        """Build an MSPC block equivalent to an Ultralytics Conv at initialization."""
        source_conv = getattr(conv, "conv", None)
        source_bn = getattr(conv, "bn", None)
        if not isinstance(source_conv, nn.Conv2d):
            raise TypeError("Expected a module with a 2D convolution named 'conv'.")
        if not isinstance(source_bn, nn.BatchNorm2d):
            raise TypeError("Expected a module with batch normalization named 'bn'.")
        if source_conv.kernel_size != (3, 3) or source_conv.groups != 1:
            raise ValueError("MSPC conversion only supports ungrouped 3x3 convolutions.")

        block = cls(
            source_conv.in_channels,
            source_conv.out_channels,
            stride=source_conv.stride[0],
            act=act,
        )
        block.bn.eps = source_bn.eps
        block.bn.momentum = source_bn.momentum
        source_act = getattr(conv, "act", None)
        if isinstance(source_act, nn.Module):
            block.act = copy.deepcopy(source_act)
        with torch.no_grad():
            block.conv_3.weight.copy_(source_conv.weight.detach())
            if source_conv.bias is not None:
                raise ValueError(
                    "Expected bias-free convolution before batch normalization."
                )
            nn.init.zeros_(block.conv_h.weight)
            nn.init.zeros_(block.conv_v.weight)
        block.bn.load_state_dict(source_bn.state_dict())
        return block

    def forward(self, x):
        y = self.conv_3(x) + self.conv_h(x) + self.conv_v(x)
        return self.act(self.bn(y))


def replace_neck_convs(
    model: nn.Module,
    layer_indices: Iterable[int] = (15, 18),
) -> list[dict]:
    """Replace selected neck Conv modules with initialized MSPC blocks."""
    layers = getattr(model, "model", None)
    if layers is None:
        raise TypeError("Model must expose a sequential 'model' attribute.")

    reports = []
    for index in layer_indices:
        old = layers[index]
        old_conv = getattr(old, "conv", None)
        if not isinstance(old_conv, nn.Conv2d):
            raise TypeError(f"Layer {index} is not an Ultralytics Conv module.")

        new = MSPC.from_conv(old)
        new.train(old.training)
        for attribute in ("i", "f", "type"):
            if hasattr(old, attribute):
                setattr(new, attribute, copy.deepcopy(getattr(old, attribute)))
        new.type = type(new).__name__
        new.np = sum(parameter.numel() for parameter in new.parameters())

        old_params = sum(parameter.numel() for parameter in old.parameters())
        layers[index] = new
        reports.append(
            {
                "layer": index,
                "old_module": type(old).__name__,
                "new_module": type(new).__name__,
                "in_channels": old_conv.in_channels,
                "out_channels": old_conv.out_channels,
                "stride": old_conv.stride[0],
                "old_params": old_params,
                "new_params": new.np,
                "branches": ["3x3", "1x3", "3x1"],
            }
        )
    return reports
