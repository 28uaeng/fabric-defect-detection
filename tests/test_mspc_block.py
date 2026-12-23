import sys
import unittest
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fabric_models.blocks import MSPC, replace_neck_convs


class DummyConv(nn.Module):
    def __init__(self, c1, c2, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class MSPCBlockTests(unittest.TestCase):
    def test_initialization_matches_source_conv(self):
        torch.manual_seed(0)
        source = DummyConv(4, 6, stride=2).eval()
        block = MSPC.from_conv(source).eval()
        sample = torch.randn(2, 4, 32, 32)
        with torch.no_grad():
            expected = source(sample)
            actual = block(sample)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)

    def test_replace_neck_convs_preserves_output_at_initialization(self):
        torch.manual_seed(1)
        model = nn.Module()
        layers = [DummyConv(4, 4), DummyConv(4, 4, stride=2)]
        for index, layer in enumerate(layers):
            layer.i = index
            layer.f = -1
            layer.type = type(layer).__name__
            layer.np = sum(parameter.numel() for parameter in layer.parameters())
        model.model = nn.Sequential(*layers)
        sample = torch.randn(2, 4, 32, 32)

        model.eval()
        with torch.no_grad():
            expected = model.model(sample)

        reports = replace_neck_convs(model, layer_indices=(1,))
        self.assertIsInstance(model.model[1], MSPC)
        self.assertEqual(reports[0]["branches"], ["3x3", "1x3", "3x1"])
        with torch.no_grad():
            actual = model.model(sample)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
