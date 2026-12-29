"""The U-Net that marks the tumour. Network and weights by Mateusz Buda (MIT): github.com/mateuszbuda/brain-segmentation-pytorch"""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label
from torch import nn

WEIGHTS = Path(__file__).parent.parent / "weights/brain_scan.pt"


def block(before: int, after: int, name: str) -> nn.Sequential:
    layers = []
    for i, size in ((1, before), (2, after)):
        layers += [
            (f"{name}conv{i}", nn.Conv2d(size, after, 3, padding=1, bias=False)),
            (f"{name}norm{i}", nn.BatchNorm2d(after)),
            (f"{name}relu{i}", nn.ReLU(inplace=True)),
        ]
    return nn.Sequential(OrderedDict(layers))


class UNet(nn.Module):
    """Shrinks the slice to understand it, then grows it back to mark each pixel."""

    def __init__(self, f: int = 32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.encoder1, self.encoder2 = block(3, f, "enc1"), block(f, 2 * f, "enc2")
        self.encoder3, self.encoder4 = block(2 * f, 4 * f, "enc3"), block(4 * f, 8 * f, "enc4")
        self.bottleneck = block(8 * f, 16 * f, "bottleneck")
        for level, size in ((4, 8 * f), (3, 4 * f), (2, 2 * f), (1, f)):
            setattr(self, f"upconv{level}", nn.ConvTranspose2d(2 * size, size, 2, stride=2))
            setattr(self, f"decoder{level}", block(2 * size, size, f"dec{level}"))
        self.conv = nn.Conv2d(f, 1, 1)

    def forward(self, x):
        kept = []
        for encoder in (self.encoder1, self.encoder2, self.encoder3, self.encoder4):
            x = encoder(x)
            kept.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for level in (4, 3, 2, 1):
            x = getattr(self, f"upconv{level}")(x)
            x = getattr(self, f"decoder{level}")(torch.cat((x, kept[level - 1]), dim=1))
        return torch.sigmoid(self.conv(x))


def load() -> UNet:
    model = UNet()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def find_tumour(model: UNet, slices: np.ndarray) -> np.ndarray:
    """How sure the model is, from 0 to 1, that each pixel is tumour."""
    x = torch.from_numpy(np.ascontiguousarray(slices)).permute(0, 3, 1, 2).float()
    return torch.cat([model(part)[:, 0] for part in x.split(8)]).numpy()


def biggest_area(found: np.ndarray) -> np.ndarray:
    """Throws away every marked area except the largest one, which gets rid of most false alarms."""
    areas, count = label(found, np.ones((3, 3, 3)))
    return areas == np.bincount(areas.ravel())[1:].argmax() + 1 if count else found


def overlap(found: np.ndarray, doctor: np.ndarray) -> float:
    """The Dice score: 1 means the two outlines match exactly."""
    total = found.sum() + doctor.sum()
    return float(2 * (found & doctor).sum() / total) if total else 1.0
