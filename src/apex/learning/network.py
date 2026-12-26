"""The shape of our network, about 700,000 adjustable numbers.

It works like an hourglass. On the way in, the picture gets smaller and each point knows more
about its surroundings: first edges, then wheels and windows, in the end whole cars. On the
way out, this knowledge is combined with the fine details again, because a car 80 m away is
only 6 pixels wide.
"""

import torch
from torch import nn
from torch.nn import functional

from apex.carfinder import ANSWERS


def layer(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class Refine(nn.Module):
    """Two layers whose result is added to their input, which makes deep networks trainable."""

    def __init__(self, channels: int):
        super().__init__()
        self.first = layer(channels, channels)
        self.second = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
                                    nn.BatchNorm2d(channels))

    def forward(self, x):
        return functional.relu(x + self.second(self.first(x)))


class CarNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Each stage halves the picture. The numbers are how many features it looks for.
        self.quarter = nn.Sequential(layer(3, 16, 2), layer(16, 24, 2), Refine(24))
        self.eighth = nn.Sequential(layer(24, 48, 2), Refine(48))
        self.sixteenth = nn.Sequential(layer(48, 80, 2), Refine(80), Refine(80))
        self.thirtysecond = nn.Sequential(layer(80, 112, 2), Refine(112))
        self.bring_over = nn.ModuleList([nn.Conv2d(size, 40, 1) for size in (24, 48, 80, 112)])
        self.combine = nn.ModuleList([layer(40, 40) for _ in range(3)])
        self.answer = nn.Sequential(layer(40, 40), nn.Conv2d(40, ANSWERS, 1))
        # Start by expecting no car almost everywhere, as is true for most of a picture.
        self.answer[-1].bias.data[0] = -3.5

    def forward(self, picture: torch.Tensor) -> torch.Tensor:
        fine = self.quarter(picture)
        medium = self.eighth(fine)
        coarse = self.sixteenth(medium)
        x = self.bring_over[3](self.thirtysecond(coarse))
        for level, stage in ((2, coarse), (1, medium), (0, fine)):
            larger = functional.interpolate(x, scale_factor=2.0, mode="nearest")
            x = self.combine[level](larger + self.bring_over[level](stage))
        return self.answer(x)
