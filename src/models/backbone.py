"""Shared U-Net-style encoder/decoder used by all three models (fair comparison).

4 resolution levels: 128 (32 ch) -> 64 (64) -> 32 (128) -> 16 (256).
The decoder mirrors the encoder and optionally concatenates encoder skip features.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=min(8, c), num_channels=c)


class ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), _norm(c_out), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), _norm(c_out), nn.LeakyReLU(0.2, inplace=True),
        )


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 1, channels=(32, 64, 128, 256)):
        super().__init__()
        self.channels = tuple(channels)
        self.blocks = nn.ModuleList()
        c_prev = in_ch
        for c in channels:
            self.blocks.append(ConvBlock(c_prev, c))
            c_prev = c
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = []
        for i, block in enumerate(self.blocks):
            if i > 0:
                x = self.pool(x)
            x = block(x)
            feats.append(x)
        return feats  # [128x128x32, 64x64x64, 32x32x128, 16x16x256]


class Decoder(nn.Module):
    def __init__(self, out_ch: int = 1, channels=(32, 64, 128, 256), skip: bool = False):
        super().__init__()
        self.skip = skip
        rev = list(channels)[::-1]  # 256, 128, 64, 32
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for c_in, c_out in zip(rev[:-1], rev[1:]):
            self.ups.append(nn.ConvTranspose2d(c_in, c_out, 2, stride=2))
            self.blocks.append(ConvBlock(2 * c_out if skip else c_out, c_out))
        self.head = nn.Conv2d(channels[0], out_ch, 1)

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor] | None = None) -> torch.Tensor:
        if self.skip and skips is None:
            raise ValueError("decoder built with skip connections needs encoder features")
        for i, (up, block) in enumerate(zip(self.ups, self.blocks)):
            x = up(x)
            if self.skip:
                x = torch.cat([x, skips[-(i + 2)]], dim=1)
            x = block(x)
        return self.head(x)
