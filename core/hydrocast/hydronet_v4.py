"""HydroNet v4: 6-Channel Two-Frame Depthwise-Separable Mobile-PINN U-Net."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8 if ch % 8 == 0 else 4
    return nn.GroupNorm(num_groups=groups, num_channels=ch)


class DSConvBlock(nn.Module):
    """Depthwise-Separable Conv block (MobileNet-style) with GroupNorm for fast CPU/Edge inference."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Depthwise + Pointwise 1
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
            # Depthwise + Pointwise 2
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HydroNetV4(nn.Module):
    """6-Channel Motion-Aware Depthwise-Separable Residual U-Net.

    Input channels (6): [u_fast_px, v_fast_px, gray_t, gray_{t+1}, gray_{t+1}-gray_t, obstacle_mask]
    Output channels (3): [u_clean_px, v_clean_px, confidence_prob]
    """

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(6, base_ch, kernel_size=3, padding=1, bias=False),
            _gn(base_ch),
            nn.SiLU(inplace=True),
        )
        self.enc1 = DSConvBlock(base_ch, base_ch)
        self.enc2 = DSConvBlock(base_ch, base_ch * 2)
        self.bottleneck = DSConvBlock(base_ch * 2, base_ch * 4)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = DSConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = DSConvBlock(base_ch * 2 + base_ch, base_ch)

        self.head = nn.Conv2d(base_ch, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        e1 = self.enc1(s)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bottleneck(F.avg_pool2d(e2, 2))

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.head(d1)

        u_pred = x[:, 0:1] + out[:, 0:1]
        v_pred = x[:, 1:2] + out[:, 1:2]
        conf_pred = torch.sigmoid(out[:, 2:3])

        water_mask = 1.0 - x[:, 5:6]
        return torch.cat([u_pred * water_mask, v_pred * water_mask, conf_pred * water_mask], dim=1)
