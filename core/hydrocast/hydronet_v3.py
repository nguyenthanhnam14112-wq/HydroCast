"""HydroNet v3: Domain-invariant GroupNorm Residual U-Net in pixel/frame space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8 if ch % 8 == 0 else 4
    return nn.GroupNorm(num_groups=groups, num_channels=ch)


class GNConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HydroNetV3(nn.Module):
    """GroupNorm residual U-Net operating in pixel/frame displacement space.

    Input channels (4): [u_fast_px, v_fast_px, gray_norm, obstacle_mask]
    Output channels (3): [u_clean_px, v_clean_px, confidence_prob]
    """

    def __init__(self, base_ch: int = 28) -> None:
        super().__init__()
        self.enc1 = GNConvBlock(4, base_ch)
        self.enc2 = GNConvBlock(base_ch, base_ch * 2)
        self.bottleneck = GNConvBlock(base_ch * 2, base_ch * 4)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = GNConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = GNConvBlock(base_ch * 2 + base_ch, base_ch)

        self.head = nn.Conv2d(base_ch, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bottleneck(F.avg_pool2d(e2, 2))

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.head(d1)

        u_pred = x[:, 0:1] + out[:, 0:1]
        v_pred = x[:, 1:2] + out[:, 1:2]
        conf_pred = torch.sigmoid(out[:, 2:3])

        water_mask = 1.0 - x[:, 3:4]
        return torch.cat([u_pred * water_mask, v_pred * water_mask, conf_pred * water_mask], dim=1)


def hydronet_v3_loss(
    pred: torch.Tensor,
    target_uv: torch.Tensor,
    valid_label_mask: torch.Tensor,
    water_mask: torch.Tensor,
    lambda_div: float = 0.08,
    lambda_conf: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Semi-supervised physics loss: masked velocity L1 + full-water continuity (div=0) + confidence."""
    w_mask = water_mask.float().unsqueeze(1)
    lbl_mask = (valid_label_mask.float().unsqueeze(1)) * w_mask
    lbl_denom = lbl_mask.sum().clamp(min=1.0)

    pred_u, pred_v, pred_conf = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    gt_u, gt_v = target_uv[:, 0:1], target_uv[:, 1:2]

    # 1. Supervised velocity L1 ONLY on high-confidence labeled pixels
    vel_l1 = ((pred_u - gt_u).abs() + (pred_v - gt_v).abs()) * lbl_mask
    loss_vel = vel_l1.sum() / (2.0 * lbl_denom)

    # 2. Unsupervised 2D incompressibility penalty across ALL water pixels (div=0)
    interior = w_mask[:, :, 1:-1, 1:-1] * w_mask[:, :, 1:-1, 2:] * w_mask[:, :, 2:, 1:-1]
    int_denom = interior.sum().clamp(min=1.0)
    du_dx = (pred_u[:, :, 1:-1, 2:] - pred_u[:, :, 1:-1, :-2]) * 0.5
    dv_dy = (pred_v[:, :, 2:, 1:-1] - pred_v[:, :, :-2, 1:-1]) * 0.5
    loss_div = ((du_dx + dv_dy).abs() * interior).sum() / int_denom

    # 3. Confidence target: 1 where label is reliable (FB-consistent), 0 where unreliable in water
    loss_conf = F.mse_loss(pred_conf * w_mask, lbl_mask)

    total = loss_vel + lambda_div * loss_div + lambda_conf * loss_conf
    return total, {
        "total": float(total.item()),
        "vel_l1": float(loss_vel.item()),
        "div_res": float(loss_div.item()),
        "conf_mse": float(loss_conf.item()),
    }
