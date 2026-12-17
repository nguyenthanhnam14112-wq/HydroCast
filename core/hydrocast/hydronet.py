"""HydroNet: Lightweight Physics-Informed Residual U-Net for velocity denoising & HSI prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HydroNet(nn.Module):
    """Compact residual U-Net (~190K params) taking [u_noisy, v_noisy, gray, obstacle_mask]."""

    def __init__(self, base_ch: int = 24) -> None:
        super().__init__()
        self.enc1 = ConvBlock(4, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.bottleneck = ConvBlock(base_ch * 2, base_ch * 4)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = ConvBlock(base_ch * 2 + base_ch, base_ch)

        self.head = nn.Conv2d(base_ch, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bottleneck(F.avg_pool2d(e2, 2))

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.head(d1)

        # Residual velocity refinement + bounded HSI prediction in [0, 1]
        u_pred = x[:, 0:1] + out[:, 0:1]
        v_pred = x[:, 1:2] + out[:, 1:2]
        hsi_pred = torch.sigmoid(out[:, 2:3])

        # Enforce zero velocity & zero HSI inside obstacles
        water_mask = 1.0 - x[:, 3:4]
        return torch.cat([u_pred * water_mask, v_pred * water_mask, hsi_pred * water_mask], dim=1)


def physics_informed_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    obstacle_mask: torch.Tensor,
    dx: float = 0.015,
    lambda_div: float = 0.08,
    lambda_vort: float = 0.12,
    lambda_hsi: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite loss: Velocity L1 + 2D Continuity (div=0) + Vorticity matching + HSI loss."""
    water = (1.0 - obstacle_mask.float()).unsqueeze(1)
    denom = water.sum().clamp(min=1.0)

    pred_u, pred_v, pred_hsi = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    gt_u, gt_v, gt_hsi = target[:, 0:1], target[:, 1:2], target[:, 2:3]

    # 1. Velocity reconstruction loss
    vel_l1 = ((pred_u - gt_u).abs() + (pred_v - gt_v).abs()) * water
    loss_vel = vel_l1.sum() / (2.0 * denom)

    # Finite differences on interior water pixels
    interior = water[:, :, 1:-1, 1:-1] * water[:, :, 1:-1, 2:] * water[:, :, 2:, 1:-1]
    int_denom = interior.sum().clamp(min=1.0)

    du_dx = (pred_u[:, :, 1:-1, 2:] - pred_u[:, :, 1:-1, :-2]) / (2.0 * dx)
    du_dy = (pred_u[:, :, 2:, 1:-1] - pred_u[:, :, :-2, 1:-1]) / (2.0 * dx)
    dv_dx = (pred_v[:, :, 1:-1, 2:] - pred_v[:, :, 1:-1, :-2]) / (2.0 * dx)
    dv_dy = (pred_v[:, :, 2:, 1:-1] - pred_v[:, :, :-2, 1:-1]) / (2.0 * dx)

    # 2. Incompressibility penalty: |du/dx + dv/dy|
    div_pred = du_dx + dv_dy
    loss_div = (div_pred.abs() * interior).sum() / int_denom

    # 3. Vorticity preservation: |w_pred - w_gt|
    gt_dv_dx = (gt_v[:, :, 1:-1, 2:] - gt_v[:, :, 1:-1, :-2]) / (2.0 * dx)
    gt_du_dy = (gt_u[:, :, 2:, 1:-1] - gt_u[:, :, :-2, 1:-1]) / (2.0 * dx)
    vort_pred = dv_dx - du_dy
    vort_gt = gt_dv_dx - gt_du_dy
    loss_vort = ((vort_pred - vort_gt).abs() * interior).sum() / int_denom

    # 4. HSI prediction loss
    loss_hsi = (((pred_hsi - gt_hsi) ** 2) * water).sum() / denom

    total = loss_vel + lambda_div * loss_div + lambda_vort * loss_vort + lambda_hsi * loss_hsi
    return total, {
        "total": float(total.item()),
        "vel_l1": float(loss_vel.item()),
        "div_res": float(loss_div.item()),
        "vort_l1": float(loss_vort.item()),
        "hsi_mse": float(loss_hsi.item()),
    }
