"""HydroNet v6: Native-Resolution 8-Channel Physics-Informed Dilated Residual U-Net.

Key improvements over v5:
  1. Native-resolution fully-convolutional inference (padded to multiple of 8) — no destructive
     256x160 aspect-ratio squashing that blurred surface ripples.
  2. 8 physics-informed input channels including linearized optical-flow brightness-constancy
     residuals: [u_fast, v_fast, g0, g1, dg, warp_err, gx, gy].
  3. Multi-scale dilated context bottleneck (dilations 1, 2, 4 at 1/8 scale) to bridge wide
     specular glare patches and oblique foreshortening.
  4. Zero-initialized residual velocity head so optimization starts cleanly at the DIS-Fast
     baseline and strictly refines it.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8 if ch % 8 == 0 else 4
    return nn.GroupNorm(num_groups=groups, num_channels=ch)


def compute_v6_features(
    u_fast_px: np.ndarray,
    v_fast_px: np.ndarray,
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
) -> np.ndarray:
    """Build the 8-channel physics-informed input tensor (8, H, W) shared by training & ONNX inference."""
    h, w = u_fast_px.shape[:2]
    g0_u8 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
    g1_u8 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame
    if g0_u8.shape[:2] != (h, w):
        g0_u8 = cv2.resize(g0_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    if g1_u8.shape[:2] != (h, w):
        g1_u8 = cv2.resize(g1_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    g0 = g0_u8.astype(np.float32) / 255.0
    g1 = g1_u8.astype(np.float32) / 255.0
    dg = g1 - g0

    u_f = u_fast_px.astype(np.float32)
    v_f = v_fast_px.astype(np.float32)

    # Photometric warping residual: g1(x + u_fast, y + v_fast) - g0(x, y)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = np.clip(xx + u_f, 0.0, float(w - 1))
    my = np.clip(yy + v_f, 0.0, float(h - 1))
    g1_warp = cv2.remap(g1, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warp_err = g1_warp - g0

    # Normalized spatial brightness gradients (Lucas-Kanade linearized constancy terms)
    gx = cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3) * 0.25

    return np.stack([u_f, v_f, g0, g1, dg, warp_err, gx, gy], axis=0).astype(np.float32)


class DSConvBlockV6(nn.Module):
    """Depthwise-Separable Conv block with GroupNorm + SiLU and optional dilation."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=dilation, dilation=dilation, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiScaleDilatedBottleneck(nn.Module):
    """Parallel dilated depthwise-separable branches (d=1, 2, 4) for wide glare/oblique context."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, dilation=1, groups=ch, bias=False),
            nn.Conv2d(ch, ch // 2, kernel_size=1, bias=False),
            _gn(ch // 2),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, groups=ch, bias=False),
            nn.Conv2d(ch, ch // 2, kernel_size=1, bias=False),
            _gn(ch // 2),
            nn.SiLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=4, dilation=4, groups=ch, bias=False),
            nn.Conv2d(ch, ch // 2, kernel_size=1, bias=False),
            _gn(ch // 2),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d((ch // 2) * 3, ch, kernel_size=1, bias=False),
            _gn(ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b4(x)], dim=1)
        return x + self.fuse(out)


class HydroNetV6(nn.Module):
    """Fully-convolutional 8-channel physics-informed residual U-Net (H, W divisible by 8).

    Input (8):  [u_fast_px, v_fast_px, g0, g1, dg, warp_err, gx, gy]
    Output (3): [u_clean_px, v_clean_px, confidence_prob]
    """

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(8, base_ch, kernel_size=3, padding=1, bias=False),
            _gn(base_ch),
            nn.SiLU(inplace=True),
        )
        self.enc1 = DSConvBlockV6(base_ch, base_ch)
        self.enc2 = DSConvBlockV6(base_ch, base_ch * 2)
        self.enc3 = DSConvBlockV6(base_ch * 2, base_ch * 4)
        self.bottleneck = MultiScaleDilatedBottleneck(base_ch * 4)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = DSConvBlockV6(base_ch * 4 + base_ch * 4, base_ch * 2)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = DSConvBlockV6(base_ch * 2 + base_ch * 2, base_ch)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = DSConvBlockV6(base_ch + base_ch, base_ch)

        self.head = nn.Conv2d(base_ch, 3, kernel_size=1)
        # Zero-init residual velocity channels so epoch 0 starts cleanly at DIS-Fast
        nn.init.zeros_(self.head.weight[:2])
        nn.init.zeros_(self.head.bias[:2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        e1 = self.enc1(s)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bottleneck(F.avg_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.head(d1)

        u_pred = x[:, 0:1] + out[:, 0:1]
        v_pred = x[:, 1:2] + out[:, 1:2]
        conf_pred = torch.sigmoid(out[:, 2:3])
        return torch.cat([u_pred, v_pred, conf_pred], dim=1)


def hydronet_v6_loss(
    pred: torch.Tensor,
    target_uv: torch.Tensor,
    valid_label_mask: torch.Tensor,
    water_mask: torch.Tensor,
    lambda_grad: float = 0.25,
    lambda_div: float = 0.02,
    lambda_conf: float = 0.10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Charbonnier EPE + spatial derivative/vorticity preservation + mild continuity + confidence."""
    w_mask = water_mask.float().unsqueeze(1)
    lbl_mask = (valid_label_mask.float().unsqueeze(1)) * w_mask
    lbl_denom = lbl_mask.sum().clamp(min=1.0)

    pred_u, pred_v, pred_conf = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    gt_u, gt_v = target_uv[:, 0:1], target_uv[:, 1:2]

    # 1. Charbonnier EPE loss on valid labeled pixels
    epe = torch.sqrt((pred_u - gt_u) ** 2 + (pred_v - gt_v) ** 2 + 1e-4)
    loss_epe = (epe * lbl_mask).sum() / lbl_denom

    # 2. Spatial gradient matching (preserves shear seams & eddy vorticity sharply)
    int_lbl = lbl_mask[:, :, 1:-1, 1:-1] * lbl_mask[:, :, 1:-1, 2:] * lbl_mask[:, :, 2:, 1:-1]
    int_lbl_den = int_lbl.sum().clamp(min=1.0)
    du_dx_p = pred_u[:, :, 1:-1, 2:] - pred_u[:, :, 1:-1, 1:-1]
    du_dy_p = pred_u[:, :, 2:, 1:-1] - pred_u[:, :, 1:-1, 1:-1]
    dv_dx_p = pred_v[:, :, 1:-1, 2:] - pred_v[:, :, 1:-1, 1:-1]
    dv_dy_p = pred_v[:, :, 2:, 1:-1] - pred_v[:, :, 1:-1, 1:-1]

    du_dx_g = gt_u[:, :, 1:-1, 2:] - gt_u[:, :, 1:-1, 1:-1]
    du_dy_g = gt_u[:, :, 2:, 1:-1] - gt_u[:, :, 1:-1, 1:-1]
    dv_dx_g = gt_v[:, :, 1:-1, 2:] - gt_v[:, :, 1:-1, 1:-1]
    dv_dy_g = gt_v[:, :, 2:, 1:-1] - gt_v[:, :, 1:-1, 1:-1]

    loss_grad = (
        ((du_dx_p - du_dx_g).abs() + (du_dy_p - du_dy_g).abs() + (dv_dx_p - dv_dx_g).abs() + (dv_dy_p - dv_dy_g).abs())
        * int_lbl
    ).sum() / (4.0 * int_lbl_den)

    # 3. Mild 2D continuity penalty across water pixels
    interior = w_mask[:, :, 1:-1, 1:-1] * w_mask[:, :, 1:-1, 2:] * w_mask[:, :, 2:, 1:-1]
    int_denom = interior.sum().clamp(min=1.0)
    div_res = ((du_dx_p + dv_dy_p).abs() * interior).sum() / int_denom

    # 4. Confidence calibration
    loss_conf = F.mse_loss(pred_conf * w_mask, lbl_mask)

    total = loss_epe + lambda_grad * loss_grad + lambda_div * div_res + lambda_conf * loss_conf
    return total, {
        "total": float(total.item()),
        "epe_px": float(loss_epe.item()),
        "grad_l1": float(loss_grad.item()),
        "div_res": float(div_res.item()),
        "conf_mse": float(loss_conf.item()),
    }
