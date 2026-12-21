"""HydroNet v7: 4-Channel Edge-Ready Residual Flow Refiner with In-Graph Physics/Haar Stem.

Architecture & Engineering Highlights:
  - External Input:  [B, 4, H, W] FP32 = [u_init_px, v_init_px, g0_norm, g1_norm] (H, W % 8 == 0).
  - In-Graph Zero-Param Stem (10 internal channels, ONNX opset 17 dynamic-shape safe):
      * 1D-sliced torch.cumsum dynamic grid -> bilinear F.grid_sample(g1, grid)
      * Fixed Sobel (gx, gy) * 0.25
      * Fixed 2D Haar DWT (LH, HL, HH) on g0 & g1_warp -> L2-normalized alignment residual
        `wav_err` + local wavelet texture energy `wav_energy`
      * Concatenated stem: [u, v, g0, g1, g1-g0, g1_warp-g0, gx, gy, wav_err, wav_energy]
  - Backbone (~128K params at base_ch=32):
      * Default norm="bn": Conv2d + BatchNorm2d(momentum=0.05) + ReLU6 (fuses to 0 BN nodes in ONNX)
      * Optional norm="gn": GroupNorm + SiLU for controlled ablation Arm E
      * Depthwise-separable encoder/decoder + parallel dilated (d=1,2,4) bottleneck
      * Zero-initialized residual head -> strict 3-ch output [u_init+du, v_init+dv, sigmoid(conf)]
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_v7_input(
    u_init_px: np.ndarray,
    v_init_px: np.ndarray,
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
) -> np.ndarray:
    """Build the compact 4-channel FP32 input tensor (4, H, W) = [u_px, v_px, g0_norm, g1_norm]."""
    h, w = u_init_px.shape[:2]
    g0_u8 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
    g1_u8 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame
    if g0_u8.shape[:2] != (h, w):
        g0_u8 = cv2.resize(g0_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    if g1_u8.shape[:2] != (h, w):
        g1_u8 = cv2.resize(g1_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    g0 = g0_u8.astype(np.float32) / 255.0
    g1 = g1_u8.astype(np.float32) / 255.0
    return np.stack(
        [u_init_px.astype(np.float32), v_init_px.astype(np.float32), g0, g1],
        axis=0,
    ).astype(np.float32)


def _norm_act(ch: int, norm: str = "bn") -> list[nn.Module]:
    if norm == "gn":
        groups = 8 if ch % 8 == 0 else (4 if ch % 4 == 0 else 1)
        return [nn.GroupNorm(num_groups=groups, num_channels=ch), nn.SiLU(inplace=True)]
    return [nn.BatchNorm2d(ch, momentum=0.05), nn.ReLU6(inplace=True)]


class InGraphPhysicsStem(nn.Module):
    """Zero-parameter in-graph feature expansion: 4 ch -> 10 ch (ONNX opset 17 dynamic-shape safe)."""

    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ) * 0.25
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ) * 0.25
        sobel_k = torch.stack([sobel_x, sobel_y], dim=0).unsqueeze(1)  # (2, 1, 3, 3)
        self.register_buffer("sobel_k", sobel_k, persistent=False)

        haar_lh = torch.tensor([[1.0, 1.0], [-1.0, -1.0]], dtype=torch.float32) * 0.5
        haar_hl = torch.tensor([[1.0, -1.0], [1.0, -1.0]], dtype=torch.float32) * 0.5
        haar_hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32) * 0.5
        haar_k = torch.stack([haar_lh, haar_hl, haar_hh], dim=0).unsqueeze(1)  # (3, 1, 2, 2)
        self.register_buffer("haar_k", haar_k, persistent=False)

    @staticmethod
    def warp_image(img: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Dynamic-shape-safe bilinear backward warp using 1D-sliced torch.cumsum coordinates."""
        ones_x = torch.ones_like(img[:, :, :1, :])  # [B, 1, 1, W]
        x_idx = torch.cumsum(ones_x, dim=3) - 1.0
        w_denom = x_idx[:, :, :, -1:].clamp(min=1.0)

        ones_y = torch.ones_like(img[:, :, :, :1])  # [B, 1, H, 1]
        y_idx = torch.cumsum(ones_y, dim=2) - 1.0
        h_denom = y_idx[:, :, -1:, :].clamp(min=1.0)

        gx_norm = 2.0 * ((x_idx + u) / w_denom) - 1.0
        gy_norm = 2.0 * ((y_idx + v) / h_denom) - 1.0
        grid = torch.cat([gx_norm, gy_norm], dim=1).permute(0, 2, 3, 1)  # [B, H, W, 2]
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x[:, 0:1]
        v = x[:, 1:2]
        g0 = x[:, 2:3]
        g1 = x[:, 3:4]

        dg = g1 - g0
        g1_warp = self.warp_image(g1, u, v)
        warp_err = g1_warp - g0

        # Fixed Sobel spatial gradients on g0
        g0_pad = F.pad(g0, (1, 1, 1, 1), mode="replicate")
        grads = F.conv2d(g0_pad, self.sobel_k)
        gx = grads[:, 0:1]
        gy = grads[:, 1:2]

        # Fixed 2D Haar DWT (LH, HL, HH) illumination-invariant alignment residual
        w0 = F.conv2d(F.pad(g0, (0, 1, 0, 1), mode="replicate"), self.haar_k)
        w1 = F.conv2d(F.pad(g1_warp, (0, 1, 0, 1), mode="replicate"), self.haar_k)

        e0 = torch.sqrt((w0 * w0).sum(dim=1, keepdim=True) + 1e-6)
        e1 = torch.sqrt((w1 * w1).sum(dim=1, keepdim=True) + 1e-6)
        w0_n = w0 / (e0 + 1e-3)
        w1_n = w1 / (e1 + 1e-3)
        wav_err = torch.sqrt(((w1_n - w0_n) ** 2).sum(dim=1, keepdim=True) + 1e-6)
        wav_energy = e0

        return torch.cat([u, v, g0, g1, dg, warp_err, gx, gy, wav_err, wav_energy], dim=1)


class DSConvBlockV7(nn.Module):
    """Depthwise-Separable Conv block with BN+ReLU6 (default) or GN+SiLU (ablation)."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1, norm: str = "bn") -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=dilation, dilation=dilation, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            *_norm_act(out_ch, norm=norm),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            *_norm_act(out_ch, norm=norm),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiScaleDilatedBottleneckV7(nn.Module):
    """Parallel dilated depthwise-separable branches (d=1, 2, 4) for glare & oblique context."""

    def __init__(self, ch: int, norm: str = "bn") -> None:
        super().__init__()
        half = ch // 2
        self.b1 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, dilation=1, groups=ch, bias=False),
            nn.Conv2d(ch, half, kernel_size=1, bias=False),
            *_norm_act(half, norm=norm),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, groups=ch, bias=False),
            nn.Conv2d(ch, half, kernel_size=1, bias=False),
            *_norm_act(half, norm=norm),
        )
        self.b4 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=4, dilation=4, groups=ch, bias=False),
            nn.Conv2d(ch, half, kernel_size=1, bias=False),
            *_norm_act(half, norm=norm),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(half * 3, ch, kernel_size=1, bias=False),
            *_norm_act(ch, norm=norm),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b4(x)], dim=1)
        return x + self.fuse(out)


class HydroNetV7(nn.Module):
    """Fully-convolutional 4-ch input / 3-ch output edge refiner with in-graph 10-ch physics stem."""

    def __init__(self, base_ch: int = 32, norm: str = "bn") -> None:
        super().__init__()
        self.base_ch = base_ch
        self.norm = norm
        self.physics_stem = InGraphPhysicsStem()
        self.stem = nn.Sequential(
            nn.Conv2d(10, base_ch, kernel_size=3, padding=1, bias=False),
            *_norm_act(base_ch, norm=norm),
        )
        self.enc1 = DSConvBlockV7(base_ch, base_ch, norm=norm)
        self.enc2 = DSConvBlockV7(base_ch, base_ch * 2, norm=norm)
        self.enc3 = DSConvBlockV7(base_ch * 2, base_ch * 4, norm=norm)
        self.bottleneck = MultiScaleDilatedBottleneckV7(base_ch * 4, norm=norm)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = DSConvBlockV7(base_ch * 4 + base_ch * 4, base_ch * 2, norm=norm)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = DSConvBlockV7(base_ch * 2 + base_ch * 2, base_ch, norm=norm)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = DSConvBlockV7(base_ch + base_ch, base_ch, norm=norm)

        self.head = nn.Conv2d(base_ch, 3, kernel_size=1)
        nn.init.zeros_(self.head.weight[:2])
        nn.init.zeros_(self.head.bias[:2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.physics_stem(x)
        s = self.stem(feats)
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


def _soft_census_3x3(img: torch.Tensor) -> torch.Tensor:
    """Illumination-invariant 3x3 soft ternary census descriptor (8 neighbor diffs)."""
    # img: [B, 1, H, W]
    patches = F.unfold(F.pad(img, (1, 1, 1, 1), mode="replicate"), kernel_size=3)  # [B, 9, H*W]
    B, _, HW = patches.shape
    H, W = img.shape[2], img.shape[3]
    patches = patches.view(B, 9, H, W)
    center = patches[:, 4:5]
    diff = patches - center
    # Drop center channel (index 4)
    diff8 = torch.cat([diff[:, :4], diff[:, 5:]], dim=1)
    return diff8 / torch.sqrt(diff8 * diff8 + 0.01)


def hydronet_v7_loss(
    pred: torch.Tensor,
    target_uv: torch.Tensor,
    valid_water_mask: torch.Tensor,
    static_mask: torch.Tensor | None = None,
    g0: torch.Tensor | None = None,
    g1: torch.Tensor | None = None,
    lambda_static: float = 0.50,
    lambda_grad: float = 0.20,
    lambda_edge_smooth: float = 0.05,
    lambda_census: float = 0.15,
    lambda_conf: float = 0.15,
    lambda_div: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-term HydroNet v7 loss:
      L_epe_water (1.0) + L_static (0.50) + L_grad (0.20) + L_edge_smooth (0.05)
      + L_census3x3 (0.15) + L_conf_calibrated (0.15) + L_div2d (0.0 default).
    """
    w_mask = valid_water_mask.float().unsqueeze(1) if valid_water_mask.ndim == 3 else valid_water_mask.float()
    w_denom = w_mask.sum().clamp(min=1.0)

    pred_u, pred_v, pred_conf = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    gt_u, gt_v = target_uv[:, 0:1], target_uv[:, 1:2]

    # 1. Charbonnier EPE on labeled water pixels
    epe_map = torch.sqrt((pred_u - gt_u) ** 2 + (pred_v - gt_v) ** 2 + 1e-4)
    loss_epe = (epe_map * w_mask).sum() / w_denom

    # 2. Static bank/boulder zero-flow penalty
    if static_mask is not None and lambda_static > 0.0:
        s_mask = static_mask.float().unsqueeze(1) if static_mask.ndim == 3 else static_mask.float()
        s_sum = s_mask.sum()
        if float(s_sum.item()) > 0.0:
            static_mag = torch.sqrt(pred_u ** 2 + pred_v ** 2 + 1e-4)
            loss_static = (static_mag * s_mask).sum() / s_sum.clamp(min=1.0)
        else:
            loss_static = pred.new_zeros(())
    else:
        loss_static = pred.new_zeros(())

    # 3. Supervised spatial gradient matching on water interior
    int_w = w_mask[:, :, 1:-1, 1:-1] * w_mask[:, :, 1:-1, 2:] * w_mask[:, :, 2:, 1:-1]
    int_den = int_w.sum().clamp(min=1.0)
    du_dx_p = pred_u[:, :, 1:-1, 2:] - pred_u[:, :, 1:-1, 1:-1]
    du_dy_p = pred_u[:, :, 2:, 1:-1] - pred_u[:, :, 1:-1, 1:-1]
    dv_dx_p = pred_v[:, :, 1:-1, 2:] - pred_v[:, :, 1:-1, 1:-1]
    dv_dy_p = pred_v[:, :, 2:, 1:-1] - pred_v[:, :, 1:-1, 1:-1]

    if lambda_grad > 0.0:
        du_dx_g = gt_u[:, :, 1:-1, 2:] - gt_u[:, :, 1:-1, 1:-1]
        du_dy_g = gt_u[:, :, 2:, 1:-1] - gt_u[:, :, 1:-1, 1:-1]
        dv_dx_g = gt_v[:, :, 1:-1, 2:] - gt_v[:, :, 1:-1, 1:-1]
        dv_dy_g = gt_v[:, :, 2:, 1:-1] - gt_v[:, :, 1:-1, 1:-1]
        loss_grad = (
            (
                (du_dx_p - du_dx_g).abs()
                + (du_dy_p - du_dy_g).abs()
                + (dv_dx_p - dv_dx_g).abs()
                + (dv_dy_p - dv_dy_g).abs()
            )
            * int_w
        ).sum() / (4.0 * int_den)
    else:
        loss_grad = pred.new_zeros(())

    # 4. Edge-aware smoothness regularization (only across low-gradient water interior)
    if lambda_edge_smooth > 0.0 and g0 is not None:
        g0_4 = g0.unsqueeze(1) if g0.ndim == 3 else g0
        gx_img = (g0_4[:, :, 1:-1, 2:] - g0_4[:, :, 1:-1, 1:-1]).abs()
        gy_img = (g0_4[:, :, 2:, 1:-1] - g0_4[:, :, 1:-1, 1:-1]).abs()
        wx = torch.exp(-10.0 * gx_img)
        wy = torch.exp(-10.0 * gy_img)
        loss_smooth = (
            ((du_dx_p.abs() + dv_dx_p.abs()) * wx + (du_dy_p.abs() + dv_dy_p.abs()) * wy) * int_w
        ).sum() / (4.0 * int_den)
    else:
        loss_smooth = pred.new_zeros(())

    # 5. Illumination-invariant 3x3 soft census photometric loss
    if lambda_census > 0.0 and g0 is not None and g1 is not None:
        g0_4 = g0.unsqueeze(1) if g0.ndim == 3 else g0
        g1_4 = g1.unsqueeze(1) if g1.ndim == 3 else g1
        g1_warp_pred = InGraphPhysicsStem.warp_image(g1_4, pred_u, pred_v)
        c0 = _soft_census_3x3(g0_4)
        c1 = _soft_census_3x3(g1_warp_pred)
        census_diff = torch.sqrt(((c1 - c0) ** 2).mean(dim=1, keepdim=True) + 1e-4)
        loss_census = (census_diff * w_mask).sum() / w_denom
    else:
        loss_census = pred.new_zeros(())

    # 6. Calibrated confidence: target = exp(-epe_detach / 0.5)
    if lambda_conf > 0.0:
        conf_target = torch.exp(-epe_map.detach() / 0.5)
        loss_conf = (((pred_conf - conf_target) ** 2) * w_mask).sum() / w_denom
    else:
        loss_conf = pred.new_zeros(())

    # 7. Optional 2D divergence penalty (default 0.0; used in controlled ablation Arm C)
    if lambda_div > 0.0:
        loss_div = ((du_dx_p + dv_dy_p).abs() * int_w).sum() / int_den
    else:
        loss_div = pred.new_zeros(())

    total = (
        loss_epe
        + lambda_static * loss_static
        + lambda_grad * loss_grad
        + lambda_edge_smooth * loss_smooth
        + lambda_census * loss_census
        + lambda_conf * loss_conf
        + lambda_div * loss_div
    )
    return total, {
        "total": float(total.item()),
        "epe_px": float(loss_epe.item()),
        "static_px": float(loss_static.item()),
        "grad_l1": float(loss_grad.item()),
        "smooth": float(loss_smooth.item()),
        "census": float(loss_census.item()),
        "conf_mse": float(loss_conf.item()),
        "div_res": float(loss_div.item()),
    }


def apply_d4_transform_4ch(x: torch.Tensor, k_rot: int, flip_h: bool) -> torch.Tensor:
    """Apply exact D4 dihedral symmetry to 4-ch flow tensor [u, v, g0, g1]."""
    out = x
    if flip_h:
        out = torch.flip(out, dims=[3])
        out = torch.cat([-out[:, 0:1], out[:, 1:2], out[:, 2:4]], dim=1)
    k = int(k_rot) % 4
    if k == 0:
        return out
    out = torch.rot90(out, k=k, dims=[2, 3])
    u, v = out[:, 0:1], out[:, 1:2]
    if k == 1:  # 90 deg CCW: (u, v) -> (v, -u)
        u_new, v_new = v, -u
    elif k == 2:  # 180 deg: (u, v) -> (-u, -v)
        u_new, v_new = -u, -v
    else:  # 270 deg CCW: (u, v) -> (-v, u)
        u_new, v_new = -v, u
    return torch.cat([u_new, v_new, out[:, 2:4]], dim=1)


@torch.no_grad()
def calibrate_bn_d4(
    model: nn.Module,
    loader,
    device: torch.device,
    max_batches: int = 40,
) -> None:
    """Isotropic 8-way D4 BatchNorm running-statistics calibration before ONNX export."""
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    if not has_bn:
        model.eval()
        return

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average

    model.train()
    seen = 0
    for batch in loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        x = x.to(device, non_blocking=True)
        for flip_h in (False, True):
            for k_rot in range(4):
                x_aug = apply_d4_transform_4ch(x, k_rot=k_rot, flip_h=flip_h)
                _ = model(x_aug)
        seen += 1
        if seen >= max_batches:
            break

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.05
    model.eval()
