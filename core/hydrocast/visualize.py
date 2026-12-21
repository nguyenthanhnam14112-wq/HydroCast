"""Visualization utilities: physics heatmaps, quiver overlays, and PIL GIF export."""

from __future__ import annotations

import pathlib
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def render_cast_overlay(
    frame_bgr: np.ndarray,
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    speed_ms: np.ndarray,
    eddy_mask: np.ndarray,
    seam_mask: np.ndarray,
    hsi: np.ndarray,
    spots: list[dict[str, float | int]],
    obstacle_mask: np.ndarray | None = None,
    quiver_step: int = 28,
) -> np.ndarray:
    """Render a clean AR-style cast-zone overlay on top of a BGR water frame."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # 1. Soft-feathered HSI heatmap focused on high-suitability pockets (> 50)
    hsi_norm = np.clip((hsi - 45.0) / 55.0, 0.0, 1.0)
    hsi_u8 = (np.clip(hsi / 100.0, 0.0, 1.0) * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(hsi_u8, cv2.COLORMAP_TURBO)
    alpha = np.where(hsi > 50.0, 0.32 * hsi_norm, 0.0).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 3.0)
    if obstacle_mask is not None:
        alpha[obstacle_mask] = 0.0
    out = np.clip(out * (1.0 - alpha[:, :, None]) + heat_bgr * alpha[:, :, None], 0, 255).astype(np.uint8)

    # 2. Translucent eddy fill + crisp anti-aliased contours (Eddy cyan, Seam magenta)
    if np.any(eddy_mask):
        eddy_tint = out.copy()
        eddy_tint[eddy_mask] = (230, 190, 40)
        out = cv2.addWeighted(eddy_tint, 0.14, out, 0.86, 0.0)

    eddy_cnts, _ = cv2.findContours(eddy_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    seam_cnts, _ = cv2.findContours(seam_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, eddy_cnts, -1, (255, 225, 60), 1, cv2.LINE_AA)
    cv2.drawContours(out, seam_cnts, -1, (235, 110, 255), 1, cv2.LINE_AA)

    # 3. Semi-transparent velocity quiver arrows so flow is clear without clutter
    arrow_layer = out.copy()
    for y in range(quiver_step // 2, h, quiver_step):
        for x in range(quiver_step // 2, w, quiver_step):
            if obstacle_mask is not None and obstacle_mask[y, x]:
                continue
            spd = float(speed_ms[y, x])
            if spd < 0.05:
                continue
            dx = int(np.clip(u_ms[y, x] * 13.0, -20, 20))
            dy = int(np.clip(v_ms[y, x] * 13.0, -20, 20))
            cv2.arrowedLine(arrow_layer, (x, y), (x + dx, y + dy), (240, 248, 255), 1, cv2.LINE_AA, tipLength=0.35)
    out = cv2.addWeighted(arrow_layer, 0.55, out, 0.45, 0.0)

    # 4. Top-K cast target zones, glowing drift path, and collision-free pill badges
    placed_boxes: list[tuple[int, int, int, int]] = []
    if h >= 120 and w >= 240:
        placed_boxes.append((4, h - 30, min(w - 6, 290), h - 4))
    for s in spots:
        tx_s, ty_s = int(s["target_x"]), int(s["target_y"])
        placed_boxes.append((max(0, tx_s - 16), max(0, ty_s - 16), min(w, tx_s + 16), min(h, ty_s + 16)))

    for s in spots:
        tx, ty = int(s["target_x"]), int(s["target_y"])
        cx, cy = int(s["cast_x"]), int(s["cast_y"])
        rank = int(s["rank"])
        score = int(round(float(s["hsi_score"])))

        # Soft outer glow + crisp cast trajectory line
        cv2.line(out, (cx, cy), (tx, ty), (0, 140, 210), 4, cv2.LINE_AA)
        cv2.line(out, (cx, cy), (tx, ty), (60, 235, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 15, (0, 165, 255), 3, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 13, (80, 240, 255), 1, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 4, (80, 255, 170), -1, cv2.LINE_AA)

        label = f"#{rank} ({score})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        bw, bh = tw + 12, th + 10
        bx = int(np.clip(tx + 16, 6, max(6, w - bw - 6)))
        by = int(np.clip(ty - bh // 2, 6, max(6, h - bh - 26)))

        # Shift badge vertically or to the left if it overlaps an existing badge
        for _ in range(6):
            overlaps = any(
                not (bx + bw + 4 < ox1 or bx - 4 > ox2 or by + bh + 4 < oy1 or by - 4 > oy2)
                for ox1, oy1, ox2, oy2 in placed_boxes
            )
            if not overlaps:
                break
            if by + bh + 18 < h - 26:
                by += bh + 6
            elif by - (bh + 6) >= 6:
                by -= bh + 6
            else:
                bx = int(np.clip(tx - bw - 16, 6, max(6, w - bw - 6)))
        placed_boxes.append((bx, by, bx + bw, by + bh))

        badge_bg = out.copy()
        cv2.rectangle(badge_bg, (bx, by), (bx + bw, by + bh), (18, 24, 34), -1)
        out = cv2.addWeighted(badge_bg, 0.78, out, 0.22, 0.0)
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (80, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(
            out,
            label,
            (bx + 6, by + bh - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (240, 250, 255),
            1,
            cv2.LINE_AA,
        )

    # 5. Compact translucent legend bar at bottom-left
    if h >= 120 and w >= 240:
        leg_w, leg_h = min(w - 12, 278), 20
        lx1, ly1 = 6, h - leg_h - 6
        leg_bg = out.copy()
        cv2.rectangle(leg_bg, (lx1, ly1), (lx1 + leg_w, ly1 + leg_h), (14, 18, 26), -1)
        out = cv2.addWeighted(leg_bg, 0.72, out, 0.28, 0.0)
        items = [
            ((255, 225, 60), "Eddy"),
            ((235, 110, 255), "Seam"),
            ((80, 240, 255), "Cast Spot"),
        ]
        cx_leg = lx1 + 10
        cy_leg = ly1 + 10
        for col, txt in items:
            cv2.circle(out, (cx_leg, cy_leg), 4, col, -1, cv2.LINE_AA)
            cv2.putText(out, txt, (cx_leg + 8, cy_leg + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 238, 245), 1, cv2.LINE_AA)
            cx_leg += 84

    return out


def render_physics_panel(
    frame_bgr: np.ndarray,
    phys: dict[str, np.ndarray],
    eddy_mask: np.ndarray,
    seam_mask: np.ndarray,
    hsi: np.ndarray,
    spots: list[dict[str, float | int]],
    obstacle_mask: np.ndarray | None = None,
    title: str = "HydroCast Fluid & Microhabitat Analysis",
    out_path: str | pathlib.Path | None = None,
) -> plt.Figure:
    """Create a 2x2 publication-grade physics breakdown figure."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=140)
    fig.patch.set_facecolor("#0e1117")
    for ax in axes.ravel():
        ax.set_facecolor("#0e1117")
        ax.axis("off")

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("1. Input Surface Frame", color="white", fontsize=11, pad=6)

    # Panel 2: Speed + Quiver
    spd = phys["speed_ms"]
    im2 = axes[0, 1].imshow(spd, cmap="turbo", vmin=0.0, vmax=max(1.2, float(np.percentile(spd, 98))))
    h, w = spd.shape
    step = max(16, min(h, w) // 16)
    yy, xx = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    axes[0, 1].quiver(
        xx,
        yy,
        phys["u_ms"][yy, xx],
        -phys["v_ms"][yy, xx],
        color="white",
        alpha=0.85,
        scale=18,
        width=0.003,
    )
    axes[0, 1].set_title("2. Surface Velocity Field (m/s)", color="white", fontsize=11, pad=6)
    fig.colorbar(im2, ax=axes[0, 1], fraction=0.042, pad=0.03)

    # Panel 3: Vorticity + Eddy/Seam contours
    vort = phys["vorticity_s1"]
    vlim = max(2.0, float(np.percentile(np.abs(vort), 97)))
    im3 = axes[1, 0].imshow(vort, cmap="coolwarm", vmin=-vlim, vmax=vlim)
    if np.any(eddy_mask):
        axes[1, 0].contour(eddy_mask.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.2)
    if np.any(seam_mask):
        axes[1, 0].contour(seam_mask.astype(float), levels=[0.5], colors=["yellow"], linewidths=1.2)
    axes[1, 0].set_title("3. Vorticity (s^-1) + Eddy (Cyan) / Seam (Yellow)", color="white", fontsize=11, pad=6)
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.042, pad=0.03)

    # Panel 4: AR Cast Overlay
    overlay_bgr = render_cast_overlay(
        frame_bgr, phys["u_ms"], phys["v_ms"], spd, eddy_mask, seam_mask, hsi, spots, obstacle_mask
    )
    axes[1, 1].imshow(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title("4. Habitat Suitability (HSI) & Cast Targets", color="white", fontsize=11, pad=6)

    fig.suptitle(title, color="white", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if out_path is not None:
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    return fig


def save_comparison_gif(
    frames_bgr: list[np.ndarray],
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    speed_ms: np.ndarray,
    eddy_mask: np.ndarray,
    seam_mask: np.ndarray,
    hsi: np.ndarray,
    spots: list[dict[str, float | int]],
    obstacle_mask: np.ndarray | None,
    out_path: str | pathlib.Path,
    max_frames: int = 24,
    fps: int = 12,
) -> None:
    """Save a side-by-side animated GIF (Input vs. HydroCast Overlay) using Pillow."""
    pil_frames: list[Image.Image] = []
    for f in frames_bgr[:max_frames]:
        right = render_cast_overlay(
            f, u_ms, v_ms, speed_ms, eddy_mask, seam_mask, hsi, spots, obstacle_mask
        )
        left_lbl = f.copy()
        cv2.putText(left_lbl, "Input Video", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(right, "HydroCast: Eddy + Seam + Cast Zone", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 235, 255), 2)
        combined = np.hstack([left_lbl, right])
        # Resize slightly if very wide for compact README GIF
        if combined.shape[1] > 960:
            scale = 960.0 / combined.shape[1]
            combined = cv2.resize(combined, (960, int(combined.shape[0] * scale)))
        pil_frames.append(Image.fromarray(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)))

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / max(fps, 1)),
        loop=0,
        optimize=True,
    )
