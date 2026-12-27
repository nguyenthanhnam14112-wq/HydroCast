"""Interactive Streamlit Web App for HydroCast (v7.0 with Exact-K Perspective, HydroNet v7 & PHABSIM HSI)."""

from __future__ import annotations

import io
import pathlib
import sys
import tempfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.dl_models import ModelSessionPool, get_model_pool
from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from hydrocast.habitat_score import (
    HSI_BIOLOGICAL_VALIDATION_STATUS,
    SPECIES_PROFILES,
    compute_habitat_suitability,
    extract_cast_recommendations,
    trace_upstream_cast_path,
)
from hydrocast.hydronet_infer import (
    HydroNetONNXRefiner,
    HydroNetV3ONNXRefiner,
    HydroNetV4ONNXRefiner,
    HydroNetV5ONNXRefiner,
    HydroNetV6ONNXRefiner,
    HydroNetV7ONNXRefiner,
)
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.perspective import (
    compute_4pt_homography,
    compute_tilt_homography,
    load_bodart_grp_homography,
    orthorectify_frames,
)
from hydrocast.preprocess import detect_obstacles_multiscale_hybrid, detect_static_obstacles
from hydrocast.reach_stitcher import (
    generate_synthetic_long_reach,
    rank_global_reach_spots,
    stitch_reach_overlays,
)
from hydrocast.stillwater_bathymetry import (
    analyze_stillwater_habitat,
    compute_flow_confidence,
    estimate_turbid_depth_map,
)
from hydrocast.synthetic_bench import generate_synthetic_river_boulder
from hydrocast.visualize import render_cast_overlay, render_physics_panel
from hydrocast.wave_dispersion import estimate_current_3dfft, estimate_depth_wave_dispersion

st.set_page_config(page_title="HydroCast — Eddy & Current-Seam AI", page_icon="🌊", layout="wide")


@st.cache_resource
def _get_pool() -> ModelSessionPool:
    return get_model_pool()


@st.cache_data(show_spinner=False)
def _load_video_frames_cached(video_path_str: str, max_frames: int = 60, target_w: int = 480) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path_str)
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        if w > target_w:
            fr = cv2.resize(fr, (target_w, int(round(h * target_w / float(w)))))
        frames.append(fr)
    cap.release()
    return frames, fps


@st.cache_data(show_spinner=False)
def _load_video_bytes_cached(video_bytes: bytes, max_frames: int = 60, target_w: int = 480) -> tuple[list[np.ndarray], float]:
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_bytes)
            tmp_path = pathlib.Path(tmp.name)
        cap = cv2.VideoCapture(str(tmp_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        frames: list[np.ndarray] = []
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            if w > target_w:
                fr = cv2.resize(fr, (target_w, int(round(h * target_w / float(w)))))
            frames.append(fr)
        cap.release()
        return frames, fps
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def load_video_frames(video_path: pathlib.Path, max_frames: int = 60, target_w: int = 480) -> tuple[list[np.ndarray], float]:
    return _load_video_frames_cached(str(video_path), max_frames=max_frames, target_w=target_w)


def _build_animated_overlay_gif(
    frames: list[np.ndarray],
    phys: dict,
    eddy: np.ndarray,
    seam: np.ndarray,
    hsi: np.ndarray,
    spots: list[dict],
    obs_mask: np.ndarray,
    max_frames: int = 16,
    fps: int = 11,
) -> bytes:
    """Render an in-memory animated GIF with river motion, AR overlay, and drifting lure marker."""
    selected = frames[:max_frames] if len(frames) >= 2 else frames * 2
    n_fr = len(selected)
    gif_frames: list[Image.Image] = []

    for idx, fr in enumerate(selected):
        ov = render_cast_overlay(
            fr, phys["u_ms"], phys["v_ms"], phys["speed_ms"], eddy, seam, hsi, spots, obs_mask
        )
        if spots:
            s0 = spots[0]
            cx, cy = float(s0["cast_x"]), float(s0["cast_y"])
            tx, ty = float(s0["target_x"]), float(s0["target_y"])
            t = idx / max(1, n_fr - 1)
            lx = int(round(cx + (tx - cx) * t))
            ly = int(round(cy + (ty - cy) * t))
            cv2.line(ov, (int(round(cx)), int(round(cy))), (lx, ly), (0, 255, 160), 2, cv2.LINE_AA)
            cv2.circle(ov, (lx, ly), 9, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(ov, (lx, ly), 5, (0, 220, 255), -1, cv2.LINE_AA)

        rgb = cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)
        gif_frames.append(Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=256, dither=Image.Dither.NONE))

    buf = io.BytesIO()
    duration_ms = max(40, int(round(1000.0 / max(1, fps))))
    gif_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return buf.getvalue()


def main() -> None:
    st.title("HydroCast — River Hydraulics & Cast-Zone AI")
    st.caption("Measure surface river velocity from video, locate calm boulder eddies & current seams, and trace upstream cast points.")

    with st.sidebar:
        st.header("1. Video Source")
        source_options = [
            "Synthetic Stream (2 Boulders)",
            "Synthetic Rapid (Mixed Large & Small Boulders)",
            "Large River Channel (Wide 21m Reach Demo)",
            "Interactive Sandbox (Place Boulders & Tune Flow)",
            "Geul River (Zenodo Dataset)",
            "Ngwerere River (pyorc Dataset)",
        ]
        bodart_oblique_vid = ROOT / "data" / "bodart_6956608" / "02_dataset" / "07_oblique00" / "oblique00.mp4"
        bodart_oblique_grp = ROOT / "data" / "bodart_6956608" / "02_dataset" / "07_oblique00" / "GRP_oblique00.dat"
        if bodart_oblique_vid.exists():
            source_options.append("Bodart 07 River (Oblique Camera)")
        source_options.append("Upload Your Video (.mp4/.avi)")

        source_mode = st.radio("Select Source", source_options)
        uploaded = None
        if source_mode == "Upload Your Video (.mp4/.avi)":
            uploaded = st.file_uploader("Choose a river/stream clip", type=["mp4", "avi", "mov"])

        st.header("2. Inference & Target Species")
        deploy_mode = st.radio("Processing Mode", ["Offline Edge Mode (Fast)", "Online Heavy AI Mode"])
        if deploy_mode == "Online Heavy AI Mode":
            flow_options = [
                m
                for m in ("neuflow_v2", "raft", "dis_medium")
                if m == "dis_medium"
                or (ROOT / "data" / "models" / ("neuflow_mixed.onnx" if m == "neuflow_v2" else "raft.onnx")).exists()
            ]
        else:
            flow_options = ["dis_medium", "dis_fast", "farneback", "fft_lspiv"]
        method = st.selectbox("Optical Flow Engine", flow_options, index=0)

        v7_onnx = ROOT / "edge_model" / "hydronet_v7.onnx"
        v6_onnx = ROOT / "edge_model" / "hydronet_v6.onnx"
        v6_int8_onnx = ROOT / "edge_model" / "hydronet_v6_int8.onnx"
        v5_int8_onnx = ROOT / "edge_model" / "hydronet_v5_int8.onnx"
        v5_onnx = ROOT / "edge_model" / "hydronet_v5.onnx"
        v4_int8_onnx = ROOT / "edge_model" / "hydronet_v4_int8.onnx"
        v4_onnx = ROOT / "edge_model" / "hydronet_v4.onnx"
        v3_onnx = ROOT / "edge_model" / "hydronet_v3.onnx"
        v2_onnx = ROOT / "edge_model" / "hydronet.onnx"
        has_hydronet = any(
            p.exists() for p in (v7_onnx, v6_onnx, v6_int8_onnx, v5_int8_onnx, v5_onnx, v4_int8_onnx, v4_onnx, v3_onnx, v2_onnx)
        )
        is_dl_flow = method in ("neuflow_v2", "raft")
        if v7_onnx.exists():
            hn_label = "AI Flow Refinement (HydroNet v7)"
        elif v6_onnx.exists() or v6_int8_onnx.exists():
            hn_label = "AI Flow Refinement (HydroNet v6)"
        else:
            hn_label = "AI Flow Refinement (HydroNet v5)"
        use_hydronet = st.checkbox(
            hn_label,
            value=(v7_onnx.exists() or v6_onnx.exists()) and (not is_dl_flow),
            disabled=(not has_hydronet) or is_dl_flow,
        )

        ewasr_onnx = ROOT / "data" / "models" / "ewasr_lite_mastr1325_384x512.onnx"
        use_dl_seg = st.checkbox("AI Water/Bank Segmentation (eWaSR)", value=False, disabled=not ewasr_onnx.exists())

        species = st.selectbox(
            "Target Fish Species",
            list(SPECIES_PROFILES.keys()),
            format_func=lambda k: SPECIES_PROFILES[k].name,
        )
        use_glare = st.checkbox("Suppress Sun Glare", value=True)
        sim_glare = False
        if source_mode in (
            "Synthetic Stream (2 Boulders)",
            "Synthetic Rapid (Mixed Large & Small Boulders)",
            "Large River Channel (Wide 21m Reach Demo)",
            "Interactive Sandbox (Place Boulders & Tune Flow)",
        ):
            sim_glare = st.checkbox("Simulate Sun Glare (for filter testing)", value=False)
        use_stab = st.checkbox("Handheld Camera Stabilization", value=False)
        use_adaptive_stride = st.checkbox(
            "Adaptive Frame Stride (FB-Gated)",
            value=(source_mode in ("Geul River (Zenodo Dataset)", "Ngwerere River (pyorc Dataset)", "Upload Your Video (.mp4/.avi)")),
        )
        apply_qc_gating = st.checkbox("Gate HSI by Temporal QC Confidence", value=False)

        st.header("3. Perspective & Display")
        default_persp_idx = 3 if source_mode == "Bodart 07 River (Oblique Camera)" else 0
        persp_mode = st.radio(
            "Camera Geometry",
            [
                "Top-Down (Nadir)",
                "Oblique (Camera Height & Tilt)",
                "Oblique (4-Point Water Homography)",
                "Bodart Ground Control File (GRP_*.dat)",
            ],
            index=default_persp_idx,
        )
        mpp = 0.015
        cam_height_m, cam_tilt_deg, cam_vfov_deg = 4.0, 30.0, 45.0
        gcp_tl_x, gcp_tl_y, gcp_tr_x, gcp_tr_y = 0.25, 0.30, 0.75, 0.30
        gcp_br_x, gcp_br_y, gcp_bl_x, gcp_bl_y = 0.90, 0.88, 0.10, 0.88
        gcp_real_w, gcp_real_l = 6.0, 8.0
        uploaded_grp = None

        if persp_mode == "Top-Down (Nadir)":
            mpp = st.slider("Spatial Scale (meters / pixel)", min_value=0.005, max_value=0.050, value=0.015, step=0.005)
        elif persp_mode == "Oblique (Camera Height & Tilt)":
            cam_height_m = st.slider("Camera Height Above Water (m)", 1.0, 20.0, 4.0, 0.5)
            cam_tilt_deg = st.slider("Tilt Angle (deg, 90 = nadir)", 15.0, 90.0, 30.0, 1.0)
            cam_vfov_deg = st.slider("Vertical FOV (deg)", 30.0, 75.0, 45.0, 1.0)
        elif persp_mode == "Oblique (4-Point Water Homography)":
            gcp_real_w = st.number_input("Water Width (m)", min_value=0.5, max_value=100.0, value=6.0, step=0.5)
            gcp_real_l = st.number_input("Reach Length (m)", min_value=0.5, max_value=100.0, value=8.0, step=0.5)
            c_a, c_b = st.columns(2)
            gcp_tl_x = c_a.slider("Top-Left X (%)", 0.05, 0.48, 0.25, 0.01)
            gcp_tl_y = c_b.slider("Top-Left Y (%)", 0.05, 0.60, 0.30, 0.01)
            gcp_tr_x = c_a.slider("Top-Right X (%)", 0.52, 0.95, 0.75, 0.01)
            gcp_tr_y = c_b.slider("Top-Right Y (%)", 0.05, 0.60, 0.30, 0.01)
            gcp_bl_x = c_a.slider("Bottom-Left X (%)", 0.02, 0.48, 0.10, 0.01)
            gcp_bl_y = c_b.slider("Bottom-Left Y (%)", 0.50, 0.98, 0.88, 0.01)
            gcp_br_x = c_a.slider("Bottom-Right X (%)", 0.52, 0.98, 0.90, 0.01)
            gcp_br_y = c_b.slider("Bottom-Right Y (%)", 0.50, 0.98, 0.88, 0.01)
        elif persp_mode == "Bodart Ground Control File (GRP_*.dat)":
            uploaded_grp = st.file_uploader("Upload GRP_*.dat (optional for Bodart 07)", type=["dat", "txt"])

        drift_s = st.slider("Lure Drift Time (s)", min_value=0.5, max_value=4.0, value=1.5, step=0.5)
        top_k = st.slider("Top Cast Spots", min_value=1, max_value=5, value=3)
        display_mode = st.radio(
            "Display Mode",
            ["Animated (GIF)", "Static Image"],
            index=0,
        )
        display_width = st.slider("Display Width (px)", min_value=320, max_value=1200, value=720, step=40)
        st.header("4. Advanced Physics & Fallbacks")
        use_depth_hsi = st.checkbox("Include Depth Suitability in HSI", value=True)
        clarity_choice = st.selectbox(
            "Water Clarity (Depth Mode)",
            [
                "Auto-Detect",
                "Clear & Shallow (Stumpf RGB)",
                "Turbid / Shadowed (3D-FFT Waves + Manning)",
            ],
        )
        mean_depth_m = st.slider("Mean Reach Depth (m)", min_value=0.3, max_value=3.0, value=1.2, step=0.1)
        use_hybrid_obs = st.checkbox("Multi-Scale + Flow-Stagnation Rock Fallback", value=True)
        with st.expander("Manual Rock Override (if AI misses rocks)", expanded=False):
            obs_std_thresh = st.slider("Small-Rock Sensitivity (temporal std)", min_value=1.5, max_value=12.0, value=4.0, step=0.5)
            add_manual_rock = st.checkbox("Add Manual Boulder", value=False)
            mr_c1, mr_c2, mr_c3 = st.columns(3)
            manual_rx = mr_c1.number_input("Center X (%)", min_value=5, max_value=95, value=50, step=5)
            manual_ry = mr_c2.number_input("Center Y (%)", min_value=5, max_value=95, value=50, step=5)
            manual_rr = mr_c3.number_input("Radius (px)", min_value=5, max_value=80, value=20, step=5)
        run_3dfft = st.checkbox("3D-FFT Wind-Wave Separation", value=False)
        run_stillwater = st.checkbox("Stillwater & Relative Bathymetry", value=True)

    frames: list[np.ndarray] = []
    fps = 30.0
    obs_mask: np.ndarray | None = None
    synth_depth_m: np.ndarray | None = None

    if source_mode == "Synthetic Stream (2 Boulders)":
        bench = generate_synthetic_river_boulder(
            width=640, height=400, add_glare=sim_glare, seed=42, scenario="two_boulders"
        )
        frames = bench["frames"]
        fps = float(bench["fps"])
        mpp = float(bench["meters_per_pixel"])
        obs_mask = bench["obstacle_mask"]
        synth_depth_m = bench["gt_depth_m"]
    elif source_mode == "Synthetic Rapid (Mixed Large & Small Boulders)":
        bench = generate_synthetic_river_boulder(
            width=640, height=400, add_glare=sim_glare, seed=77, scenario="multi_scale_boulders"
        )
        frames = bench["frames"]
        fps = float(bench["fps"])
        mpp = float(bench["meters_per_pixel"])
        obs_mask = bench["obstacle_mask"]
        synth_depth_m = bench["gt_depth_m"]
    elif source_mode == "Large River Channel (Wide 21m Reach Demo)":
        bench = generate_synthetic_river_boulder(
            width=720,
            height=440,
            num_frames=30,
            meters_per_pixel=0.03,
            u_inf_ms=1.45,
            add_glare=sim_glare,
            seed=99,
            scenario="large_river",
        )
        frames = bench["frames"]
        fps = float(bench["fps"])
        mpp = float(bench["meters_per_pixel"])
        obs_mask = bench["obstacle_mask"]
        synth_depth_m = bench["gt_depth_m"]
    elif source_mode == "Interactive Sandbox (Place Boulders & Tune Flow)":
        if "sandbox_boulders" not in st.session_state:
            st.session_state["sandbox_boulders"] = [(32, 40, 32), (62, 62, 38)]
        with st.expander("Interactive Sandbox — Place Boulders & Tune Flow", expanded=True):
            sb_speed = st.slider("Mainstream Flow Speed (m/s)", min_value=0.4, max_value=2.5, value=1.25, step=0.05)
            sc_x, sc_y, sc_r = st.columns(3)
            new_bx = sc_x.slider("Boulder X (%)", min_value=10, max_value=90, value=48, step=2)
            new_by = sc_y.slider("Boulder Y (%)", min_value=15, max_value=85, value=32, step=2)
            new_br = sc_r.slider("Boulder Radius (px)", min_value=10, max_value=55, value=28, step=2)
            b_add, b_rand, b_undo, b_clr = st.columns(4)
            if b_add.button("+ Add Boulder"):
                st.session_state["sandbox_boulders"].append((int(new_bx), int(new_by), int(new_br)))
            if b_rand.button("+ Scatter 5 Mixed Rocks"):
                rng_sb = np.random.default_rng()
                for _ in range(5):
                    st.session_state["sandbox_boulders"].append(
                        (int(rng_sb.integers(14, 86)), int(rng_sb.integers(18, 82)), int(rng_sb.integers(10, 42)))
                    )
            if b_undo.button("Undo Last Rock") and st.session_state["sandbox_boulders"]:
                st.session_state["sandbox_boulders"].pop()
            if b_clr.button("Clear All Rocks"):
                st.session_state["sandbox_boulders"] = []
            st.caption(
                f"**{len(st.session_state['sandbox_boulders'])}** boulders active in Sandbox "
                "(flow moves left-to-right; add/remove rocks or clear all to see how HydroCast adapts)."
            )
        sb_boulders = [
            (bx / 100.0 * 640.0, by / 100.0 * 400.0, float(br))
            for bx, by, br in st.session_state["sandbox_boulders"]
        ]
        bench = generate_synthetic_river_boulder(
            width=640,
            height=400,
            num_frames=24,
            u_inf_ms=float(sb_speed),
            add_glare=sim_glare,
            seed=42,
            custom_boulders=sb_boulders,
        )
        frames = bench["frames"]
        fps = float(bench["fps"])
        mpp = float(bench["meters_per_pixel"])
        obs_mask = bench["obstacle_mask"]
        synth_depth_m = bench["gt_depth_m"]
    elif source_mode == "Geul River (Zenodo Dataset)":
        p = ROOT / "data" / "public" / "geul_hommerich_ortho.mp4"
        if p.exists():
            frames, fps = load_video_frames(p)
        else:
            st.warning("Run `python core/experiments/00_download_data.py` first to download public river samples.")
            return
    elif source_mode == "Ngwerere River (pyorc Dataset)":
        p = ROOT / "data" / "public" / "ngwerere_20191103.mp4"
        if p.exists():
            frames, fps = load_video_frames(p)
        else:
            st.warning("Run `python core/experiments/00_download_data.py` first to download public river samples.")
            return
    elif source_mode == "Bodart 07 River (Oblique Camera)":
        frames, fps = load_video_frames(bodart_oblique_vid, max_frames=30)
    elif uploaded is not None:
        try:
            frames, fps = _load_video_bytes_cached(uploaded.getvalue(), max_frames=60, target_w=480)
        except Exception as exc:
            st.error(f"Could not decode uploaded video ({exc}). Please try another .mp4/.avi clip.")
            return
    else:
        st.info("Upload a short river/stream clip or select a preset in the sidebar.")
        return

    if len(frames) < 2:
        st.error("Video must contain at least 2 valid frames.")
        return

    # Orthorectify oblique camera views onto top-down plane
    raw_first_frame = frames[0].copy()
    ortho_applied = False
    if persp_mode != "Top-Down (Nadir)" and synth_depth_m is None:
        fh, fw = frames[0].shape[:2]
        try:
            if persp_mode == "Oblique (Camera Height & Tilt)":
                H_i2w, _ = compute_tilt_homography(fw, fh, cam_height_m, cam_tilt_deg, cam_vfov_deg)
                ortho = orthorectify_frames(frames, H_i2w, out_width=480, max_out_height=360)
                frames = ortho["frames"]
                mpp = float(ortho["meters_per_pixel"])
                ortho_applied = True
            elif persp_mode == "Oblique (4-Point Water Homography)":
                pts4 = [
                    (gcp_tl_x * fw, gcp_tl_y * fh),
                    (gcp_tr_x * fw, gcp_tr_y * fh),
                    (gcp_br_x * fw, gcp_br_y * fh),
                    (gcp_bl_x * fw, gcp_bl_y * fh),
                ]
                cv2.polylines(raw_first_frame, [np.int32(pts4)], True, (0, 255, 0), 2, cv2.LINE_AA)
                H_i2w, _ = compute_4pt_homography(pts4, gcp_real_w, gcp_real_l)
                ortho = orthorectify_frames(
                    frames, H_i2w, world_bounds=(0.0, gcp_real_w, 0.0, gcp_real_l), out_width=480, max_out_height=360
                )
                frames = ortho["frames"]
                mpp = float(ortho["meters_per_pixel"])
                ortho_applied = True
            elif persp_mode == "Bodart Ground Control File (GRP_*.dat)":
                if uploaded_grp is not None:
                    H_i2w, _, bounds = load_bodart_grp_homography(uploaded_grp.read().decode("utf-8", errors="replace"), fw, fh, is_text=True)
                elif bodart_oblique_grp.exists():
                    H_i2w, _, bounds = load_bodart_grp_homography(bodart_oblique_grp, fw, fh, is_text=False)
                else:
                    raise ValueError("Please upload a GRP_*.dat file.")
                ortho = orthorectify_frames(frames, H_i2w, world_bounds=bounds, out_width=480, max_out_height=360)
                frames = ortho["frames"]
                mpp = float(ortho["meters_per_pixel"])
                ortho_applied = True
            obs_mask = None
        except Exception as exc:
            st.warning(f"Perspective calibration failed; using uniform scale ({exc})")

    half_width = max(240, display_width // 2)
    if ortho_applied:
        with st.expander(f"Perspective Calibration Applied (Scale = {mpp:.4f} m/pixel)", expanded=True):
            oc1, oc2 = st.columns(2)
            oc1.image(cv2.cvtColor(raw_first_frame, cv2.COLOR_BGR2RGB), caption="Original Oblique View", width=half_width)
            oc2.image(cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB), caption=f"Orthorectified Top-Down ({mpp:.4f} m/px)", width=half_width)

    pool = _get_pool()
    ai_obs_mask: np.ndarray | None = None
    if obs_mask is None:
        if use_dl_seg and ewasr_onnx.exists():
            seg_res = pool.get_ewasr(ewasr_onnx).segment(frames[0], camera_view="auto", frames_for_nadir=frames)
            ai_obs_mask = ~seg_res["water_mask"]
            obs_mask = ai_obs_mask
        else:
            obs_mask = detect_static_obstacles(frames, std_thresh=obs_std_thresh)

    with st.spinner("Analyzing river surface flow & locating cast targets..."):
        qc_pass_pct: float | None = None
        v7_conf_mean: float | None = None
        temporal_qc_weights: np.ndarray | None = None
        stride_arg: int | str = "auto" if use_adaptive_stride else 1
        if use_hydronet and (not is_dl_flow) and v7_onnx.exists():
            v7_res = pool.get_hydronet_v7(v7_onnx).refine_sequence(
                frames,
                base_method=method,
                fps=fps,
                meters_per_pixel=mpp,
                use_glare_filter=use_glare,
                use_stabilization=use_stab,
                max_pairs=12,
                stride=stride_arg,
                return_raw=True,
                static_mask=obs_mask,
                return_temporal_qc=(len(frames) >= 3),
            )
            raw_u, raw_v = v7_res["raw_u_ms"], v7_res["raw_v_ms"]
            u_ms, v_ms = v7_res["u_ms"], v7_res["v_ms"]
            display_fps = v7_res["cpu_fps"]
            if "qc_pass_pct" in v7_res:
                qc_pass_pct = float(v7_res["qc_pass_pct"])
            if "temporal_qc" in v7_res:
                temporal_qc_weights = v7_res["temporal_qc"]["weights"]
            if "conf_map" in v7_res:
                wm_c = ~obs_mask if obs_mask is not None and np.any(~obs_mask) else np.ones_like(u_ms, dtype=bool)
                v7_conf_mean = float(np.mean(v7_res["conf_map"][wm_c]))
        else:
            vel = compute_mean_velocity_field(
                frames,
                method=method,
                fps=fps,
                meters_per_pixel=mpp,
                use_glare_filter=use_glare,
                use_stabilization=use_stab,
                stride=stride_arg,
                static_mask=obs_mask,
                model_pool=pool,
                return_temporal_qc=(len(frames) >= 3),
            )
            raw_u, raw_v = vel["u_ms"], vel["v_ms"]
            u_ms, v_ms = raw_u, raw_v
            display_fps = vel["cpu_fps"]
            if "qc_pass_pct" in vel:
                qc_pass_pct = float(vel["qc_pass_pct"])
            if "temporal_qc" in vel:
                temporal_qc_weights = vel["temporal_qc"]["weights"]
            if use_hydronet and (not is_dl_flow):
                if v6_onnx.exists() or v6_int8_onnx.exists():
                    v6_path = v6_onnx if v6_onnx.exists() else v6_int8_onnx
                    v6_res = pool.get_hydronet_v6(v6_path).refine_sequence(
                        frames,
                        base_method=method,
                        fps=fps,
                        meters_per_pixel=mpp,
                        use_glare_filter=use_glare,
                        use_stabilization=use_stab,
                        max_pairs=12,
                    )
                    u_ms, v_ms = v6_res["u_ms"], v6_res["v_ms"]
                    display_fps = v6_res["cpu_fps"]
                elif v5_int8_onnx.exists():
                    u_ms, v_ms, _ = HydroNetV5ONNXRefiner(v5_int8_onnx).refine(
                        u_ms, v_ms, frames[0], frames[1], fps=fps, meters_per_pixel=mpp
                    )
                elif v5_onnx.exists():
                    u_ms, v_ms, _ = HydroNetV5ONNXRefiner(v5_onnx).refine(
                        u_ms, v_ms, frames[0], frames[1], fps=fps, meters_per_pixel=mpp
                    )
                elif v4_onnx.exists():
                    u_ms, v_ms, _ = HydroNetV4ONNXRefiner(v4_onnx).refine(
                        u_ms, v_ms, frames[0], frames[1], obs_mask, fps=fps, meters_per_pixel=mpp
                    )
                elif v4_int8_onnx.exists():
                    u_ms, v_ms, _ = HydroNetV4ONNXRefiner(v4_int8_onnx).refine(
                        u_ms, v_ms, frames[0], frames[1], obs_mask, fps=fps, meters_per_pixel=mpp
                    )
                elif v3_onnx.exists():
                    u_ms, v_ms, _ = HydroNetV3ONNXRefiner(v3_onnx).refine(
                        u_ms, v_ms, frames[0], obs_mask, fps=fps, meters_per_pixel=mpp
                    )
                elif v2_onnx.exists():
                    u_ms, v_ms, _ = HydroNetONNXRefiner(v2_onnx).refine(u_ms, v_ms, frames[0], obs_mask)
        obs_info: dict[str, object] | None = None
        if synth_depth_m is None and use_hybrid_obs:
            spd_pre = np.hypot(u_ms, v_ms)
            obs_info = detect_obstacles_multiscale_hybrid(
                frames,
                speed_ms=spd_pre,
                ai_obs_mask=ai_obs_mask,
                std_thresh=obs_std_thresh,
            )
            obs_mask = obs_info["obstacle_mask"]

        if add_manual_rock:
            fh_m, fw_m = frames[0].shape[:2]
            yy_m, xx_m = np.ogrid[:fh_m, :fw_m]
            cx_m = int(round(fw_m * (manual_rx / 100.0)))
            cy_m = int(round(fh_m * (manual_ry / 100.0)))
            obs_mask = obs_mask | (((xx_m - cx_m) ** 2 + (yy_m - cy_m) ** 2) <= int(manual_rr) ** 2)

        phys = compute_physics_fields(u_ms, v_ms, meters_per_pixel=mpp)
        eddy, seam = detect_eddy_and_seam_masks(
            phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs_mask
        )

        depth_map_m: np.ndarray | None = None
        depth_note: str = ""
        clarity_key = (
            "clear"
            if clarity_choice.startswith("Clear")
            else ("turbid" if clarity_choice.startswith("Turbid") else "auto")
        )
        if use_depth_hsi:
            valid_w = ~obs_mask
            if synth_depth_m is not None and np.any(valid_w):
                cur_mean = max(float(np.mean(synth_depth_m[valid_w])), 1e-4)
                depth_map_m = np.where(valid_w, synth_depth_m * (mean_depth_m / cur_mean), 0.0).astype(np.float32)
                depth_note = f"Using synthetic ground-truth bathymetry scaled to mean depth = {mean_depth_m:.1f} m."
            else:
                wave_d, wave_c = None, 0.0
                if (run_3dfft or clarity_key == "turbid") and len(frames) >= 8:
                    fh_d, fw_d = frames[0].shape[:2]
                    tw_d = 160
                    th_d = max(32, int(round(fh_d * tw_d / float(fw_d))))
                    small_d = [cv2.resize(f, (tw_d, th_d)) for f in frames[:128]]
                    sx_d = fw_d / float(tw_d)
                    sy_d = fh_d / float(th_d)
                    mean_u = float(np.mean(phys["u_ms"][valid_w])) if np.any(valid_w) else 0.0
                    mean_v = float(np.mean(phys["v_ms"][valid_w])) if np.any(valid_w) else 0.0
                    wd_res = estimate_depth_wave_dispersion(
                        small_d,
                        mean_u,
                        mean_v,
                        fps=fps,
                        meters_per_pixel=mpp * sx_d,
                        meters_per_pixel_y=mpp * sy_d,
                        max_frames=128,
                    )
                    if wd_res["reliable"]:
                        wave_d = float(wd_res["est_depth_m"])
                        wave_c = float(wd_res["depth_confidence"])
                td_res = estimate_turbid_depth_map(
                    frames[0],
                    phys["speed_ms"],
                    eddy,
                    obstacle_mask=obs_mask,
                    mean_depth_m=mean_depth_m,
                    wave_depth_m=wave_d,
                    wave_confidence=wave_c,
                    water_clarity=clarity_key,
                )
                depth_map_m = td_res["depth_map_m"]
                depth_note = str(td_res["note"])

        hsi = compute_habitat_suitability(
            phys["speed_ms"],
            phys["vorticity_s1"],
            phys["shear_s1"],
            obs_mask,
            species=species,
            depth_map_m=depth_map_m,
            depth_weight=0.22 if use_depth_hsi else 0.0,
        )
        if apply_qc_gating and temporal_qc_weights is not None:
            hsi = (hsi * temporal_qc_weights).astype(np.float32)
        spots = extract_cast_recommendations(
            hsi,
            phys["u_ms"],
            phys["v_ms"],
            obs_mask,
            top_k=top_k,
            drift_time_s=drift_s,
            meters_per_pixel=mpp,
            depth_map_m=depth_map_m,
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    valid = ~obs_mask
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    conf = compute_flow_confidence(g0, g1)

    mean_spd = float(np.mean(phys["speed_ms"][valid])) if np.any(valid) else 0.0
    eddy_pct = 100.0 * float(np.mean(eddy[valid])) if np.any(valid) else 0.0
    c1.metric("Processing FPS", f"{display_fps} FPS")
    c2.metric("Mean Flow Speed", f"{mean_spd:.2f} m/s")
    c3.metric("Eddy Coverage", f"{eddy_pct:.1f}%")
    c4.metric("Top Spot Score", f"{spots[0]['hsi_score'] if spots else 0:.0f}/100")
    c5.metric("Signal Confidence", f"{conf['mean_confidence']:.2f}")
    if qc_pass_pct is not None and v7_conf_mean is not None:
        st.caption(f"Observability Gate — WRAFT Temporal QC Pass: {qc_pass_pct:.1f}% | HydroNet Confidence: {v7_conf_mean:.2f}")
    elif qc_pass_pct is not None:
        st.caption(f"Observability Gate — WRAFT Temporal QC Pass: {qc_pass_pct:.1f}%")

    if conf["is_stillwater"]:
        st.warning("Mirror/still water detected: switching to bank structure, shade, and relative depth cues below.")
    if conf["glare_pct"] > 10.0:
        st.warning(f"Strong sun glare detected ({conf['glare_pct']:.1f}% saturated pixels). Keep Suppress Sun Glare enabled.")
    if obs_info is not None:
        if obs_info["missed_ai_warning"]:
            st.warning(
                f"AI segmentation may have missed rocks: Multi-scale + flow-stagnation fallback added "
                f"({obs_info['large_rock_count']} large, {obs_info['small_rock_count']} small, {obs_info['coverage_pct']}% coverage)."
            )
        else:
            st.caption(
                f"Detected obstacles: {obs_info['large_rock_count']} large boulders, {obs_info['small_rock_count']} small rocks "
                f"({obs_info['coverage_pct']}% coverage)."
            )

    if run_3dfft and len(frames) >= 8:
        with st.expander("3D-FFT Wind-Wave Separation", expanded=True):
            fh_3d, fw_3d = frames[0].shape[:2]
            tw_3d = 160
            th_3d = max(32, int(round(fh_3d * tw_3d / float(fw_3d))))
            small_frames = [cv2.resize(f, (tw_3d, th_3d)) for f in frames[:48]]
            sx_3d = fw_3d / float(tw_3d)
            sy_3d = fh_3d / float(th_3d)
            fft_res = estimate_current_3dfft(
                small_frames,
                fps=fps,
                meters_per_pixel=mpp * sx_3d,
                meters_per_pixel_y=mpp * sy_3d,
            )
            st.write(
                f"**Wind-Invariant Bulk Current:** `U_x = {fft_res['u_ms']:+.3f} m/s`, "
                f"`U_y = {fft_res['v_ms']:+.3f} m/s` | "
                f"**Spectral Quality:** `{fft_res['quality_score']:.2f}` | "
                f"**Wind-Wave Energy Ratio:** `{fft_res['wind_wave_energy_ratio']:.2f}`"
            )

    if run_stillwater:
        sw = analyze_stillwater_habitat(frames[0], obstacle_mask=obs_mask, top_k=top_k)
        with st.expander("Relative Bathymetry (Clear Shallow) & Stillwater Habitat", expanded=bool(conf["is_stillwater"])):
            sc1, sc2 = st.columns(2)
            sc1.image(sw["relative_depth"], caption=f"Stumpf RGB Relative Depth (Shadow={sw['shadow_pct']:.1f}%)", clamp=True, width=half_width)
            sc2.image(sw["stillwater_hsi"] / 100.0, caption="Stillwater Habitat Score (Cover + Shade + Drop-off)", clamp=True, width=half_width)

    overlay_bgr = render_cast_overlay(
        frames[0], phys["u_ms"], phys["v_ms"], phys["speed_ms"], eddy, seam, hsi, spots, obs_mask
    )
    st.subheader("Cast-Zone Overlay Map (Cyan = Eddy | Magenta = Current Seam | Yellow = Target & Cast Entry)")
    gif_bytes = None
    if display_mode == "Animated (GIF)":
        gif_bytes = _build_animated_overlay_gif(frames, phys, eddy, seam, hsi, spots, obs_mask)
        st.image(gif_bytes, width=display_width)
    else:
        st.image(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB), width=display_width)

    with st.expander("Lure Drift Simulator & Before / After AI Comparison", expanded=False):
        h_fr, w_fr = frames[0].shape[:2]
        if w_fr <= 18 or h_fr <= 18:
            st.info("Frame is too small for drift simulation.")
        else:
            ic1, ic2 = st.columns(2)
            max_x = max(9, w_fr - 9)
            max_y = max(9, h_fr - 9)
            def_x = int(np.clip(int(spots[0]["target_x"]) if spots else w_fr // 2, 8, max_x))
            def_y = int(np.clip(int(spots[0]["target_y"]) if spots else h_fr // 2, 8, max_y))
            pick_x = ic1.slider("Target X (px)", 8, max_x, def_x)
            pick_y = ic2.slider("Target Y (px)", 8, max_y, def_y)

            path_pts = trace_upstream_cast_path(
                target_x=float(pick_x),
                target_y=float(pick_y),
                u_ms=phys["u_ms"],
                v_ms=phys["v_ms"],
                obstacle_mask=obs_mask,
                drift_time_s=drift_s,
                meters_per_pixel=mpp,
                n_steps=12,
            )

            stream_vis = overlay_bgr.copy()
            for a, b in zip(path_pts[:-1], path_pts[1:]):
                cv2.line(stream_vis, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(stream_vis, (int(path_pts[-1][0]), int(path_pts[-1][1])), 6, (0, 255, 0), -1)

            raw_phys = compute_physics_fields(raw_u, raw_v, meters_per_pixel=mpp)
            b1, b2 = st.columns(2)
            b1.image(raw_phys["speed_ms"] / max(float(np.percentile(raw_phys["speed_ms"], 98)), 0.1), caption="Before: Raw Flow Speed", clamp=True, width=half_width)
            b2.image(cv2.cvtColor(stream_vis, cv2.COLOR_BGR2RGB), caption=f"After AI + Upstream Cast Point ({int(path_pts[-1][0])}, {int(path_pts[-1][1])})", width=half_width)

    _, png_buf = cv2.imencode(".png", overlay_bgr)
    if gif_bytes is not None:
        dl1, dl2 = st.columns(2)
        dl1.download_button("Download Animated GIF (.gif)", data=gif_bytes, file_name="hydrocast_overlay.gif", mime="image/gif")
        dl2.download_button("Download Static PNG (.png)", data=png_buf.tobytes(), file_name="hydrocast_overlay.png", mime="image/png")
    else:
        st.download_button("Download Static PNG (.png)", data=png_buf.tobytes(), file_name="hydrocast_overlay.png", mime="image/png")

    st.subheader("Recommended Cast Coordinates")
    prof = SPECIES_PROFILES[species]
    st.info(
        f"**Ecological Reference:** {prof.citation}\n\n"
        f"**Field Note:** {HSI_BIOLOGICAL_VALIDATION_STATUS['limitation']}"
    )
    if spots:
        table_rows = []
        for s in spots:
            row = {
                "Rank": f"#{s['rank']}",
                "HSI Score": s["hsi_score"],
                "Flow Speed (m/s)": s["local_speed_ms"],
                "Target (X, Y)": f"({s['target_x']}, {s['target_y']})",
                "Cast Entry (X, Y)": f"({s['cast_x']}, {s['cast_y']})",
            }
            if "est_depth_m" in s:
                row["Est. Depth (m)"] = s["est_depth_m"]
            table_rows.append(row)
        st.dataframe(table_rows, use_container_width=True)
        if use_depth_hsi and depth_note:
            st.caption(depth_note)
    else:
        st.info("No prominent resting pockets found with current parameters.")

    with st.expander("4-Layer Hydraulic Breakdown (Speed / Vorticity / Shear / HSI)", expanded=False):
        fig = render_physics_panel(frames[0], phys, eddy, seam, hsi, spots, obs_mask)
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Long Rocky River Reach Scanner (Stitch Multiple Clips)", expanded=False):
        st.caption(
            "For long boulder-packed river reaches that do not fit in a single camera frame: scan sequential segments, stitch them into one unified reach map, and rank the best spots across the entire river."
        )
        reach_mode = st.radio(
            "Reach Segment Source",
            ["Run 3-Segment Rocky Reach Demo", "Upload Multiple Sequential Clips"],
            horizontal=True,
        )
        reach_files = None
        if reach_mode == "Upload Multiple Sequential Clips":
            reach_files = st.file_uploader(
                "Select 2-5 sequential river clips", type=["mp4", "avi", "mov"], accept_multiple_files=True
            )
        try_auto_pano = st.checkbox("Attempt automatic panorama stitching (for overlapping clips)", value=False)
        if st.button("Analyze & Stitch Full Reach"):
            seg_inputs: list[dict[str, object]] = []
            if reach_mode == "Run 3-Segment Rocky Reach Demo":
                seg_inputs = generate_synthetic_long_reach(num_segments=3)
            elif reach_files:
                for idx_f, rf in enumerate(reach_files[:5], start=1):
                    s_frames, s_fps = _load_video_bytes_cached(rf.getvalue(), max_frames=24, target_w=360)
                    if len(s_frames) >= 2:
                        seg_inputs.append({"label": f"Reach {idx_f}: {rf.name[:18]}", "frames": s_frames, "fps": s_fps, "meters_per_pixel": mpp})

            if not seg_inputs:
                st.warning("Please upload at least 1 valid video or choose the 3-segment demo.")
            else:
                seg_overlays: list[np.ndarray] = []
                seg_labels: list[str] = []
                seg_results: list[dict[str, object]] = []
                for seg in seg_inputs:
                    sf = seg["frames"]
                    sfps = float(seg["fps"])
                    smpp = float(seg.get("meters_per_pixel", mpp))
                    if use_hydronet and (not is_dl_flow) and v7_onnx.exists():
                        svel = pool.get_hydronet_v7(v7_onnx).refine_sequence(
                            sf,
                            base_method=method,
                            fps=sfps,
                            meters_per_pixel=smpp,
                            use_glare_filter=use_glare,
                            use_stabilization=use_stab,
                            max_pairs=10,
                        )
                    else:
                        svel = compute_mean_velocity_field(
                            sf,
                            method=method,
                            fps=sfps,
                            meters_per_pixel=smpp,
                            use_glare_filter=use_glare,
                            use_stabilization=use_stab,
                            model_pool=pool,
                        )
                    su, sv = svel["u_ms"], svel["v_ms"]
                    sobs = seg.get("obstacle_mask")
                    if sobs is None:
                        sobs = detect_obstacles_multiscale_hybrid(sf, speed_ms=np.hypot(su, sv), std_thresh=obs_std_thresh)["obstacle_mask"]
                    sphys = compute_physics_fields(su, sv, meters_per_pixel=smpp)
                    seddy, sseam = detect_eddy_and_seam_masks(sphys["speed_ms"], sphys["vorticity_s1"], sphys["shear_s1"], sobs)
                    sdepth = seg.get("gt_depth_m")
                    if sdepth is None and use_depth_hsi:
                        sdepth = estimate_turbid_depth_map(
                            sf[0], sphys["speed_ms"], seddy, obstacle_mask=sobs, mean_depth_m=mean_depth_m, water_clarity=clarity_key
                        )["depth_map_m"]
                    shsi = compute_habitat_suitability(
                        sphys["speed_ms"], sphys["vorticity_s1"], sphys["shear_s1"], sobs,
                        species=species, depth_map_m=sdepth if use_depth_hsi else None, depth_weight=0.22 if use_depth_hsi else 0.0,
                    )
                    sspots = extract_cast_recommendations(
                        shsi, sphys["u_ms"], sphys["v_ms"], sobs, top_k=2, drift_time_s=drift_s, meters_per_pixel=smpp,
                        depth_map_m=sdepth if use_depth_hsi else None,
                    )
                    sov = render_cast_overlay(sf[0], sphys["u_ms"], sphys["v_ms"], sphys["speed_ms"], seddy, sseam, shsi, sspots, sobs)
                    seg_overlays.append(sov)
                    seg_labels.append(str(seg["label"]))
                    seg_results.append({"label": str(seg["label"]), "spots": sspots})

                pano_bgr = stitch_reach_overlays(seg_overlays, seg_labels, try_auto_stitch=try_auto_pano)
                st.image(cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2RGB), caption="Stitched Full-Reach Cast Map", width=display_width)
                global_top = rank_global_reach_spots(seg_results, top_k=5)
                if global_top:
                    st.dataframe(global_top, use_container_width=True)


if __name__ == "__main__":
    main()
