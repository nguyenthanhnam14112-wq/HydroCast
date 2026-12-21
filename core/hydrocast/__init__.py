"""HydroCast: Physics-informed surface velocimetry & hydraulic microhabitat mapping."""

from .dl_models import EWaSRWaterSegmenter, ModelSessionPool, NeuFlowV2Estimator, RaftONNXEstimator, get_model_pool, segment_nadir_water
from .evaluate import benchmark_against_ground_truth, bootstrap_ci
from .fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from .habitat_score import SPECIES_PROFILES, compute_habitat_suitability, extract_cast_recommendations, trace_upstream_cast_path
from .hydronet_infer import (
    HydroNetONNXRefiner,
    HydroNetV3ONNXRefiner,
    HydroNetV4ONNXRefiner,
    HydroNetV5ONNXRefiner,
    HydroNetV6ONNXRefiner,
    HydroNetV7ONNXRefiner,
)
from .optical_flow import compute_mean_velocity_field, compute_temporal_qc_weights, estimate_flow, select_adaptive_stride
from .preprocess import detect_static_obstacles, stabilize_frame_pair, stabilize_sequence, suppress_glare, suppress_glare_bgr
from .stillwater_bathymetry import (
    analyze_stillwater_habitat,
    compute_flow_confidence,
    estimate_relative_depth_stumpf,
)
from .synthetic_bench import generate_synthetic_river_boulder
from .visualize import render_cast_overlay, render_physics_panel, save_comparison_gif
from .wave_dispersion import estimate_current_3dfft, generate_wind_corrupted_stream

__all__ = [
    "EWaSRWaterSegmenter",
    "HydroNetONNXRefiner",
    "HydroNetV3ONNXRefiner",
    "HydroNetV4ONNXRefiner",
    "HydroNetV5ONNXRefiner",
    "HydroNetV6ONNXRefiner",
    "HydroNetV7ONNXRefiner",
    "ModelSessionPool",
    "NeuFlowV2Estimator",
    "RaftONNXEstimator",
    "SPECIES_PROFILES",
    "analyze_stillwater_habitat",
    "benchmark_against_ground_truth",
    "bootstrap_ci",
    "compute_flow_confidence",
    "compute_habitat_suitability",
    "compute_mean_velocity_field",
    "compute_physics_fields",
    "compute_temporal_qc_weights",
    "detect_eddy_and_seam_masks",
    "detect_static_obstacles",
    "estimate_current_3dfft",
    "estimate_flow",
    "estimate_relative_depth_stumpf",
    "extract_cast_recommendations",
    "generate_synthetic_river_boulder",
    "generate_wind_corrupted_stream",
    "get_model_pool",
    "render_cast_overlay",
    "render_physics_panel",
    "save_comparison_gif",
    "segment_nadir_water",
    "select_adaptive_stride",
    "stabilize_frame_pair",
    "stabilize_sequence",
    "suppress_glare",
    "suppress_glare_bgr",
    "trace_upstream_cast_path",
]
