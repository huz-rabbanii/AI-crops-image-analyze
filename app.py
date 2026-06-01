"""Streamlit UI for crop health monitoring on RGB aerial / drone imagery.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from analyzer import CLASS_COLORS_BGR, CLASS_NAMES, AnalysisParams, analyze

DEFAULT_MODEL_PATH = "models/checkpoints/unet_leaf.pt"


st.set_page_config(
    page_title="Crop Health Monitor",
    page_icon="🌱",
    layout="wide",
)


# ----------------------------- Helpers ------------------------------------- #


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return buf.tobytes()


def class_legend_html() -> str:
    items = []
    for cid, name in CLASS_NAMES.items():
        b, g, r = CLASS_COLORS_BGR[cid]
        items.append(
            f"<span style='display:inline-flex;align-items:center;margin-right:14px;font-size:13px;'>"
            f"<span style='display:inline-block;width:14px;height:14px;border-radius:3px;"
            f"background:rgb({r},{g},{b});margin-right:6px;border:1px solid #333;'></span>{name}</span>"
        )
    return "<div style='margin:6px 0 10px 0;'>" + "".join(items) + "</div>"


# ----------------------------- Sidebar ------------------------------------- #


st.sidebar.title("⚙️ Analysis settings")

index_choice = st.sidebar.selectbox(
    "Vegetation index",
    options=["combo", "exg", "vari", "gli", "ngrdi"],
    index=0,
    help=(
        "RGB-only proxies for NDVI. 'combo' averages ExG, VARI, GLI and NGRDI for "
        "a more robust health score."
    ),
)

healthy_th = st.sidebar.slider(
    "Healthy threshold", 0.40, 0.80, 0.55, 0.01,
    help="Pixels with normalized health score ≥ this are classified as healthy.",
)
stressed_th = st.sidebar.slider(
    "Stressed threshold", 0.20, healthy_th - 0.01, 0.40, 0.01,
    help="Below healthy threshold and ≥ this → stressed; below this → unhealthy.",
)
soil_th = st.sidebar.slider(
    "Soil / bare cutoff (ExG)", -0.20, 0.30, 0.05, 0.01,
    help="Pixels with ExG below this are tagged as bare soil rather than vegetation.",
)
morph_k = st.sidebar.slider("Mask smoothing kernel (px)", 1, 21, 5, 2)
max_side = st.sidebar.slider("Resize cap (longest side, px)", 256, 2048, 1024, 64)

st.sidebar.markdown("---")
enable_zones = st.sidebar.checkbox("Show K-means management zones", value=True)
zone_k = st.sidebar.slider("Number of zones", 2, 8, 4, 1, disabled=not enable_zones)

st.sidebar.markdown("---")
st.sidebar.subheader("🧠 v2: U-Net vegetation mask")
ckpt_exists = Path(DEFAULT_MODEL_PATH).exists()
use_model = st.sidebar.checkbox(
    "Use trained U-Net if available",
    value=ckpt_exists,
    help=(
        "When a checkpoint at models/checkpoints/unet_leaf.pt exists, the U-Net's "
        "predicted vegetation mask replaces the ExG-based soil rule. "
        "Falls back to v1 CV automatically if the model is missing or fails to load."
    ),
)
model_path_input = st.sidebar.text_input(
    "Checkpoint path", value=DEFAULT_MODEL_PATH, disabled=not use_model
)
model_threshold = st.sidebar.slider(
    "Model mask threshold", 0.1, 0.9, 0.5, 0.05, disabled=not use_model
)
if use_model and not Path(model_path_input).exists():
    st.sidebar.warning(
        "No checkpoint found at that path — v1 CV fallback will be used. "
        "Train one with `python train.py --data-dir <plantvillage_segmented>`."
    )


# ----------------------------- Header -------------------------------------- #


st.title("🌱 Crop Health Monitoring & Field Anomaly Detection")
st.caption(
    "Upload an aerial / drone RGB image of a field. The app computes vegetation "
    "indices, segments unhealthy regions, and reports per-class field statistics. "
    "No model training required — a U-Net can be plugged in later."
)

uploaded = st.file_uploader(
    "Upload a field image (JPG / PNG / TIFF)",
    type=["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"],
)

if uploaded is None:
    st.info("👈 Adjust thresholds in the sidebar, then upload a field image to begin.")
    st.stop()


# ----------------------------- Analyze ------------------------------------- #


try:
    pil_img = Image.open(uploaded)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read image: {exc}")
    st.stop()

bgr = pil_to_bgr(pil_img)

params = AnalysisParams(
    index=index_choice,
    healthy_threshold=float(healthy_th),
    stressed_threshold=float(stressed_th),
    soil_exg_max=float(soil_th),
    morph_kernel=int(morph_k),
    enable_zoning=bool(enable_zones),
    zone_clusters=int(zone_k),
    max_side=int(max_side),
    model_path=(model_path_input if use_model else None),
    model_threshold=float(model_threshold),
)

with st.spinner("Analyzing field…"):
    result = analyze(bgr, params)

source_label = "U-Net (v2)" if result.vegetation_source == "unet" else "ExG threshold (v1)"
source_color = "#16a34a" if result.vegetation_source == "unet" else "#6b7280"
st.markdown(
    f"<div style='font-size:13px;margin-bottom:6px;'>Vegetation mask source: "
    f"<span style='color:{source_color};font-weight:600;'>{source_label}</span></div>",
    unsafe_allow_html=True,
)
st.markdown(class_legend_html(), unsafe_allow_html=True)


# ----------------------------- Visuals ------------------------------------- #


col1, col2 = st.columns(2)
with col1:
    st.subheader("Original")
    st.image(bgr_to_rgb(result.original_bgr), use_container_width=True)
with col2:
    st.subheader(f"Health heatmap ({index_choice.upper()})")
    st.image(bgr_to_rgb(result.heatmap_bgr), use_container_width=True,
             caption="Blue = low health, red/yellow = high health")

col3, col4 = st.columns(2)
with col3:
    st.subheader("Class overlay")
    st.image(bgr_to_rgb(result.overlay_bgr), use_container_width=True,
             caption="Healthy / stressed / unhealthy / soil")
with col4:
    st.subheader("Unhealthy regions (binary mask)")
    st.image(result.unhealthy_mask, use_container_width=True,
             caption="White = flagged unhealthy vegetation")

if result.zone_overlay_bgr is not None:
    st.subheader(f"Management zones (K = {zone_k})")
    st.image(
        bgr_to_rgb(result.zone_overlay_bgr),
        use_container_width=True,
        caption="K-means color zones for variable-rate management planning",
    )


# ----------------------------- Stats --------------------------------------- #


st.subheader("📊 Field health statistics")

stats = result.stats
pct = stats["class_percent"]
overall = stats["overall_health_score"]

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Overall health", f"{overall * 100:.1f}%")
m2.metric("Healthy", f"{pct['healthy']:.1f}%")
m3.metric("Stressed", f"{pct['stressed']:.1f}%")
m4.metric("Unhealthy", f"{pct['unhealthy']:.1f}%")
m5.metric("Soil / bare", f"{pct['soil/bare']:.1f}%")

with st.expander("Detailed stats (JSON)"):
    st.json(stats)


# ----------------------------- Downloads ----------------------------------- #


st.subheader("⬇️ Downloads")
d1, d2, d3, d4 = st.columns(4)
d1.download_button(
    "Heatmap PNG", data=encode_png(result.heatmap_bgr),
    file_name="health_heatmap.png", mime="image/png",
)
d2.download_button(
    "Overlay PNG", data=encode_png(result.overlay_bgr),
    file_name="class_overlay.png", mime="image/png",
)
d3.download_button(
    "Unhealthy mask PNG", data=encode_png(result.unhealthy_mask),
    file_name="unhealthy_mask.png", mime="image/png",
)
d4.download_button(
    "Stats JSON", data=json.dumps(stats, indent=2).encode("utf-8"),
    file_name="field_stats.json", mime="application/json",
)
