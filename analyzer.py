"""Crop health analysis from RGB aerial / drone imagery.

This module implements a classical computer-vision pipeline that requires no
training data:

1. Compute RGB-based vegetation indices (ExG, VARI, GLI, NGRDI) -- proxies for
   NDVI when only visible-band imagery is available.
2. Build a healthy/stressed/unhealthy mask via per-pixel thresholds on a
   combined health score.
3. Optionally cluster the field into N color zones with K-means for management
   zoning.
4. Produce overlays and per-class statistics.

The public entry point is `analyze(image_bgr, params) -> AnalysisResult`.
A future U-Net / DeepLabV3+ model can replace `_classify_pixels` without
changing the rest of the pipeline or the Streamlit app.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from inference import predict_vegetation_mask


# ----------------------------- Parameters ---------------------------------- #


@dataclass
class AnalysisParams:
    """Tunable thresholds and options for the analysis pipeline."""

    # Which index drives the health score: "exg", "vari", "gli", "ngrdi", "combo"
    index: str = "combo"

    # Health score thresholds (after normalization to [0, 1])
    healthy_threshold: float = 0.55       # >= this -> healthy
    stressed_threshold: float = 0.40      # >= this and < healthy -> stressed
    # < stressed_threshold -> unhealthy / bare

    # Soil / non-vegetation guard: pixels with very low greenness are tagged
    # as "bare soil" regardless of score.
    soil_exg_max: float = 0.05            # ExG (normalized to [-1, 1]) below this -> soil

    # Morphology to clean up the unhealthy mask (in pixels).
    morph_kernel: int = 5

    # K-means zoning
    enable_zoning: bool = True
    zone_clusters: int = 4

    # Resize cap (longest side) for performance. None = no resize.
    max_side: Optional[int] = 1024

    # Optional v2 U-Net checkpoint. When provided and loadable, the model's
    # predicted vegetation mask replaces the ExG-based soil rule. Missing or
    # unloadable checkpoints silently fall back to v1 behavior.
    model_path: Optional[str] = None
    model_threshold: float = 0.5


# ----------------------------- Result struct ------------------------------- #


@dataclass
class AnalysisResult:
    """Bundle of arrays + stats returned by `analyze`."""

    original_bgr: np.ndarray              # H x W x 3, uint8
    health_score: np.ndarray              # H x W, float32 in [0, 1]
    class_map: np.ndarray                 # H x W, uint8: 0 soil, 1 unhealthy, 2 stressed, 3 healthy
    unhealthy_mask: np.ndarray            # H x W, uint8 {0, 255}
    heatmap_bgr: np.ndarray               # H x W x 3, uint8 (jet colormap of health_score)
    overlay_bgr: np.ndarray               # H x W x 3, uint8 (original + colored class overlay)
    zone_map: Optional[np.ndarray] = None # H x W, int32 cluster id, or None
    zone_overlay_bgr: Optional[np.ndarray] = None
    vegetation_source: str = "cv"  # "cv" (ExG threshold) or "unet"
    stats: dict = field(default_factory=dict)


# ----------------------------- Public API ---------------------------------- #


CLASS_NAMES = {0: "soil/bare", 1: "unhealthy", 2: "stressed", 3: "healthy"}

# BGR colors for class overlay
CLASS_COLORS_BGR = {
    0: (90, 90, 140),     # soil   -> muted brown/red
    1: (0, 0, 220),       # unhealthy -> red
    2: (0, 200, 255),     # stressed  -> amber
    3: (60, 200, 80),     # healthy   -> green
}


def analyze(image_bgr: np.ndarray, params: Optional[AnalysisParams] = None) -> AnalysisResult:
    """Run the full crop-health pipeline on an RGB aerial image (BGR ndarray)."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image passed to analyze()")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("analyze() expects a 3-channel BGR image")

    params = params or AnalysisParams()
    img = _maybe_resize(image_bgr, params.max_side)

    indices = _compute_indices(img)
    score = _health_score(indices, params.index)

    veg_mask = None
    vegetation_source = "cv"
    if params.model_path:
        veg_mask = predict_vegetation_mask(img, params.model_path, params.model_threshold)
        if veg_mask is not None:
            vegetation_source = "unet"

    class_map = _classify_pixels(score, indices["exg"], params, veg_mask=veg_mask)
    unhealthy_mask = _clean_mask((class_map == 1).astype(np.uint8) * 255, params.morph_kernel)

    heatmap = _heatmap(score)
    overlay = _class_overlay(img, class_map)

    zone_map = None
    zone_overlay = None
    if params.enable_zoning:
        zone_map = _kmeans_zones(img, params.zone_clusters)
        zone_overlay = _zone_overlay(img, zone_map)

    stats = _compute_stats(class_map, score, indices)

    return AnalysisResult(
        original_bgr=img,
        health_score=score,
        class_map=class_map,
        unhealthy_mask=unhealthy_mask,
        heatmap_bgr=heatmap,
        overlay_bgr=overlay,
        zone_map=zone_map,
        zone_overlay_bgr=zone_overlay,
        vegetation_source=vegetation_source,
        stats={**stats, "vegetation_source": vegetation_source},
    )


# ----------------------------- Internals ----------------------------------- #


def _maybe_resize(img: np.ndarray, max_side: Optional[int]) -> np.ndarray:
    if not max_side:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def _compute_indices(image_bgr: np.ndarray) -> dict:
    """Return dict of vegetation indices, each H x W float32 in roughly [-1, 1]."""
    bgr = image_bgr.astype(np.float32) / 255.0
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    eps = 1e-6

    # Excess Green (Woebbecke et al.) normalized to roughly [-1, 1].
    # Raw ExG = 2G - R - B in [-2, 2]; divide by 2.
    exg = (2.0 * g - r - b) / 2.0

    # Visible Atmospherically Resistant Index
    vari = (g - r) / (g + r - b + eps)
    vari = np.clip(vari, -1.0, 1.0)

    # Green Leaf Index
    gli = (2.0 * g - r - b) / (2.0 * g + r + b + eps)
    gli = np.clip(gli, -1.0, 1.0)

    # Normalized Green-Red Difference Index
    ngrdi = (g - r) / (g + r + eps)
    ngrdi = np.clip(ngrdi, -1.0, 1.0)

    return {"exg": exg, "vari": vari, "gli": gli, "ngrdi": ngrdi}


def _health_score(indices: dict, mode: str) -> np.ndarray:
    """Map a chosen index (or weighted combo) to a [0, 1] health score."""
    mode = (mode or "combo").lower()
    if mode == "combo":
        # Equal-weight combination of indices that are reasonably scaled in [-1, 1].
        raw = (indices["exg"] + indices["vari"] + indices["gli"] + indices["ngrdi"]) / 4.0
    elif mode in indices:
        raw = indices[mode]
    else:
        raise ValueError(f"Unknown index mode: {mode}")

    # Map [-1, 1] -> [0, 1]
    score = (raw + 1.0) / 2.0
    return np.clip(score, 0.0, 1.0).astype(np.float32)


def _classify_pixels(
    score: np.ndarray,
    exg: np.ndarray,
    p: AnalysisParams,
    veg_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-pixel labels: 0 soil, 1 unhealthy, 2 stressed, 3 healthy.

    If `veg_mask` (uint8 H x W, 1 = vegetation) is provided, it determines the
    soil-vs-vegetation split; otherwise the v1 ExG threshold is used.
    """
    class_map = np.zeros(score.shape, dtype=np.uint8)

    # Tier by score
    class_map[score >= p.stressed_threshold] = 2  # stressed (lower bound of vegetation)
    class_map[score >= p.healthy_threshold] = 3   # healthy

    # Below stressed threshold AND has some greenness -> unhealthy vegetation
    unhealthy = (score < p.stressed_threshold) & (exg >= p.soil_exg_max)
    class_map[unhealthy] = 1

    if veg_mask is not None:
        # Model-driven soil/vegetation split overrides ExG rule.
        soil = veg_mask.astype(bool) == False  # noqa: E712
    else:
        soil = exg < p.soil_exg_max
    class_map[soil] = 0
    return class_map


def _clean_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)
    return closed


def _heatmap(score: np.ndarray) -> np.ndarray:
    s8 = np.clip(score * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(s8, cv2.COLORMAP_JET)


def _class_overlay(img_bgr: np.ndarray, class_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colored = np.zeros_like(img_bgr)
    for cls_id, color in CLASS_COLORS_BGR.items():
        colored[class_map == cls_id] = color
    return cv2.addWeighted(img_bgr, 1.0 - alpha, colored, alpha, 0)


def _kmeans_zones(img_bgr: np.ndarray, k: int) -> np.ndarray:
    """K-means in Lab color space, returns H x W cluster id map."""
    k = max(2, min(int(k), 8))
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pixels = lab.reshape(-1, 3)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compactness, labels, _centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    return labels.reshape(img_bgr.shape[:2]).astype(np.int32)


def _zone_overlay(img_bgr: np.ndarray, zone_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    # Deterministic palette for up to 8 zones.
    palette = np.array(
        [
            (60, 200, 80),    # green
            (0, 200, 255),    # amber
            (0, 0, 220),      # red
            (255, 120, 80),   # cyan-blue
            (200, 60, 200),   # magenta
            (180, 180, 0),    # teal
            (90, 90, 140),    # brown
            (240, 240, 240),  # light gray
        ],
        dtype=np.uint8,
    )
    colored = palette[zone_map % len(palette)]
    return cv2.addWeighted(img_bgr, 1.0 - alpha, colored, alpha, 0)


def _compute_stats(class_map: np.ndarray, score: np.ndarray, indices: dict) -> dict:
    total = class_map.size
    counts = {name: int(np.sum(class_map == cid)) for cid, name in CLASS_NAMES.items()}
    pct = {name: round(100.0 * c / total, 2) for name, c in counts.items()}

    # Veg-only mean (exclude soil) when meaningful
    veg_mask = class_map > 0
    veg_pixels = int(veg_mask.sum())
    veg_mean_score = float(score[veg_mask].mean()) if veg_pixels else 0.0

    # Overall field health index = mean health score across the whole image
    overall_score = float(score.mean())

    return {
        "total_pixels": int(total),
        "class_counts": counts,
        "class_percent": pct,
        "vegetation_pixels": veg_pixels,
        "vegetation_mean_score": round(veg_mean_score, 4),
        "overall_health_score": round(overall_score, 4),
        "mean_indices": {name: round(float(arr.mean()), 4) for name, arr in indices.items()},
    }
