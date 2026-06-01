# 🌱 Crop Health Monitoring & Field Anomaly Detection

A computer-vision Streamlit app that takes an RGB aerial / drone image of a
crop field and returns:

- A **vegetation-index heatmap** (ExG, VARI, GLI, NGRDI, or a robust combo)
- A **segmented overlay** of healthy / stressed / unhealthy / bare-soil regions
- A binary **unhealthy mask** for problem areas
- **K-means management zones** for variable-rate planning
- A **field health report** (percent per class, mean indices, overall score)
- Downloadable PNGs and a JSON stats report

> v1 uses classical CV (no model training, no labels, no GPU). The pipeline is
> structured so a U-Net / DeepLabV3+ trained on Agriculture-Vision can later
> drop in behind the same `analyze()` interface without touching the UI.

---

## Why CV first, model later

RGB drone imagery has strong color signal for vegetation. Vegetation indices
(ExG, VARI, GLI, NGRDI) are well-established proxies for NDVI when no
near-infrared band is available, and they work on a single image with zero
training data. This makes v1:

- **Deployable today** — works on any RGB JPEG/PNG.
- **Explainable** — every pixel's class is traceable to thresholded indices.
- **A solid baseline** to compare a trained U-Net against later.

Roadmap fits the progression you described:

```
v1 (this repo): RGB indices + thresholding + K-means zoning  ✅
v2:            U-Net on PlantVillage / segmentation tutorial dataset
v3:            DeepLabV3+ on Agriculture-Vision (weed, waterway, double-plant, …)
v4:            FastAPI inference service behind this Streamlit UI
```

---

## Project layout

```
AI_crops_image_analyze/
├── app.py              # Streamlit UI
├── analyzer.py         # Pure-Python/NumPy/OpenCV analysis pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

```powershell
# from the project folder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

Then open the URL Streamlit prints (usually <http://localhost:8501>), upload
any RGB field image, and tune thresholds from the sidebar.

---

## Vegetation indices used

| Index | Formula | Notes |
|------|---------|------|
| ExG   | `2G − R − B`            | Excess Green; classic vegetation discriminator |
| VARI  | `(G − R) / (G + R − B)` | Visible Atmospherically Resistant Index |
| GLI   | `(2G − R − B) / (2G + R + B)` | Green Leaf Index; bounded |
| NGRDI | `(G − R) / (G + R)`     | Normalized Green-Red Difference Index |

The default `combo` mode averages all four (each normalized to `[-1, 1]`),
giving a more stable health score than any single index.

## Classification logic

After normalizing the chosen index to `[0, 1]`, each pixel is labeled:

| Class       | Rule |
|-------------|------|
| `soil/bare` | `ExG < soil_threshold` (mostly bare ground) |
| `unhealthy` | score `< stressed_threshold` and has greenness |
| `stressed`  | `stressed_threshold ≤ score < healthy_threshold` |
| `healthy`   | `score ≥ healthy_threshold` |

Morphological open + close cleans up speckle in the unhealthy mask.

---

## Tips for good results

- Use **top-down** drone imagery taken in **even daylight**; harsh shadows
  fool RGB indices.
- If the field looks too red/yellow in the heatmap, lower `healthy_threshold`.
- For very dense canopy, raise `soil cutoff` so shaded ground isn't counted
  as vegetation.
- Large images: keep the **Resize cap** at ~1024 for snappy UI; raise for
  final reports.

---

## Extending to U-Net (v2 sketch)

`analyzer.analyze()` returns an `AnalysisResult` with a `class_map`. To swap
in a trained segmentation model, replace `_classify_pixels` with a call that
runs inference on `image_bgr` and returns a same-shape `uint8` label map using
the same class IDs (`0 soil, 1 unhealthy, 2 stressed, 3 healthy`). Everything
downstream — overlays, stats, downloads, UI — keeps working unchanged.
