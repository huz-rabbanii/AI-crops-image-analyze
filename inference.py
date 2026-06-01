"""Optional U-Net inference for the v2 vegetation mask.

Torch is imported lazily so v1 (CV-only) keeps working without PyTorch
installed. The public function `predict_vegetation_mask` returns a uint8
H x W mask aligned with the input image, or None if the model cannot be
loaded for any reason (file missing, torch missing, load error).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np


logger = logging.getLogger(__name__)

# Cache loaded models so repeated analyze() calls in Streamlit are fast.
_MODEL_CACHE: dict = {}


def _load_model(model_path: Path):
    """Lazy-import torch and load a UNet checkpoint. Returns (model, cfg, device)."""
    import torch  # noqa: WPS433 (lazy import is intentional)

    from models.unet import UNet  # noqa: WPS433

    key = str(model_path.resolve())
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    ckpt = torch.load(model_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
        base_channels = int(ckpt.get("base_channels", 32))
        image_size = int(ckpt.get("image_size", 256))
    else:
        # Allow raw state_dict checkpoints with default hyperparams.
        state = ckpt
        base_channels = 32
        image_size = 256

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, base_channels=base_channels).to(device)
    model.load_state_dict(state)
    model.eval()

    cfg = {"image_size": image_size, "base_channels": base_channels}
    _MODEL_CACHE[key] = (model, cfg, device)
    return model, cfg, device


def predict_vegetation_mask(
    image_bgr: np.ndarray,
    model_path: str | Path,
    threshold: float = 0.5,
) -> Optional[np.ndarray]:
    """Run the U-Net on a BGR image and return a {0,1} H x W vegetation mask.

    Returns None on any failure -- caller should fall back to the v1 CV rule.
    """
    path = Path(model_path)
    if not path.exists():
        logger.info("U-Net checkpoint not found at %s; using CV fallback.", path)
        return None

    try:
        import torch  # noqa: WPS433
        import torch.nn.functional as F  # noqa: WPS433
    except Exception as exc:  # noqa: BLE001
        logger.warning("torch unavailable (%s); using CV fallback.", exc)
        return None

    try:
        model, cfg, device = _load_model(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load U-Net checkpoint %s: %s", path, exc)
        return None

    # BGR -> RGB float tensor [1, 3, H, W] normalized to [0, 1].
    rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    img_size = int(cfg["image_size"])

    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()
    tensor = F.interpolate(tensor, size=(img_size, img_size), mode="bilinear", align_corners=False)
    tensor = tensor.to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits)
        probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
        mask = (probs[0, 0] > float(threshold)).to(torch.uint8).cpu().numpy()

    return mask
