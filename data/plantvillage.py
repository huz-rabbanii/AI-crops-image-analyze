"""PlantVillage leaf-segmentation dataset.

The original PlantVillage dataset (spMohanty/PlantVillage-Dataset on GitHub)
ships three variants: `color/`, `grayscale/`, and `segmented/`. The
`segmented/` images already have the non-leaf background blacked out, so we
can derive a binary leaf mask cheaply: any non-black pixel is leaf.

Expected on-disk layout (point `--data-dir` at this folder):

    plantvillage/
        Apple___Apple_scab/*.JPG
        Apple___healthy/*.JPG
        ...
        Tomato___Target_Spot/*.JPG

Each JPG is treated as `image` and its derived leaf mask as `mask` (1 = leaf,
0 = background).

For real production work you would use proper ground-truth masks (e.g.,
Agriculture-Vision in v3). This loader is intentionally minimal and only
exists so v2 can demonstrate the U-Net + analyzer integration end to end.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _list_images(root: Path) -> list[Path]:
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def _derive_mask(rgb: np.ndarray, bg_threshold: int = 8) -> np.ndarray:
    """Treat near-black pixels as background (PlantVillage `segmented` style)."""
    return (rgb.max(axis=2) > bg_threshold).astype(np.uint8)


class PlantVillageSegDataset(Dataset):
    """Image / leaf-mask pairs derived from PlantVillage segmented JPGs."""

    def __init__(
        self,
        files: Sequence[Path],
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.files = list(files)
        self.image_size = int(image_size)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.files[idx]
        img = Image.open(path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        rgb = np.array(img, dtype=np.uint8)
        mask = _derive_mask(rgb)

        if self.augment:
            if random.random() < 0.5:
                rgb = rgb[:, ::-1, :].copy()
                mask = mask[:, ::-1].copy()
            if random.random() < 0.5:
                rgb = rgb[::-1, :, :].copy()
                mask = mask[::-1, :].copy()

        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(mask).unsqueeze(0).float()
        return x, y


def split_files(
    data_dir: str | Path,
    val_fraction: float = 0.1,
    seed: int = 42,
    limit: int | None = None,
) -> tuple[list[Path], list[Path]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    files = _list_images(root)
    if not files:
        raise RuntimeError(f"No images found under {root}")
    if limit is not None:
        files = files[: int(limit)]
    rng = random.Random(seed)
    rng.shuffle(files)
    n_val = max(1, int(len(files) * val_fraction))
    return files[n_val:], files[:n_val]


def iter_batches(loader: Iterable) -> Iterable:
    """Tiny helper for symmetry with `tqdm(loader)` in train.py."""
    yield from loader
