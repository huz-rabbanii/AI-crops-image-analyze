"""Train the v2 U-Net for leaf vs background segmentation on PlantVillage.

Example (after downloading PlantVillage's `segmented/` folder):

    python train.py --data-dir ./plantvillage_segmented --epochs 5 --batch-size 16

Outputs a checkpoint at `models/checkpoints/unet_leaf.pt` by default. Once that
file exists, `app.py` can use it (toggle in the sidebar) and
`analyzer.analyze(..., model_path=...)` will replace the ExG-based soil rule
with the model's vegetation mask.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.plantvillage import PlantVillageSegDataset, split_files
from models.unet import UNet


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1.0 - ((2 * inter + eps) / (denom + eps)).mean()


def combined_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    return 0.5 * bce + 0.5 * dice_loss(logits, target)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    n_batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += float(combined_loss(logits, y))
        pred = (torch.sigmoid(logits) > 0.5).float()
        inter = (pred * y).sum(dim=(1, 2, 3))
        union = ((pred + y) > 0).float().sum(dim=(1, 2, 3))
        iou = ((inter + 1e-6) / (union + 1e-6)).mean()
        total_iou += float(iou)
        n_batches += 1
    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_iou": total_iou / max(1, n_batches),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train v2 U-Net (leaf segmentation)")
    p.add_argument("--data-dir", required=True, help="PlantVillage segmented/ folder")
    p.add_argument("--out", default="models/checkpoints/unet_leaf.pt")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--limit", type=int, default=None,
                   help="Cap dataset size (useful for quick sanity runs)")
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default=None, help="cuda | cpu (auto if omitted)")
    args = p.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[train] device={device}")

    train_files, val_files = split_files(args.data_dir, limit=args.limit)
    print(f"[train] {len(train_files)} train / {len(val_files)} val images")

    train_ds = PlantVillageSegDataset(train_files, args.image_size, augment=True)
    val_ds = PlantVillageSegDataset(val_files, args.image_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    model = UNet(in_channels=3, base_channels=args.base_channels).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_iou = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = combined_loss(logits, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            running += float(loss)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running / max(1, len(train_loader))
        metrics = evaluate(model, val_loader, device)
        dt = time.time() - t0
        print(
            f"[epoch {epoch}] train_loss={train_loss:.4f} "
            f"val_loss={metrics['val_loss']:.4f} val_iou={metrics['val_iou']:.4f} "
            f"({dt:.1f}s)"
        )

        if metrics["val_iou"] > best_iou:
            best_iou = metrics["val_iou"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "base_channels": args.base_channels,
                    "image_size": args.image_size,
                    "val_iou": best_iou,
                },
                out_path,
            )
            print(f"[ckpt] saved {out_path} (val_iou={best_iou:.4f})")

    print(f"[done] best val_iou={best_iou:.4f} -> {out_path}")


if __name__ == "__main__":
    main()
