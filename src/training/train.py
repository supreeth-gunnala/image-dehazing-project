"""
training/train.py
==================
End-to-end training script for the Image Dehazing project.

USAGE (from the project root):

    # Train Enhanced model (recommended) on synthetic data
    python src/training/train.py

    # Train AOD-Net baseline
    python src/training/train.py --model aod

    # Train with custom settings
    python src/training/train.py \
        --data_dir data/RESIDE \
        --model enhanced \
        --epochs 50 \
        --batch_size 8 \
        --lr 1e-3 \
        --image_size 256 \
        --output_dir checkpoints

    # Resume from a checkpoint
    python src/training/train.py --resume checkpoints/best_enhanced.pth

After training, checkpoints are saved in the `checkpoints/` directory:
    checkpoints/
        best_<model_name>.pth   -> best model (by val PSNR)
        last_<model_name>.pth   -> final epoch model
        history_<model_name>.json -> per-epoch metrics log
"""

import os
import sys
import json
import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Project root on path so we can import src packages
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.aod_net import get_model
from src.data.dataset import DehazeDataset
from src.utils.metrics import psnr, ssim
from src.utils.visualization import plot_training_curves, save_comparison_image


# ---------------------------------------------------------------------------
# Loss: perceptual blend of MSE + SSIM (gives better visual quality than
# pure MSE, while remaining fast and differentiable)
# ---------------------------------------------------------------------------
class DehazeLoss(nn.Module):
    """
    Combined loss function:
        L = alpha * MSE(output, clear) + (1 - alpha) * (1 - SSIM(output, clear))

    MSE ensures pixel-level accuracy; SSIM encourages structural similarity.
    Using both gives visually crisper results than MSE alone.
    """
    def __init__(self, alpha: float = 0.84):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        loss_mse = self.mse(pred, target)
        loss_ssim = 1.0 - ssim(pred, target)
        return self.alpha * loss_mse + (1 - self.alpha) * loss_ssim


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device, epoch, total_epochs):
    model.train()
    total_loss = 0.0
    n_batches = len(loader)
    t0 = time.time()

    for batch_idx, (hazy, clear) in enumerate(loader):
        hazy = hazy.to(device)
        clear = clear.to(device)

        optimizer.zero_grad()
        output = model(hazy)
        loss = criterion(output, clear)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Progress print every 10 batches or at the end
        if (batch_idx + 1) % max(1, n_batches // 5) == 0 or (batch_idx + 1) == n_batches:
            elapsed = time.time() - t0
            print(f"  Epoch [{epoch}/{total_epochs}] "
                  f"Batch [{batch_idx + 1}/{n_batches}] "
                  f"Loss: {loss.item():.5f} "
                  f"Time: {elapsed:.1f}s")

    return total_loss / n_batches


# ---------------------------------------------------------------------------
# Validation epoch
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    n_batches = len(loader)

    for hazy, clear in loader:
        hazy = hazy.to(device)
        clear = clear.to(device)

        output = model(hazy)
        loss = criterion(output, clear)

        total_loss += loss.item()
        total_psnr += psnr(output, clear).item()
        total_ssim += ssim(output, clear).item()

    return (total_loss / n_batches,
            total_psnr / n_batches,
            total_ssim / n_batches)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def train(args):
    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Image Dehazing Trainer")
    print(f"{'='*60}")
    print(f"  Model      : {args.model.upper()}")
    print(f"  Device     : {device}")
    print(f"  Data dir   : {args.data_dir}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print(f"  Image size : {args.image_size}x{args.image_size}")
    print(f"{'='*60}\n")

    # ---- Datasets / Loaders ----
    image_size = (args.image_size, args.image_size)
    train_ds = DehazeDataset(
        os.path.join(args.data_dir, "train"),
        image_size=image_size, augment=True)
    val_ds = DehazeDataset(
        os.path.join(args.data_dir, "val"),
        image_size=image_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    print(f"  Train samples : {len(train_ds)}")
    print(f"  Val   samples : {len(val_ds)}\n")

    # ---- Model ----
    model = get_model(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}\n")

    # ---- Optimizer & Scheduler ----
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.999), weight_decay=1e-5)
    # Cosine annealing: smoothly reduces LR over training for a
    # stable, high-quality final model
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    criterion = DehazeLoss(alpha=0.84).to(device)

    # ---- Resume from checkpoint ----
    start_epoch = 1
    best_psnr = -float("inf")
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_psnr = ckpt.get("best_psnr", -float("inf"))
        print(f"  Resumed from '{args.resume}' (epoch {start_epoch - 1})\n")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    history = {
        "train_loss": [], "val_loss": [],
        "val_psnr": [], "val_ssim": []
    }

    # ---- Training loop ----
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} "
              f"(lr={scheduler.get_last_lr()[0]:.6f}) ---")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            epoch, args.epochs)

        val_loss, val_psnr_val, val_ssim_val = validate(
            model, val_loader, criterion, device)

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr_val)
        history["val_ssim"].append(val_ssim_val)

        print(f"\n  >> Train Loss: {train_loss:.5f} | "
              f"Val Loss: {val_loss:.5f} | "
              f"Val PSNR: {val_psnr_val:.2f} dB | "
              f"Val SSIM: {val_ssim_val:.4f}")

        # ---- Save best model ----
        if val_psnr_val > best_psnr:
            best_psnr = val_psnr_val
            best_path = os.path.join(
                args.output_dir, f"best_{args.model}.pth")
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_psnr": best_psnr,
                "val_ssim": val_ssim_val,
                "args": vars(args),
            }, best_path)
            print(f"  ** New best model saved -> {best_path} "
                  f"(PSNR={best_psnr:.2f} dB) **")

        # ---- Save last checkpoint ----
        last_path = os.path.join(
            args.output_dir, f"last_{args.model}.pth")
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_psnr": best_psnr,
            "args": vars(args),
        }, last_path)

        # ---- Save comparison image every N epochs ----
        if epoch % args.save_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                sample_hazy, sample_clear = next(iter(val_loader))
                sample_hazy = sample_hazy[:1].to(device)
                sample_clear = sample_clear[:1].to(device)
                sample_out = model(sample_hazy)
            save_comparison_image(
                sample_hazy[0], sample_out[0], sample_clear[0],
                save_path=f"results/epoch_{epoch:03d}_{args.model}.png"
            )

        # ---- Save training history ----
        hist_path = os.path.join(
            args.output_dir, f"history_{args.model}.json")
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)

    # ---- Plot & save training curves ----
    plot_training_curves(
        history,
        save_path=os.path.join("results", f"training_curves_{args.model}.png")
    )

    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Val PSNR: {best_psnr:.2f} dB")
    print(f"  Best model  : checkpoints/best_{args.model}.pth")
    print(f"  Curves saved: results/training_curves_{args.model}.png")
    print(f"{'='*60}\n")

    return history


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train image dehazing model (AOD-Net / Enhanced).")
    parser.add_argument("--data_dir", type=str, default="data/RESIDE",
                        help="Root data directory with train/val/test splits")
    parser.add_argument("--model", type=str, default="enhanced",
                        choices=["aod", "enhanced"],
                        help="Model architecture to train")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Initial learning rate")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Image resize dimension (square)")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader worker processes (0 = main process)")
    parser.add_argument("--output_dir", type=str, default="checkpoints",
                        help="Directory to save model checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument("--save_every", type=int, default=5,
                        help="Save visual comparison every N epochs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
