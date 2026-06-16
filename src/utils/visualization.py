"""
utils/visualization.py
=======================
Helper functions for visualizing dehazing results: side-by-side
comparisons of hazy input, model output, and ground truth, plus simple
training-curve plotting.
"""

import os
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for headless servers)
import matplotlib.pyplot as plt
import torch


def tensor_to_image(tensor: torch.Tensor):
    """
    Convert a (C, H, W) tensor in [0, 1] to a (H, W, C) numpy array
    suitable for matplotlib/PIL display.
    """
    if tensor.dim() == 4:  # batch dimension present -> take first image
        tensor = tensor[0]
    img = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return img


def save_comparison_image(hazy: torch.Tensor, output: torch.Tensor,
                            clear: torch.Tensor = None, save_path: str = "comparison.png",
                            titles=None):
    """
    Save a side-by-side comparison figure: Hazy Input | Model Output |
    (optional) Ground Truth.

    Args:
        hazy: Hazy input image tensor, shape (C, H, W) or (1, C, H, W)
        output: Dehazed output image tensor, same shape as `hazy`
        clear: Optional ground-truth clear image tensor
        save_path: File path to save the resulting figure (PNG)
        titles: Optional list of subplot titles
    """
    images = [tensor_to_image(hazy), tensor_to_image(output)]
    default_titles = ["Hazy Input", "Dehazed Output"]

    if clear is not None:
        images.append(tensor_to_image(clear))
        default_titles.append("Ground Truth")

    if titles is None:
        titles = default_titles

    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, save_path: str = "training_curves.png"):
    """
    Plot training/validation loss and metric curves over epochs.

    Args:
        history: Dictionary with keys such as 'train_loss', 'val_loss',
                 'val_psnr', 'val_ssim', each mapping to a list of
                 per-epoch values.
        save_path: Where to save the resulting figure (PNG).
    """
    n_plots = 0
    if "train_loss" in history or "val_loss" in history:
        n_plots += 1
    if "val_psnr" in history:
        n_plots += 1
    if "val_ssim" in history:
        n_plots += 1
    n_plots = max(n_plots, 1)

    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    idx = 0
    if "train_loss" in history or "val_loss" in history:
        ax = axes[idx]
        if "train_loss" in history:
            ax.plot(history["train_loss"], label="Train Loss")
        if "val_loss" in history:
            ax.plot(history["val_loss"], label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Loss Curve")
        ax.legend()
        ax.grid(alpha=0.3)
        idx += 1

    if "val_psnr" in history:
        ax = axes[idx]
        ax.plot(history["val_psnr"], label="Val PSNR (dB)", color="green")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title("Validation PSNR")
        ax.legend()
        ax.grid(alpha=0.3)
        idx += 1

    if "val_ssim" in history:
        ax = axes[idx]
        ax.plot(history["val_ssim"], label="Val SSIM", color="orange")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("SSIM")
        ax.set_title("Validation SSIM")
        ax.legend()
        ax.grid(alpha=0.3)
        idx += 1

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
