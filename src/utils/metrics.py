"""
utils/metrics.py
=================
Image quality metrics used to evaluate dehazing performance:

  - PSNR (Peak Signal-to-Noise Ratio): Measures pixel-level fidelity
    between the dehazed output and the ground-truth clear image.
    Higher PSNR = closer to the ground truth. Typically reported in dB.

  - SSIM (Structural Similarity Index): Measures perceptual similarity
    by comparing local patterns of luminance, contrast, and structure.
    Ranges from -1 to 1, where 1 means identical images.

Both metrics are computed on tensors in the range [0, 1].
"""

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """
    Compute the Peak Signal-to-Noise Ratio (PSNR) between two image
    batches.

    PSNR = 10 * log10(MAX^2 / MSE)

    Args:
        pred: Predicted (dehazed) images, shape (B, C, H, W), range [0,1]
        target: Ground-truth clear images, same shape as `pred`
        max_val: Maximum possible pixel value (1.0 for normalized images)

    Returns:
        A scalar tensor containing the mean PSNR (in dB) across the batch.
    """
    mse = F.mse_loss(pred, target, reduction="none")
    mse = mse.view(mse.size(0), -1).mean(dim=1)  # per-image MSE

    # Avoid log(0) -> add a tiny epsilon
    eps = 1e-10
    psnr_per_image = 10 * torch.log10((max_val ** 2) / (mse + eps))
    return psnr_per_image.mean()


def _gaussian_kernel(window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Create a 1D Gaussian kernel and return its outer product (2D)."""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = g.unsqueeze(0) * g.unsqueeze(1)  # outer product -> (W, W)
    return kernel_2d


def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11,
         max_val: float = 1.0) -> torch.Tensor:
    """
    Compute the Structural Similarity Index (SSIM) between two image
    batches using a Gaussian-weighted sliding window.

    SSIM(x, y) = [(2*mu_x*mu_y + C1)(2*sigma_xy + C2)] /
                 [(mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2)]

    Args:
        pred: Predicted (dehazed) images, shape (B, C, H, W), range [0,1]
        target: Ground-truth clear images, same shape as `pred`
        window_size: Size of the Gaussian window (default 11x11)
        max_val: Maximum possible pixel value (1.0 for normalized images)

    Returns:
        A scalar tensor containing the mean SSIM across the batch and
        channels.
    """
    device = pred.device
    channels = pred.size(1)

    kernel_2d = _gaussian_kernel(window_size).to(device)
    kernel = kernel_2d.expand(channels, 1, window_size, window_size)

    pad = window_size // 2

    mu_x = F.conv2d(pred, kernel, padding=pad, groups=channels)
    mu_y = F.conv2d(target, kernel, padding=pad, groups=channels)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv2d(target * target, kernel, padding=pad, groups=channels) - mu_y_sq
    sigma_xy = F.conv2d(pred * target, kernel, padding=pad, groups=channels) - mu_xy

    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))

    return ssim_map.mean()


if __name__ == "__main__":
    # Quick sanity test: identical images -> PSNR = inf-ish, SSIM = 1.0
    a = torch.rand(1, 3, 64, 64)
    b = a.clone()
    print("Identical images:")
    print(f"  PSNR: {psnr(a, b).item():.2f} dB")
    print(f"  SSIM: {ssim(a, b).item():.4f}")

    c = torch.rand(1, 3, 64, 64)
    print("\nRandom (different) images:")
    print(f"  PSNR: {psnr(a, c).item():.2f} dB")
    print(f"  SSIM: {ssim(a, c).item():.4f}")
