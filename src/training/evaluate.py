"""
training/evaluate.py
=====================
Evaluate a trained dehazing model on the test set and report
PSNR, SSIM, and inference speed. Also saves visual comparison images.

USAGE (from project root):

    # Evaluate the best Enhanced model
    python src/training/evaluate.py \
        --checkpoint checkpoints/best_enhanced.pth \
        --data_dir data/RESIDE \
        --model enhanced

    # Evaluate AOD-Net baseline
    python src/training/evaluate.py \
        --checkpoint checkpoints/best_aod.pth \
        --model aod

Output:
    results/test_metrics.json   -> JSON with mean PSNR, SSIM, speed
    results/test_<N>.png        -> side-by-side comparison images
"""

import os
import sys
import json
import time
import argparse

import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.aod_net import get_model
from src.data.dataset import DehazeDataset
from src.utils.metrics import psnr, ssim
from src.utils.visualization import save_comparison_image


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*55}")
    print(f"  Image Dehazing Evaluator")
    print(f"{'='*55}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Data dir   : {args.data_dir}")
    print(f"  Device     : {device}")
    print(f"{'='*55}\n")

    # ---- Load model ----
    model = get_model(args.model).to(device)
    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        trained_epoch = ckpt.get("epoch", "?")
        print(f"  Loaded checkpoint (epoch {trained_epoch})\n")
    else:
        print("  WARNING: No checkpoint found. Evaluating with random weights.\n")
    model.eval()

    # ---- Test dataset ----
    image_size = (args.image_size, args.image_size)
    test_ds = DehazeDataset(
        os.path.join(args.data_dir, "test"),
        image_size=image_size, augment=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"  Test samples: {len(test_ds)}\n")

    # ---- Evaluation loop ----
    all_psnr, all_ssim, all_times = [], [], []
    os.makedirs("results", exist_ok=True)

    for idx, (hazy, clear) in enumerate(test_loader):
        hazy = hazy.to(device)
        clear = clear.to(device)

        t0 = time.perf_counter()
        output = model(hazy)
        t1 = time.perf_counter()

        p = psnr(output, clear).item()
        s = ssim(output, clear).item()
        elapsed_ms = (t1 - t0) * 1000

        all_psnr.append(p)
        all_ssim.append(s)
        all_times.append(elapsed_ms)

        print(f"  [{idx+1:3d}/{len(test_ds)}] "
              f"PSNR: {p:.2f} dB  SSIM: {s:.4f}  "
              f"Time: {elapsed_ms:.1f} ms")

        # Save visual comparisons (all by default, or cap to --max_visuals)
        if idx < args.max_visuals:
            save_comparison_image(
                hazy[0], output[0], clear[0],
                save_path=f"results/test_{idx+1:03d}.png"
            )

    # ---- Summary ----
    mean_psnr = sum(all_psnr) / len(all_psnr)
    mean_ssim = sum(all_ssim) / len(all_ssim)
    mean_time = sum(all_times) / len(all_times)

    print(f"\n{'='*55}")
    print(f"  TEST SET RESULTS")
    print(f"  Mean PSNR : {mean_psnr:.2f} dB")
    print(f"  Mean SSIM : {mean_ssim:.4f}")
    print(f"  Mean time : {mean_time:.1f} ms/image")
    print(f"{'='*55}\n")

    # Save results JSON
    results = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "num_test_images": len(test_ds),
        "mean_psnr_db": round(mean_psnr, 4),
        "mean_ssim": round(mean_ssim, 6),
        "mean_inference_ms": round(mean_time, 2),
        "per_image_psnr": [round(v, 4) for v in all_psnr],
        "per_image_ssim": [round(v, 6) for v in all_ssim],
    }
    results_path = "results/test_metrics.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Metrics saved -> {results_path}")
    print(f"  Visual comparisons saved -> results/test_*.png\n")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate dehazing model on test set.")
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/best_enhanced.pth")
    parser.add_argument("--data_dir", type=str, default="data/RESIDE")
    parser.add_argument("--model", type=str, default="enhanced",
                        choices=["aod", "enhanced"])
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--max_visuals", type=int, default=12,
                        help="Max number of visual comparison images to save")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
