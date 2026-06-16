"""
data/generate_synthetic_dataset.py
===================================
Generates a small SYNTHETIC hazy/clear dataset for quick testing,
demos, and development WITHOUT needing to download the full RESIDE
dataset.

It works by:
  1. Creating (or using existing) simple "clear" images - either
     procedurally generated colorful scenes (gradients, shapes) or
     real images you place in a source folder.
  2. Applying the Atmospheric Scattering Model (see
     utils/atmospheric_scattering_model.py) with randomized depth maps,
     atmospheric light, and scattering coefficients to synthesize
     realistic hazy counterparts.

This lets a beginner run the ENTIRE pipeline (training, validation,
testing, inference, web app) within minutes on a laptop, before
scaling up to the full RESIDE dataset for better results.

USAGE
-----
    python src/data/generate_synthetic_dataset.py \
        --output_dir data/RESIDE \
        --num_train 100 --num_val 20 --num_test 10 \
        --image_size 256

This will populate:
    data/RESIDE/train/{hazy,clear}/
    data/RESIDE/val/{hazy,clear}/
    data/RESIDE/test/{hazy,clear}/
with `num_train` / `num_val` / `num_test` paired images respectively.
"""

import os
import sys
import argparse

import numpy as np
from PIL import Image

# Allow running this script directly: add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.atmospheric_scattering_model import apply_haze


def _generate_clear_scene(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Procedurally generate a simple synthetic "clear scene" image
    consisting of a sky gradient, a "ground" gradient, and a few
    randomly placed colored rectangles (simulating buildings/objects).

    This avoids requiring any external image files for a basic demo.

    Returns:
        Float numpy array in [0, 1], shape (size, size, 3).
    """
    img = np.zeros((size, size, 3), dtype=np.float32)

    # Sky gradient (top half): light blue -> white
    horizon = size // 2
    sky_top = np.array([0.4, 0.6, 0.9])
    sky_bottom = np.array([0.8, 0.85, 0.95])
    for y in range(horizon):
        t = y / max(horizon - 1, 1)
        img[y, :, :] = (1 - t) * sky_top + t * sky_bottom

    # Ground gradient (bottom half): darker green/brown
    ground_top = np.array([0.45, 0.55, 0.35])
    ground_bottom = np.array([0.25, 0.3, 0.2])
    for y in range(horizon, size):
        t = (y - horizon) / max(size - horizon - 1, 1)
        img[y, :, :] = (1 - t) * ground_top + t * ground_bottom

    # Add a few random colored rectangles ("buildings"/"objects")
    n_shapes = rng.integers(3, 7)
    for _ in range(n_shapes):
        w = rng.integers(size // 12, size // 4)
        h = rng.integers(size // 8, size // 2)
        x0 = rng.integers(0, size - w)
        y0 = rng.integers(horizon - h // 2, horizon + 5)
        y0 = max(0, min(y0, size - h))
        color = rng.uniform(0.2, 0.8, size=3)
        img[y0:y0 + h, x0:x0 + w, :] = color

    return np.clip(img, 0, 1)


def _generate_depth_map(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate a synthetic normalized depth map [0,1]. Far objects (top of
    image / sky) have higher depth values; near objects (bottom) have
    lower depth values. Adds slight random noise for variation.
    """
    base = np.tile(np.linspace(1.0, 0.0, size).reshape(size, 1), (1, size))
    noise = rng.normal(0, 0.03, size=(size, size))
    depth = np.clip(base + noise, 0, 1)
    return depth.astype(np.float32)


def generate_synthetic_dataset(output_dir: str, num_train: int = 100,
                                 num_val: int = 20, num_test: int = 10,
                                 image_size: int = 256, seed: int = 42):
    """
    Generate a synthetic paired hazy/clear dataset and write it to disk
    in the expected RESIDE-style folder structure.

    Args:
        output_dir: Root output directory (e.g., "data/RESIDE")
        num_train: Number of training image pairs to generate
        num_val: Number of validation image pairs to generate
        num_test: Number of test image pairs to generate
        image_size: Width/height (in pixels) of generated square images
        seed: Random seed for reproducibility
    """
    rng = np.random.default_rng(seed)

    splits = {"train": num_train, "val": num_val, "test": num_test}
    total = sum(splits.values())
    counter = 0

    for split_name, n in splits.items():
        hazy_dir = os.path.join(output_dir, split_name, "hazy")
        clear_dir = os.path.join(output_dir, split_name, "clear")
        os.makedirs(hazy_dir, exist_ok=True)
        os.makedirs(clear_dir, exist_ok=True)

        for i in range(n):
            clear = _generate_clear_scene(image_size, rng)
            depth = _generate_depth_map(image_size, rng)

            # Randomize haze parameters for variety
            atmospheric_light = rng.uniform(0.7, 0.95)
            beta = rng.uniform(0.8, 2.0)

            hazy = apply_haze(clear, depth,
                               atmospheric_light=atmospheric_light, beta=beta)

            clear_img = Image.fromarray((clear * 255).astype(np.uint8))
            hazy_img = Image.fromarray((hazy * 255).astype(np.uint8))

            filename = f"{i:04d}.png"
            clear_img.save(os.path.join(clear_dir, filename))
            hazy_img.save(os.path.join(hazy_dir, filename))

            counter += 1
            if counter % 20 == 0 or counter == total:
                print(f"Generated {counter}/{total} image pairs...")

    print(f"\nSynthetic dataset created at: {output_dir}")
    print(f"  train: {num_train} pairs")
    print(f"  val:   {num_val} pairs")
    print(f"  test:  {num_test} pairs")
    print("\nNOTE: This synthetic dataset is for QUICK TESTING/DEMOS only. "
          "For real research-quality results, download and use the actual "
          "RESIDE dataset (see README.md).")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a small synthetic hazy/clear dataset for demos."
    )
    parser.add_argument("--output_dir", type=str, default="data/RESIDE")
    parser.add_argument("--num_train", type=int, default=100)
    parser.add_argument("--num_val", type=int, default=20)
    parser.add_argument("--num_test", type=int, default=10)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_synthetic_dataset(
        output_dir=args.output_dir,
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        image_size=args.image_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
