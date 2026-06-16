"""
data/prepare_dataset.py
========================
Helper script to organize a downloaded RESIDE-style dataset into the
folder structure expected by `DehazeDataset`:

    data/RESIDE/
        train/{hazy,clear}/
        val/{hazy,clear}/
        test/{hazy,clear}/

WHY THIS SCRIPT?
----------------
The RESIDE dataset (and its subsets: ITS, OTS, SOTS, etc.) is typically
distributed as separate folders for "hazy" and "clear" (a.k.a. "gt" /
"clear_images" / "original") images, often without a ready-made
train/val/test split. This script:

  1. Scans a source "hazy" folder and a source "clear" folder.
  2. Matches hazy images to their corresponding clear ground-truth image
     using the RESIDE naming convention (e.g., "1_1_0.9.png" -> "1.png").
  3. Splits the matched pairs into train/val/test sets (default ratio
     80/10/10).
  4. Copies (or symlinks) the matched files into the
     data/RESIDE/<split>/{hazy,clear}/ folders.

USAGE
-----
    python src/data/prepare_dataset.py \
        --hazy_dir /path/to/downloaded/hazy \
        --clear_dir /path/to/downloaded/clear \
        --output_dir data/RESIDE \
        --train_ratio 0.8 --val_ratio 0.1 \
        --max_images 2000        # optional: cap dataset size for speed
        --symlink                # optional: create symlinks instead of
                                  # copying (saves disk space)

If you don't have the RESIDE dataset yet, see the "Dataset" section in
the project README.md for download instructions.
"""

import os
import argparse
import random
import shutil

from dataset import _list_images, _extract_clear_id  # local import


def prepare_dataset(
    hazy_dir: str,
    clear_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    max_images: int = None,
    seed: int = 42,
    symlink: bool = False,
):
    """
    Organize raw hazy/clear images into train/val/test splits.

    Args:
        hazy_dir: Path to folder containing hazy images.
        clear_dir: Path to folder containing clear (ground-truth) images.
        output_dir: Path to the output dataset root (e.g., data/RESIDE).
        train_ratio: Fraction of pairs used for training.
        val_ratio: Fraction of pairs used for validation.
                   (test_ratio = 1 - train_ratio - val_ratio)
        max_images: Optional cap on total number of pairs (useful to
                    create a smaller dataset for quick experiments).
        seed: Random seed for reproducible shuffling/splitting.
        symlink: If True, create symbolic links instead of copying files
                 (saves disk space, but requires the source files to
                 remain in place).
    """
    hazy_files = _list_images(hazy_dir)
    clear_files = _list_images(clear_dir)

    clear_lookup = {}
    for f in clear_files:
        name, _ext = os.path.splitext(f)
        clear_lookup[name] = f

    pairs = []
    for hf in hazy_files:
        clear_id = _extract_clear_id(hf)
        if clear_id in clear_lookup:
            pairs.append((hf, clear_lookup[clear_id]))

    if not pairs:
        raise RuntimeError(
            "No matching hazy/clear pairs found. Check your input folders "
            "and the RESIDE naming convention."
        )

    random.seed(seed)
    random.shuffle(pairs)

    if max_images is not None:
        pairs = pairs[:max_images]

    n_total = len(pairs)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    for split_name, split_pairs in splits.items():
        hazy_out = os.path.join(output_dir, split_name, "hazy")
        clear_out = os.path.join(output_dir, split_name, "clear")
        os.makedirs(hazy_out, exist_ok=True)
        os.makedirs(clear_out, exist_ok=True)

        for hf, cf in split_pairs:
            src_hazy = os.path.join(hazy_dir, hf)
            src_clear = os.path.join(clear_dir, cf)
            dst_hazy = os.path.join(hazy_out, hf)
            dst_clear = os.path.join(clear_out, cf)

            _place_file(src_hazy, dst_hazy, symlink)
            _place_file(src_clear, dst_clear, symlink)

        print(f"[{split_name}] {len(split_pairs)} pairs -> "
              f"{hazy_out} & {clear_out}")

    print(f"\nDone. Total pairs processed: {n_total}")


def _place_file(src: str, dst: str, symlink: bool):
    """Copy or symlink `src` to `dst`, skipping if `dst` already exists."""
    if os.path.exists(dst):
        return
    if symlink:
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare RESIDE-style dataset into train/val/test splits."
    )
    parser.add_argument("--hazy_dir", type=str, required=True,
                         help="Path to folder with hazy images")
    parser.add_argument("--clear_dir", type=str, required=True,
                         help="Path to folder with clear/ground-truth images")
    parser.add_argument("--output_dir", type=str, default="data/RESIDE",
                         help="Output dataset root directory")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_images", type=int, default=None,
                         help="Optional cap on number of image pairs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symlink", action="store_true",
                         help="Create symlinks instead of copying files")
    args = parser.parse_args()

    prepare_dataset(
        hazy_dir=args.hazy_dir,
        clear_dir=args.clear_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        max_images=args.max_images,
        seed=args.seed,
        symlink=args.symlink,
    )


if __name__ == "__main__":
    main()
