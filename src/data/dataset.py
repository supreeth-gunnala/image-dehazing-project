"""
data/dataset.py
================
PyTorch Dataset classes for loading hazy/clear image pairs from the
RESIDE dataset (or any similarly structured paired hazy-clear dataset).

Expected directory structure:

    data/RESIDE/
        train/
            hazy/    -> hazy input images
            clear/   -> corresponding ground-truth clear images
        val/
            hazy/
            clear/
        test/
            hazy/
            clear/

The hazy and clear images for a given sample should share a common
identifying prefix in their filenames so they can be matched. For the
RESIDE ITS/OTS subsets, hazy filenames often look like:

    1_1_0.90.png   (clear image id = 1, with various haze parameters)

while the clear image is simply:

    1.png

The `DehazeDataset` class below supports both:
  (a) Identical filenames in both folders (simplest case), and
  (b) RESIDE-style naming where the hazy filename is "<id>_<...>.png"
      and the clear filename is "<id>.png" or "<id>.jpg".

If your dataset uses identical filenames for hazy/clear pairs, no
special handling is needed.
"""

import os
import re
from typing import Optional, Callable, List, Tuple

from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


# Common image file extensions we will look for
IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def _list_images(folder: str) -> List[str]:
    """Return a sorted list of image filenames in `folder`."""
    if not os.path.isdir(folder):
        return []
    return sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(IMG_EXTENSIONS)
    ])


def _extract_clear_id(hazy_filename: str) -> str:
    """
    Extract the "clear image id" from a RESIDE-style hazy filename.

    Example:
        "1_1_0.90.png" -> "1"
        "0023_0.8_0.2.jpg" -> "0023"

    If the filename doesn't follow the "<id>_..." pattern, the function
    returns the filename without its extension (assumes identical
    filenames in both folders).
    """
    name, _ext = os.path.splitext(hazy_filename)
    match = re.match(r"^([A-Za-z0-9]+)_", name)
    if match:
        return match.group(1)
    return name


class DehazeDataset(Dataset):
    """
    A PyTorch Dataset that returns (hazy_image, clear_image) tensor pairs.

    Args:
        root_dir: Path to a split directory containing 'hazy/' and
                   'clear/' sub-folders (e.g., "data/RESIDE/train").
        image_size: Tuple (H, W) to which all images are resized. Using a
                    fixed size allows efficient batching.
        augment: If True, apply simple data augmentation (random
                 horizontal flip) -- typically enabled for training only.
        transform: Optional custom torchvision transform. If provided,
                   overrides the default resize/augment/ToTensor pipeline.
    """

    def __init__(
        self,
        root_dir: str,
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        transform: Optional[Callable] = None,
    ):
        self.hazy_dir = os.path.join(root_dir, "hazy")
        self.clear_dir = os.path.join(root_dir, "clear")
        self.image_size = image_size
        self.augment = augment

        hazy_files = _list_images(self.hazy_dir)
        clear_files = _list_images(self.clear_dir)

        if len(hazy_files) == 0:
            raise FileNotFoundError(
                f"No images found in '{self.hazy_dir}'. "
                f"Please check the dataset path and structure."
            )

        # Build a lookup: clear_id -> clear filename
        clear_lookup = {}
        for f in clear_files:
            name, _ext = os.path.splitext(f)
            clear_lookup[name] = f

        # Build matched pairs
        self.pairs: List[Tuple[str, str]] = []
        for hf in hazy_files:
            clear_id = _extract_clear_id(hf)
            if clear_id in clear_lookup:
                self.pairs.append((hf, clear_lookup[clear_id]))
            elif hf in clear_lookup.values():
                # Identical filename fallback
                self.pairs.append((hf, hf))

        if len(self.pairs) == 0:
            raise RuntimeError(
                "Could not match any hazy/clear image pairs. "
                "Please verify that filenames follow the expected "
                "naming convention (see data/dataset.py docstring)."
            )

        # Default transform pipeline
        if transform is not None:
            self.transform = transform
        else:
            transform_list = [T.Resize(self.image_size)]
            if self.augment:
                transform_list.append(T.RandomHorizontalFlip(p=0.5))
            transform_list.append(T.ToTensor())  # scales pixels to [0, 1]
            self.transform = T.Compose(transform_list)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        hazy_name, clear_name = self.pairs[idx]

        hazy_path = os.path.join(self.hazy_dir, hazy_name)
        clear_path = os.path.join(self.clear_dir, clear_name)

        hazy_img = Image.open(hazy_path).convert("RGB")
        clear_img = Image.open(clear_path).convert("RGB")

        # NOTE: For consistent random-flip augmentation across the pair,
        # we apply the same transform via a fixed random seed per sample.
        if self.augment:
            seed = idx  # deterministic per-sample seed for reproducibility
            import torch
            torch.manual_seed(seed + hash(hazy_name) % (2**16))

        hazy_tensor = self.transform(hazy_img)

        if self.augment:
            import torch
            torch.manual_seed(seed + hash(hazy_name) % (2**16))

        clear_tensor = self.transform(clear_img)

        return hazy_tensor, clear_tensor


if __name__ == "__main__":
    # Simple smoke test (will only work once images are placed in
    # data/RESIDE/train/hazy and data/RESIDE/train/clear)
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "data/RESIDE/train"
    try:
        ds = DehazeDataset(root)
        print(f"Found {len(ds)} hazy/clear pairs in '{root}'")
        hazy, clear = ds[0]
        print(f"Sample shapes -> hazy: {hazy.shape}, clear: {clear.shape}")
    except Exception as e:
        print(f"Dataset check failed: {e}")
