"""
inference/dehaze_image.py
==========================
Run the trained dehazing model on a single hazy image or a folder of
hazy images.  Supports any common image format (PNG, JPG, BMP).

USAGE (from project root):

    # Dehaze a single image
    python src/inference/dehaze_image.py \
        --input data/sample_images/my_hazy_photo.jpg \
        --output results/my_dehazed_photo.png

    # Dehaze all images in a folder
    python src/inference/dehaze_image.py \
        --input data/sample_images/ \
        --output results/dehazed_batch/

    # Use a specific checkpoint and model variant
    python src/inference/dehaze_image.py \
        --input my_image.png \
        --checkpoint checkpoints/best_enhanced.pth \
        --model enhanced \
        --show_side_by_side   # saves a comparison image as well

Options:
    --input          Input hazy image path OR folder of images
    --output         Output path for dehazed image(s)
    --checkpoint     Path to model checkpoint (default: best_enhanced.pth)
    --model          Model variant: 'enhanced' (default) or 'aod'
    --image_size     Resize input to this size before processing
                     (0 = keep original size, default=0)
    --show_side_by_side   Also save a side-by-side hazy/dehazed PNG
"""

import os
import sys
import argparse
import time

import torch
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.aod_net import get_model
from src.utils.visualization import save_comparison_image

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_model(checkpoint_path: str, model_name: str = "enhanced",
               device: torch.device = None) -> torch.nn.Module:
    """Load a trained dehazing model from a checkpoint file."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model(model_name).to(device)
    model.eval()

    if checkpoint_path and os.path.isfile(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[INFO] Loaded checkpoint: {checkpoint_path} "
              f"(epoch {ckpt.get('epoch','?')})")
    else:
        print(f"[WARNING] Checkpoint not found at '{checkpoint_path}'. "
              f"Using untrained model (results will be poor).")

    return model, device


def dehaze_single(image_path: str, model: torch.nn.Module,
                   device: torch.device, image_size: int = 0) -> tuple:
    """
    Dehaze a single image.

    Args:
        image_path: Path to the hazy input image.
        model: Loaded, eval-mode dehazing model.
        device: Torch device.
        image_size: If > 0, resize the image to (image_size x image_size)
                    before inference. If 0, process at the original
                    resolution (may require more memory for large images).

    Returns:
        (dehazed_pil, elapsed_ms):
            dehazed_pil  -> PIL Image of the dehazed result
            elapsed_ms   -> Inference time in milliseconds
    """
    img = Image.open(image_path).convert("RGB")
    orig_size = img.size  # (W, H)

    # Build transform
    transforms = []
    if image_size > 0:
        transforms.append(T.Resize((image_size, image_size)))
    transforms.append(T.ToTensor())
    transform = T.Compose(transforms)

    tensor = transform(img).unsqueeze(0).to(device)  # (1, C, H, W)

    with torch.no_grad():
        t0 = time.perf_counter()
        output = model(tensor)
        t1 = time.perf_counter()

    elapsed_ms = (t1 - t0) * 1000

    # Convert output tensor back to PIL Image
    out_np = output[0].cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    out_np = (out_np * 255).astype("uint8")
    dehazed_pil = Image.fromarray(out_np)

    # Resize back to original resolution if we resized before inference
    if image_size > 0 and dehazed_pil.size != orig_size:
        dehazed_pil = dehazed_pil.resize(orig_size, Image.LANCZOS)

    return dehazed_pil, tensor, elapsed_ms


def process_single_file(input_path: str, output_path: str,
                          model, device, args):
    """Process one image file: dehaze and save."""
    print(f"  Dehazing: {input_path} ...", end=" ", flush=True)

    dehazed_pil, input_tensor, elapsed_ms = dehaze_single(
        input_path, model, device, image_size=args.image_size)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    dehazed_pil.save(output_path)
    print(f"done ({elapsed_ms:.1f} ms) -> {output_path}")

    if args.show_side_by_side:
        # Generate output tensor for comparison image (at inference size)
        from PIL import Image as PILImage
        import torchvision.transforms as TF2
        t = TF2.Compose([
            TF2.Resize((256, 256)) if args.image_size == 0 else
            TF2.Resize((args.image_size, args.image_size)),
            TF2.ToTensor()
        ])
        orig_tensor = t(PILImage.open(input_path).convert("RGB"))
        with torch.no_grad():
            out_tensor = model(orig_tensor.unsqueeze(0).to(device))[0].cpu()

        comp_path = output_path.replace(".png", "_comparison.png")
        comp_path = comp_path.replace(".jpg", "_comparison.png")
        save_comparison_image(orig_tensor, out_tensor,
                               save_path=comp_path)
        print(f"  Comparison image saved -> {comp_path}")


def run_inference(args):
    """Main inference entry point."""
    print(f"\n{'='*55}")
    print(f"  Image Dehazing Inference")
    print(f"{'='*55}")

    model, device = load_model(args.checkpoint, args.model)

    # Determine if input is a file or a directory
    if os.path.isfile(args.input):
        # Single file mode
        if args.output.endswith(os.sep) or os.path.isdir(args.output):
            # Output is a directory
            os.makedirs(args.output, exist_ok=True)
            out_name = "dehazed_" + os.path.basename(args.input)
            output_path = os.path.join(args.output, out_name)
        else:
            output_path = args.output
            # Ensure PNG extension
            if not output_path.lower().endswith(IMG_EXTENSIONS):
                output_path += ".png"
        process_single_file(args.input, output_path, model, device, args)

    elif os.path.isdir(args.input):
        # Batch mode: process all images in the folder
        images = [
            f for f in sorted(os.listdir(args.input))
            if f.lower().endswith(IMG_EXTENSIONS)
        ]
        if not images:
            print(f"[ERROR] No image files found in '{args.input}'")
            return

        os.makedirs(args.output, exist_ok=True)
        print(f"  Found {len(images)} image(s) in '{args.input}'\n")

        for fname in images:
            in_path = os.path.join(args.input, fname)
            out_name = os.path.splitext(fname)[0] + "_dehazed.png"
            out_path = os.path.join(args.output, out_name)
            process_single_file(in_path, out_path, model, device, args)

    else:
        print(f"[ERROR] Input path does not exist: '{args.input}'")
        return

    print(f"\n  All done!\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dehaze images using a trained deep learning model.")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to a hazy image or folder of hazy images")
    parser.add_argument("--output", type=str, default="results/",
                        help="Output path (file or folder)")
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/best_enhanced.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--model", type=str, default="enhanced",
                        choices=["aod", "enhanced"],
                        help="Model architecture")
    parser.add_argument("--image_size", type=int, default=0,
                        help="Resize image before inference (0=original size)")
    parser.add_argument("--show_side_by_side", action="store_true",
                        help="Also save a hazy/dehazed side-by-side comparison")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
