"""
run_pipeline.py
================
One-click script to run the COMPLETE dehazing pipeline from scratch:

  Step 1 → Generate synthetic dataset
  Step 2 → Train Enhanced DehazeNet
  Step 3 → Evaluate on test set
  Step 4 → Dehaze a sample image
  Step 5 → Print summary results

USAGE (from project root):

    python run_pipeline.py

    # Quick demo (fewer images, fewer epochs)
    python run_pipeline.py --quick

    # Full run
    python run_pipeline.py --epochs 30 --num_train 500

This is the recommended first run to verify the entire project works.
"""

import os
import sys
import json
import argparse

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, ROOT)


def banner(text: str):
    """Print a styled section banner."""
    line = "=" * 60
    print(f"\n{line}")
    print(f"  {text}")
    print(f"{line}")


def run_step(description: str, func, *args, **kwargs):
    """Run a pipeline step with consistent output formatting."""
    banner(f"STEP: {description}")
    result = func(*args, **kwargs)
    print(f"\n  ✅ Done: {description}")
    return result


def step1_generate_dataset(num_train, num_val, num_test, image_size):
    from src.data.generate_synthetic_dataset import generate_synthetic_dataset
    generate_synthetic_dataset(
        output_dir="data/RESIDE",
        num_train=num_train, num_val=num_val, num_test=num_test,
        image_size=image_size, seed=42
    )


def step2_train(model_name, epochs, batch_size, image_size):
    from src.training.train import train, parse_args as train_parse_args
    # Build a namespace mimicking argparse output
    import argparse
    args = argparse.Namespace(
        data_dir="data/RESIDE",
        model=model_name,
        epochs=epochs,
        batch_size=batch_size,
        lr=1e-3,
        image_size=image_size,
        num_workers=0,
        output_dir="checkpoints",
        resume=None,
        save_every=max(1, epochs // 3),
    )
    return train(args)


def step3_evaluate(model_name, image_size):
    from src.training.evaluate import evaluate
    import argparse
    args = argparse.Namespace(
        checkpoint=f"checkpoints/best_{model_name}.pth",
        data_dir="data/RESIDE",
        model=model_name,
        image_size=image_size,
        max_visuals=6,
    )
    return evaluate(args)


def step4_inference(model_name):
    from src.inference.dehaze_image import run_inference
    import argparse

    sample = "data/RESIDE/test/hazy/0000.png"
    if not os.path.isfile(sample):
        print(f"  Sample image not found at {sample}, skipping.")
        return

    args = argparse.Namespace(
        input=sample,
        output="results/pipeline_demo_dehazed.png",
        checkpoint=f"checkpoints/best_{model_name}.pth",
        model=model_name,
        image_size=256,
        show_side_by_side=True,
    )
    run_inference(args)


def main():
    parser = argparse.ArgumentParser(description="Run full dehazing pipeline.")
    parser.add_argument("--quick", action="store_true",
                        help="Quick demo: fewer images & epochs (default for demo)")
    parser.add_argument("--model", type=str, default="enhanced",
                        choices=["aod", "enhanced"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num_train", type=int, default=None)
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args()

    if args.quick:
        num_train, num_val, num_test = 80, 16, 8
        epochs = 5
        batch_size = 4
    else:
        num_train = args.num_train or 200
        num_val = 40
        num_test = 20
        epochs = args.epochs or 20
        batch_size = 8

    print("\n" + "=" * 60)
    print("  🌫️  Image Dehazing — Full Pipeline Runner")
    print("=" * 60)
    print(f"  Model:       {args.model.upper()}")
    print(f"  Epochs:      {epochs}")
    print(f"  Train imgs:  {num_train}")
    print(f"  Image size:  {args.image_size}×{args.image_size}")
    print("=" * 60)

    # Step 1: Generate dataset
    run_step("Generate Synthetic Dataset",
              step1_generate_dataset,
              num_train, num_val, num_test, args.image_size)

    # Step 2: Train
    history = run_step("Train DehazeNet",
                        step2_train,
                        args.model, epochs, batch_size, args.image_size)

    # Step 3: Evaluate
    results = run_step("Evaluate on Test Set",
                        step3_evaluate,
                        args.model, args.image_size)

    # Step 4: Inference demo
    run_step("Dehaze Sample Image",
              step4_inference, args.model)

    # Summary
    banner("PIPELINE COMPLETE — SUMMARY")
    if results:
        print(f"  Model        : {args.model.upper()}")
        print(f"  Test PSNR    : {results['mean_psnr_db']:.2f} dB")
        print(f"  Test SSIM    : {results['mean_ssim']:.4f}")
        print(f"  Speed        : {results['mean_inference_ms']:.1f} ms/image")
    print(f"\n  Checkpoint   : checkpoints/best_{args.model}.pth")
    print(f"  Metrics JSON : results/test_metrics.json")
    print(f"  Comparisons  : results/test_*.png")
    print(f"  Demo output  : results/pipeline_demo_dehazed_comparison.png")
    print(f"\n  To launch web app:")
    print(f"    streamlit run app/app.py")
    print(f"\n  To dehaze your own image:")
    print(f"    python src/inference/dehaze_image.py \\")
    print(f"        --input YOUR_IMAGE.jpg \\")
    print(f"        --output results/dehazed.png \\")
    print(f"        --show_side_by_side")
    print()


if __name__ == "__main__":
    main()
