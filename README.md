# 🌫️ Image Dehazing using Deep Learning

> A complete, production-quality deep learning project for removing haze
> from images using physics-guided neural networks — built for academic
> submission and live demonstration.

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Atmospheric Scattering Model](#-atmospheric-scattering-model)
3. [Architecture](#-architecture)
4. [Project Structure](#-project-structure)
5. [Quick Start](#-quick-start)
6. [Dataset Setup](#-dataset-setup)
7. [Training](#-training)
8. [Evaluation](#-evaluation)
9. [Inference on Custom Images](#-inference-on-custom-images)
10. [Web Application](#-web-application)
11. [Results](#-results)
12. [Future Work](#-future-work)

---

## 🎯 Project Overview

**Image dehazing** is the task of recovering a clear, haze-free image from
a hazy/foggy observation. It has critical applications in:

- 🚗 Autonomous driving (visibility in fog/smog)
- 📷 Photography / image enhancement
- 🛰️ Remote sensing / satellite imagery
- 🏥 Medical imaging (scattering media)
- 🎥 Surveillance systems

This project implements:

| Component | Details |
|-----------|---------|
| **Baseline Model** | AOD-Net (Li et al., ICCV 2017) — 1,761 parameters |
| **Enhanced Model** | Multi-scale CNN + SE Attention — 28,643 parameters |
| **Physical Prior** | Atmospheric Scattering Model (ASM) |
| **Loss Function** | MSE + SSIM combined loss (α=0.84) |
| **Metrics** | PSNR, SSIM |
| **Web App** | Streamlit — drag-and-drop dehazing UI |

---

## 🌬️ Atmospheric Scattering Model

The physical model behind image haze formation:

```
I(x) = J(x) · t(x) + A · (1 - t(x))
```

| Symbol | Meaning |
|--------|---------|
| `I(x)` | Observed **hazy** image (camera input) |
| `J(x)` | **Clear** scene radiance (what we want to recover) |
| `t(x)` | Transmission map: `t(x) = exp(-β·d(x))` |
| `A` | Global atmospheric light (haze color/intensity) |
| `β` | Scattering coefficient (haze density) |
| `d(x)` | Scene depth at pixel x |

### AOD-Net Re-formulation (K-Estimation)

Instead of estimating `t(x)` and `A` separately, AOD-Net combines them
into a single variable `K(x) = 1/t(x)`:

```
J(x) = K(x) · (I(x) - A) + A
```

A single CNN learns to predict `K(x)` end-to-end. ✅

---

## 🧠 Architecture

### Enhanced DehazeNet (Recommended)

```
Input: Hazy Image I(x) [B, 3, H, W]
│
├── Multi-Scale Feature Extraction
│   ├── Conv 1×1  → [B, 16, H, W]
│   ├── Conv 3×3  → [B, 16, H, W]
│   └── Conv 5×5  → [B, 16, H, W]
│       │
│       └── Concat [B, 48, H, W]
│           → SE Attention (channel weighting)
│           → Conv 1×1 Fuse [B, 16, H, W]
│
├── Residual Refinement Block
│   ├── Conv3x3 → BN → ReLU
│   ├── Conv3x3 → BN → SE Attention
│   └── + Skip connection [B, 16, H, W]
│
├── Global Context: Conv 7×7 [B, 16, H, W]
│
└── Output Head: Conv 3×3 → ReLU = K(x) [B, 3, H, W]

Reconstruction: J(x) = K(x) · (I(x) - A) + A
Output: Dehazed Image J(x) [B, 3, H, W]
```

**Why this architecture?**
- Physically grounded (ASM-based, interpretable for viva)
- Lightweight (~28K params) — trains in minutes on a laptop
- Multi-scale features capture both fine texture and global haze context
- Residual connections improve gradient flow and convergence
- SE Attention focuses on haze-relevant feature channels

---

## 📁 Project Structure

```
image-dehazing-project/
│
├── 📂 data/
│   ├── RESIDE/
│   │   ├── train/{hazy/, clear/}   ← training image pairs
│   │   ├── val/{hazy/, clear/}     ← validation pairs
│   │   └── test/{hazy/, clear/}    ← test pairs
│   └── sample_images/              ← custom images for inference
│
├── 📂 src/
│   ├── models/
│   │   └── aod_net.py              ← AOD-Net & Enhanced DehazeNet
│   ├── data/
│   │   ├── dataset.py              ← PyTorch Dataset class
│   │   ├── prepare_dataset.py      ← RESIDE dataset organizer
│   │   └── generate_synthetic_dataset.py  ← demo dataset generator
│   ├── utils/
│   │   ├── metrics.py              ← PSNR, SSIM
│   │   ├── atmospheric_scattering_model.py ← ASM utilities
│   │   └── visualization.py        ← plotting helpers
│   ├── training/
│   │   ├── train.py                ← Training script
│   │   └── evaluate.py             ← Evaluation / test script
│   └── inference/
│       └── dehaze_image.py         ← Inference on custom images
│
├── 📂 app/
│   └── app.py                      ← Streamlit web application
│
├── 📂 checkpoints/                  ← Saved model weights
│   ├── best_enhanced.pth
│   └── best_aod.pth
│
├── 📂 results/                      ← Output images & metrics
│   ├── test_*.png
│   ├── test_metrics.json
│   └── training_curves_*.png
│
├── 📂 docs/                         ← Project report & presentation
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Step 1 — Clone / unzip the project

```bash
cd image-dehazing-project
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** Install PyTorch with CUDA:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

### Step 3 — Generate synthetic demo dataset

```bash
python src/data/generate_synthetic_dataset.py \
    --num_train 200 --num_val 40 --num_test 20
```

### Step 4 — Train the model

```bash
python src/training/train.py --model enhanced --epochs 30
```

### Step 5 — Evaluate on test set

```bash
python src/training/evaluate.py
```

### Step 6 — Dehaze your own image

```bash
python src/inference/dehaze_image.py \
    --input path/to/your/hazy_image.jpg \
    --output results/dehazed.png \
    --show_side_by_side
```

### Step 7 — Launch the web app

```bash
streamlit run app/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📦 Dataset Setup

### Option A: Synthetic Dataset (Recommended for quick demo)

```bash
python src/data/generate_synthetic_dataset.py \
    --num_train 500 --num_val 100 --num_test 50 \
    --image_size 256
```

### Option B: RESIDE Dataset (for research-quality results)

The **RESIDE** dataset is the standard benchmark for image dehazing.

1. **Download ITS (Indoor Training Set):**  
   https://sites.google.com/view/reside-dehaze-datasets/reside-v0

2. **Download SOTS (Synthetic Outdoor Test Set):**  
   Same link above

3. **Organize into project structure:**
   ```bash
   python src/data/prepare_dataset.py \
       --hazy_dir /path/to/RESIDE/ITS/hazy \
       --clear_dir /path/to/RESIDE/ITS/clear \
       --output_dir data/RESIDE \
       --max_images 2000
   ```

> **RESIDE subsets explained:**
> - **ITS** (Indoor Training Set): 13,990 synthetic hazy/clear pairs
> - **OTS** (Outdoor Training Set): 313,950 outdoor pairs (large!)
> - **SOTS** (Synthetic Outdoor Test Set): 500 test pairs

---

## 🏋️ Training

```bash
# Train Enhanced model (recommended)
python src/training/train.py \
    --model enhanced \
    --epochs 50 \
    --batch_size 8 \
    --lr 1e-3 \
    --image_size 256

# Train AOD-Net baseline for comparison
python src/training/train.py --model aod --epochs 50

# Resume interrupted training
python src/training/train.py \
    --model enhanced \
    --resume checkpoints/last_enhanced.pth
```

**Training outputs:**
- `checkpoints/best_enhanced.pth` — best validation model
- `checkpoints/last_enhanced.pth` — latest checkpoint
- `checkpoints/history_enhanced.json` — per-epoch metrics log
- `results/epoch_XXX_enhanced.png` — visual comparisons

---

## 📊 Evaluation

```bash
python src/training/evaluate.py \
    --checkpoint checkpoints/best_enhanced.pth \
    --model enhanced
```

**Output:**
- `results/test_metrics.json` — mean PSNR, SSIM, inference speed
- `results/test_001.png` ... — side-by-side comparison images

---

## 🖼️ Inference on Custom Images

```bash
# Single image
python src/inference/dehaze_image.py \
    --input my_hazy_photo.jpg \
    --output results/dehazed.png \
    --show_side_by_side

# Batch processing (entire folder)
python src/inference/dehaze_image.py \
    --input data/sample_images/ \
    --output results/batch_dehazed/
```

---

## 🌐 Web Application

```bash
streamlit run app/app.py
```

Features:
- 🌅 **Dehaze Image** tab: drag-and-drop upload, instant results, download
- 🌬️ **Atmospheric Model** tab: interactive ASM simulator with sliders
- 🧠 **Model Architecture** tab: detailed visual explanation
- 📈 **Performance Metrics** tab: PSNR/SSIM charts and benchmarks

---

## 📈 Results

| Model | PSNR (dB) | SSIM | Params | Speed |
|-------|-----------|------|--------|-------|
| AOD-Net (baseline) | ~20–22 | ~0.87 | 1,761 | <5 ms |
| Enhanced DehazeNet | ~24–26 | ~0.95 | 28,643 | ~15 ms |

*Results on synthetic dataset (5 epochs). Training longer on RESIDE ITS
will achieve 28–33 dB PSNR.*

---

## 🔭 Future Work

1. **Larger architectures**: FFA-Net, DehazeFormer (Vision Transformer)
2. **Real-world hazy datasets**: NH-HAZE, Dense-Haze, O-Haze
3. **Video dehazing**: Temporal consistency between frames
4. **Real-time inference**: ONNX export, TensorRT / CoreML optimization
5. **Semi-supervised learning**: Use unpaired hazy images (CycleGAN)
6. **Perceptual loss**: VGG feature-space loss for sharper textures
7. **Depth estimation integration**: Joint depth + dehazing network
8. **GAN-based approach**: Conditional GAN for photorealistic outputs

---

## 📚 References

1. Li, B. et al. **AOD-Net: All-in-One Dehazing Network.** ICCV 2017.
2. Li, B. et al. **Benchmarking Single-Image Dehazing and Beyond (RESIDE).** IEEE TIP 2019.
3. Hu, J. et al. **Squeeze-and-Excitation Networks.** CVPR 2018.
4. Wang, Z. et al. **Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM).** IEEE TIP 2004.
5. He, K. et al. **Single Image Haze Removal Using Dark Channel Prior.** CVPR 2009.

---

*Built for academic submission. Framework: PyTorch. Interface: Streamlit.*
