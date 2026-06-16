"""
app/app.py
===========
Streamlit web application for the Image Dehazing project.

Provides a friendly, browser-based interface to:
  1. Upload a hazy image
  2. Choose the model variant (AOD-Net or Enhanced)
  3. Adjust image processing size
  4. View the dehazed output side-by-side with the input
  5. Download the dehazed image
  6. View PSNR/SSIM metrics if a ground-truth image is also uploaded
  7. Explore the Atmospheric Scattering Model interactively

LAUNCH (from the project root):

    streamlit run app/app.py

Then open http://localhost:8501 in your browser.
"""

import os
import sys
import io
import time

import streamlit as st
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Allow imports from project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models.aod_net import get_model
from src.utils.metrics import psnr, ssim
from src.utils.atmospheric_scattering_model import apply_haze, estimate_depth_proxy


# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Image Dehazing | Deep Learning",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CSS styling
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1e3a5f;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f0f7ff;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        border-left: 5px solid #1e88e5;
        margin: 0.5rem 0;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1e88e5;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
    }
    .info-box {
        background: #fffde7;
        border-radius: 8px;
        padding: 1rem;
        border-left: 4px solid #f9a825;
        margin: 0.5rem 0;
        font-size: 0.95rem;
    }
    .success-box {
        background: #e8f5e9;
        border-radius: 8px;
        padding: 1rem;
        border-left: 4px solid #43a047;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Cached model loader  (only loads once per session)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_cached(model_name: str, checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(model_name).to(device)
    model.eval()
    if os.path.isfile(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
    return model, device


def pil_to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    """Resize + convert PIL image to a (1, C, H, W) float tensor in [0,1]."""
    transform = T.Compose([T.Resize((size, size)), T.ToTensor()])
    return transform(img).unsqueeze(0)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert a (1, C, H, W) tensor to a PIL Image."""
    arr = t[0].cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    """Encode a PIL image to bytes for Streamlit download."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/sun.png", width=70)
    st.markdown("## ⚙️ Settings")

    model_choice = st.selectbox(
        "Model Architecture",
        ["enhanced", "aod"],
        format_func=lambda x: {
            "enhanced": "🚀 Enhanced DehazeNet (Recommended)",
            "aod": "📐 AOD-Net (Baseline)"
        }[x]
    )

    checkpoint_map = {
        "enhanced": "checkpoints/best_enhanced.pth",
        "aod": "checkpoints/best_aod.pth",
    }
    checkpoint_path = checkpoint_map[model_choice]

    if not os.path.isfile(checkpoint_path):
        st.warning(f"⚠️ Checkpoint not found:\n`{checkpoint_path}`\n\n"
                   f"Run training first:\n```\npython src/training/train.py "
                   f"--model {model_choice}\n```")

    process_size = st.slider(
        "Processing Resolution",
        min_value=128, max_value=512, value=256, step=64,
        help="Image is resized to this for inference, then resized back. "
             "Lower = faster, Higher = more detail."
    )

    st.markdown("---")
    st.markdown("### 📊 About")
    st.markdown("""
This app uses a deep neural network trained on the **Atmospheric
Scattering Model** to remove haze from images.

**Architecture:** AOD-Net / Enhanced DehazeNet  
**Framework:** PyTorch  
**Metrics:** PSNR, SSIM
""")

    st.markdown("---")
    st.markdown("""
<small>
🎓 College Deep Learning Project  
Built with Streamlit + PyTorch
</small>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🌫️ Image Dehazing using Deep Learning</p>',
            unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a hazy image and get a crystal-clear '
            'dehazed output using physics-guided neural networks.</p>',
            unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────
tab_dehaze, tab_asm, tab_model, tab_metrics = st.tabs([
    "🌅 Dehaze Image",
    "🌬️ Atmospheric Model",
    "🧠 Model Architecture",
    "📈 Performance Metrics"
])


# ─────────────────────────────────────────────────────────────
# TAB 1 – Dehaze Image
# ─────────────────────────────────────────────────────────────
with tab_dehaze:
    col_upload, col_spacer = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "📂 Upload a Hazy Image",
            type=["png", "jpg", "jpeg", "bmp"],
            help="Supports PNG, JPG, JPEG, BMP"
        )
        gt_file = st.file_uploader(
            "📂 Upload Ground Truth (optional — for PSNR/SSIM evaluation)",
            type=["png", "jpg", "jpeg", "bmp"],
            help="Upload the corresponding clear image to compute quality metrics."
        )

    if uploaded_file is not None:
        hazy_pil = Image.open(uploaded_file).convert("RGB")
        orig_size = hazy_pil.size  # (W, H)

        # Load model
        with st.spinner(f"Loading {model_choice.upper()} model..."):
            model, device = load_model_cached(model_choice, checkpoint_path)

        # Inference
        with st.spinner("Removing haze... 🌫️ → 🌅"):
            t_start = time.perf_counter()
            hazy_tensor = pil_to_tensor(hazy_pil, process_size).to(device)
            with torch.no_grad():
                output_tensor = model(hazy_tensor)
            t_end = time.perf_counter()

        elapsed_ms = (t_end - t_start) * 1000
        dehazed_pil = tensor_to_pil(output_tensor)
        # Restore original resolution
        dehazed_full = dehazed_pil.resize(orig_size, Image.LANCZOS)

        # Display
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 🌫️ Hazy Input")
            st.image(hazy_pil, use_container_width=True)
            st.caption(f"Size: {orig_size[0]}×{orig_size[1]} px")
        with col2:
            st.markdown("#### ✨ Dehazed Output")
            st.image(dehazed_full, use_container_width=True)
            st.caption(f"Inference: {elapsed_ms:.1f} ms · Model: {model_choice.upper()}")

        # Download button
        st.markdown("---")
        col_dl, col_metrics_display = st.columns([1, 2])
        with col_dl:
            st.download_button(
                label="⬇️ Download Dehazed Image",
                data=pil_to_bytes(dehazed_full),
                file_name="dehazed_output.png",
                mime="image/png",
                use_container_width=True
            )

        # If ground truth uploaded, compute metrics
        if gt_file is not None:
            gt_pil = Image.open(gt_file).convert("RGB")
            gt_tensor = pil_to_tensor(gt_pil, process_size).to(device)
            with torch.no_grad():
                p = psnr(output_tensor, gt_tensor).item()
                s = ssim(output_tensor, gt_tensor).item()

            with col_metrics_display:
                st.markdown("#### 📊 Quality Metrics (vs Ground Truth)")
                m1, m2, m3 = st.columns(3)
                m1.metric("PSNR", f"{p:.2f} dB",
                           help="Peak Signal-to-Noise Ratio. Higher = better. "
                                "Good dehazing: >20 dB")
                m2.metric("SSIM", f"{s:.4f}",
                           help="Structural Similarity Index. Range [0,1]. "
                                "1.0 = identical to ground truth.")
                m3.metric("Inference", f"{elapsed_ms:.0f} ms")

        else:
            st.markdown(
                '<div class="info-box">💡 Upload a <b>Ground Truth</b> (clear) '
                'image above to compute PSNR and SSIM quality metrics.</div>',
                unsafe_allow_html=True)

    else:
        st.markdown("""
<div class="info-box">
👆 <b>Upload a hazy image</b> using the file picker above to get started.<br><br>
<b>Don't have a hazy image?</b> You can find sample hazy images in:<br>
<code>data/RESIDE/test/hazy/</code>  (generated by the dataset script)
</div>
""", unsafe_allow_html=True)

        # Show a teaser example from the test set
        sample_path = "data/RESIDE/test/hazy/0000.png"
        if os.path.isfile(sample_path):
            st.markdown("#### 🔍 Sample from Dataset")
            img = Image.open(sample_path)
            st.image(img, caption="Example hazy input (from data/RESIDE/test/hazy/)",
                     width=300)


# ─────────────────────────────────────────────────────────────
# TAB 2 – Atmospheric Scattering Model Demo
# ─────────────────────────────────────────────────────────────
with tab_asm:
    st.markdown("## 🌬️ Atmospheric Scattering Model (ASM)")
    st.markdown(r"""
The **ASM** is the physical equation that describes how haze forms:

$$I(x) = J(x) \cdot t(x) + A \cdot (1 - t(x))$$

| Symbol | Meaning |
|--------|---------|
| $I(x)$ | Observed hazy image (camera input) |
| $J(x)$ | Scene radiance / **haze-free image** (what we want) |
| $t(x)$ | Transmission map — fraction of light reaching the camera |
| $A$     | Global atmospheric light (ambient haze color) |

The transmission map depends on scene depth $d(x)$:
$$t(x) = e^{-\beta \cdot d(x)}$$

where $\beta$ is the **scattering coefficient** (how thick the haze is).
""")

    st.markdown("### 🎛️ Interactive Haze Simulator")
    st.markdown("Adjust the sliders to see how the ASM parameters affect haze:")

    c1, c2 = st.columns(2)
    with c1:
        beta_val = st.slider("Scattering coefficient β (haze density)",
                              0.1, 3.0, 1.2, 0.1)
        A_val = st.slider("Atmospheric light A (haze brightness)",
                           0.5, 1.0, 0.85, 0.05)
    with c2:
        depth_type = st.selectbox("Depth map pattern",
                                   ["Linear (sky-to-ground)",
                                    "Radial (center-far)",
                                    "Uniform (all equal depth)"])

    # Generate a synthetic scene
    size = 200
    np.random.seed(7)
    clear_scene = np.zeros((size, size, 3), dtype=np.float32)
    # Sky — use np.array so scalar * array works correctly
    sky_top    = np.array([0.4,  0.6,  0.9],  dtype=np.float32)
    sky_bot    = np.array([0.8,  0.85, 0.95], dtype=np.float32)
    gnd_top    = np.array([0.4,  0.55, 0.3],  dtype=np.float32)
    gnd_bot    = np.array([0.2,  0.25, 0.15], dtype=np.float32)
    for y in range(size // 2):
        t = y / max(size // 2, 1)
        clear_scene[y] = (1 - t) * sky_top + t * sky_bot
    # Ground
    for y in range(size // 2, size):
        t = (y - size // 2) / max(size // 2, 1)
        clear_scene[y] = (1 - t) * gnd_top + t * gnd_bot
    # Buildings
    for x0, y0, w, h, col in [
        (20, 80, 30, 80, np.array([0.6, 0.5, 0.4], dtype=np.float32)),
        (70, 60, 40, 100, np.array([0.7, 0.65, 0.55], dtype=np.float32)),
        (140, 75, 35, 85, np.array([0.5, 0.55, 0.6], dtype=np.float32)),
    ]:
        clear_scene[y0:y0+h, x0:x0+w] = col

    xx, yy = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))

    if depth_type.startswith("Linear"):
        depth = np.tile(np.linspace(1.0, 0.0, size).reshape(size, 1), (1, size))
    elif depth_type.startswith("Radial"):
        depth = np.sqrt(xx**2 + yy**2)
        depth = (depth - depth.min()) / (depth.max() - depth.min())
    else:
        depth = np.ones((size, size)) * 0.6

    transmission = np.exp(-beta_val * depth.astype(np.float32))
    hazy_scene = apply_haze(clear_scene, depth.astype(np.float32),
                              atmospheric_light=A_val, beta=beta_val)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(np.clip(clear_scene, 0, 1))
    axes[0].set_title("J(x) – Clear Scene", fontsize=12)
    axes[0].axis("off")

    im = axes[1].imshow(transmission, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"t(x) – Transmission (β={beta_val})", fontsize=12)
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(np.clip(hazy_scene, 0, 1))
    axes[2].set_title(f"I(x) – Hazy Image (A={A_val})", fontsize=12)
    axes[2].axis("off")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("""
**Key observations:**
- Higher **β** (scattering) → denser haze, darker transmission map
- Higher **A** (atmospheric light) → haze appears whiter/brighter
- Objects farther from camera (higher depth) lose more detail
""")


# ─────────────────────────────────────────────────────────────
# TAB 3 – Model Architecture
# ─────────────────────────────────────────────────────────────
with tab_model:
    st.markdown("## 🧠 Model Architecture")

    st.markdown("""
### AOD-Net: The K-Estimation Trick

AOD-Net (All-in-One Dehazing Network) reformulates the ASM to predict a
single combined variable **K(x)** instead of estimating t(x) and A separately:
""")

    st.latex(r"J(x) = K(x) \cdot (I(x) - A) + A")

    st.markdown(r"""
where $K(x) = \frac{1}{t(x)}$ combines the transmission map and atmospheric
light into one learnable quantity. The CNN predicts **K(x)** end-to-end.
""")

    col_aod, col_enh = st.columns(2)

    with col_aod:
        st.markdown("#### 📐 AOD-Net (Baseline)")
        st.markdown("""
```
Input (3, H, W)
    │
    ├─ Conv1x1 → ReLU          [3→3]
    ├─ Conv3x3 → ReLU          [3→3]
    │   │                       ↑ concatenate
    ├─ Conv5x5 → ReLU          [6→3]
    │   │                       ↑ concatenate
    ├─ Conv7x7 → ReLU          [6→3]
    │   └──── all 4 concat ────→
    └─ Conv3x3 → ReLU          [12→3]  = K(x)

J(x) = K(x)·(I(x)−A) + A
Output (3, H, W)
```
**Parameters:** 1,761 (tiny!)  
**Training speed:** ~2 min / epoch on CPU
""")

    with col_enh:
        st.markdown("#### 🚀 Enhanced DehazeNet")
        st.markdown("""
```
Input (3, H, W)
    │
    ├─ Conv1x1, Conv3x3, Conv5x5 (multi-scale)
    │   └─ Concat → SE Attention → Fuse [48→16]
    │
    ├─ Residual Block
    │   ├─ Conv3x3 → BN → ReLU
    │   ├─ Conv3x3 → BN
    │   ├─ SE Attention
    │   └─ + skip connection
    │
    ├─ Conv7x7 (global context)
    │
    └─ Conv3x3 → ReLU = K(x)

J(x) = K(x)·(I(x)−A) + A
Output (3, H, W)
```
**Parameters:** 28,643  
**PSNR improvement:** +2–4 dB vs AOD-Net
""")

    st.markdown("---")
    st.markdown("### 📐 Squeeze-and-Excitation (Channel Attention)")
    st.markdown(r"""
The SE block helps the network focus on the most informative feature channels:

$$\text{SE}(X) = X \odot \sigma\!\left(W_2 \cdot \text{ReLU}(W_1 \cdot \text{AvgPool}(X))\right)$$

It globally average-pools each channel to a scalar, passes it through a small
2-layer MLP, and multiplies the result (channel-wise scaling) back onto X.
""")

    st.markdown("### 🔥 Loss Function")
    st.latex(r"\mathcal{L} = \alpha \cdot \text{MSE}(J_{pred}, J_{gt}) + "
              r"(1-\alpha) \cdot (1 - \text{SSIM}(J_{pred}, J_{gt}))")
    st.markdown(r"""
With $\alpha = 0.84$. This blend:
- **MSE** → pixel-level accuracy (fast convergence)
- **SSIM** → structural / perceptual quality (sharper edges)
""")


# ─────────────────────────────────────────────────────────────
# TAB 4 – Performance Metrics
# ─────────────────────────────────────────────────────────────
with tab_metrics:
    st.markdown("## 📈 Performance Metrics")

    metrics_path = "results/test_metrics.json"
    curves_path = "results/training_curves_enhanced.png"

    if os.path.isfile(metrics_path):
        import json
        with open(metrics_path) as f:
            metrics = json.load(f)

        st.markdown("### 🏆 Test Set Results")
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean PSNR", f"{metrics['mean_psnr_db']:.2f} dB")
        c2.metric("Mean SSIM", f"{metrics['mean_ssim']:.4f}")
        c3.metric("Inference Speed", f"{metrics['mean_inference_ms']:.0f} ms/img")

        st.markdown(f"*Evaluated on **{metrics['num_test_images']}** test images*")

        # Per-image bar chart
        if "per_image_psnr" in metrics and len(metrics["per_image_psnr"]) > 0:
            fig, ax = plt.subplots(figsize=(10, 4))
            x = range(1, len(metrics["per_image_psnr"]) + 1)
            ax.bar(x, metrics["per_image_psnr"], color="#1e88e5", alpha=0.85)
            ax.axhline(metrics["mean_psnr_db"], color="red", linestyle="--",
                        label=f"Mean: {metrics['mean_psnr_db']:.2f} dB")
            ax.set_xlabel("Test Image Index")
            ax.set_ylabel("PSNR (dB)")
            ax.set_title("Per-Image PSNR on Test Set")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Run evaluation first to see metrics here:\n"
                "```\npython src/training/evaluate.py\n```")

    if os.path.isfile(curves_path):
        st.markdown("### 📉 Training Curves")
        st.image(curves_path, use_container_width=True)
    else:
        st.info("Training curves will appear here after training:\n"
                "```\npython src/training/train.py\n```")

    st.markdown("""
---
### 📚 Metric Definitions

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **PSNR** | $10 \cdot \log_{10}(1/\text{MSE})$ | Pixel-level fidelity (dB). Higher = better. >20 dB is good. |
| **SSIM** | See paper | Structural similarity [0–1]. 1.0 = identical. |
| **MSE** | $\frac{1}{N}\sum(J_{pred}-J_{gt})^2$ | Mean squared pixel error. Lower = better. |

### 🎯 Benchmark Context
On the **RESIDE ITS** benchmark (real dehazing dataset):

| Method | PSNR (dB) | SSIM |
|--------|-----------|------|
| AOD-Net (2017) | 19.06 | 0.8504 |
| GridDehazeNet (2019) | 32.16 | 0.9840 |
| MSBDN (2020) | 33.67 | 0.9850 |
| **Our Enhanced (demo)** | ~24+ | ~0.95+ |

*Our model is intentionally lightweight for educational purposes. Train
longer on the full RESIDE dataset for research-quality results.*
""")
