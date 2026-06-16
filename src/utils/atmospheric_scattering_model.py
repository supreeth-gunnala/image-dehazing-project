"""
utils/atmospheric_scattering_model.py
======================================
Utilities implementing the Atmospheric Scattering Model (ASM), the
physical foundation of this project.

-------------------------------------------------------------------------
THE EQUATION
-------------------------------------------------------------------------
    I(x) = J(x) * t(x) + A * (1 - t(x))

Components:
  - I(x): Observed hazy image (what the camera captures)
  - J(x): Scene radiance (the true, haze-free image we want to recover)
  - t(x): Transmission map - the fraction of light from the scene that
          reaches the camera without being scattered by haze particles.
          t(x) = e^(-beta * d(x)), where:
              beta = atmospheric scattering coefficient (haze density)
              d(x) = scene depth at pixel x (distance from camera)
  - A:    Global atmospheric light - the color/intensity of the
          ambient light scattered by haze particles (often close to
          white/grey, e.g., A ~ [0.8, 0.8, 0.8] in [0,1] range)

INTERPRETATION:
  - When t(x) -> 1 (no haze / close objects), I(x) -> J(x): the observed
    image equals the true scene radiance.
  - When t(x) -> 0 (dense haze / far objects), I(x) -> A: the observed
    pixel is dominated by the atmospheric light (the image looks like a
    uniform haze/fog color).

ROLE IN DEEP-LEARNING-BASED DEHAZING:
  Many CNN dehazing methods (e.g., DehazeNet, AOD-Net, MSCNN) use this
  equation as their underlying physical prior. Instead of training a
  black-box network to directly map I(x) -> J(x) (which can be harder
  to constrain), they train the network to estimate one or more of the
  physical quantities (t(x), A, or a combined term K(x), as in AOD-Net)
  and then *invert* the equation analytically to recover J(x). This
  gives the network a strong physically-motivated inductive bias,
  improves interpretability, and often improves generalization to
  unseen haze conditions.

  AOD-Net (used in this project) combines t(x) and A into a single
  variable K(x) = 1/t(x), and trains the CNN to predict K(x) directly:

      J(x) = K(x) * (I(x) - A) + A

This module provides:
  1. `apply_haze()`     - Synthesize a hazy image from a clear image and
                           a depth map (forward ASM equation). Useful for
                           creating synthetic training data or for
                           demonstrating the ASM in a presentation.
  2. `estimate_depth_proxy()` - A simple heuristic "depth proxy" based on
                           the dark channel prior, for demo purposes when
                           a real depth map isn't available.
  3. `recover_via_asm()` - Recover J(x) given I(x), an estimated t(x), and
                           A (the "classical" / non-deep-learning
                           inversion), useful for comparison against the
                           CNN-based approach.
"""

import numpy as np


def apply_haze(clear_image: np.ndarray, depth_map: np.ndarray,
                atmospheric_light: float = 0.8, beta: float = 1.0) -> np.ndarray:
    """
    Synthesize a hazy image from a clear image using the forward
    Atmospheric Scattering Model:

        I(x) = J(x) * t(x) + A * (1 - t(x))
        t(x) = exp(-beta * d(x))

    Args:
        clear_image: Clear (haze-free) image as a float numpy array in
                      [0, 1], shape (H, W, 3).
        depth_map: Normalized depth map in [0, 1], shape (H, W). Larger
                   values = farther from camera = more haze.
        atmospheric_light: Scalar A in [0, 1] representing the haze
                            color intensity (applied equally to all
                            channels for simplicity).
        beta: Scattering coefficient controlling haze density. Larger
              beta = thicker haze.

    Returns:
        Synthetic hazy image, float numpy array in [0, 1], same shape as
        `clear_image`.
    """
    if clear_image.ndim != 3 or clear_image.shape[2] != 3:
        raise ValueError("clear_image must have shape (H, W, 3)")
    if depth_map.shape != clear_image.shape[:2]:
        raise ValueError("depth_map must have shape (H, W) matching clear_image")

    # Transmission map: t(x) = exp(-beta * d(x))
    transmission = np.exp(-beta * depth_map)  # shape (H, W)
    transmission_3ch = np.repeat(transmission[:, :, np.newaxis], 3, axis=2)

    hazy = clear_image * transmission_3ch + atmospheric_light * (1 - transmission_3ch)
    return np.clip(hazy, 0.0, 1.0)


def estimate_depth_proxy(image: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """
    Estimate a rough "depth proxy" map using the Dark Channel Prior (DCP).

    The dark channel of a haze-free outdoor image tends to have very low
    intensity (close to 0) in most local patches, except in sky/haze
    regions. The intensity of the dark channel correlates with haze
    density / depth, so it can serve as a cheap depth proxy for
    demonstration purposes.

    Args:
        image: Input image as a float numpy array in [0, 1], shape
               (H, W, 3).
        patch_size: Size of the local patch used to compute the minimum
                    filter (dark channel).

    Returns:
        A normalized depth-proxy map in [0, 1], shape (H, W). Higher
        values indicate denser haze / larger estimated depth.
    """
    from scipy.ndimage import minimum_filter

    # Dark channel: min over RGB channels, then min-filter over a patch
    min_channel = np.min(image, axis=2)
    dark_channel = minimum_filter(min_channel, size=patch_size)

    # Normalize to [0, 1] to use as a depth proxy
    d_min, d_max = dark_channel.min(), dark_channel.max()
    if d_max - d_min < 1e-6:
        return np.zeros_like(dark_channel)
    depth_proxy = (dark_channel - d_min) / (d_max - d_min)
    return depth_proxy


def recover_via_asm(hazy_image: np.ndarray, transmission: np.ndarray,
                     atmospheric_light: float = 0.8,
                     t_min: float = 0.1) -> np.ndarray:
    """
    Recover the clear image J(x) from a hazy image I(x) using the
    classical (non-deep-learning) inversion of the Atmospheric
    Scattering Model:

        J(x) = (I(x) - A) / max(t(x), t_min) + A

    Args:
        hazy_image: Observed hazy image, float numpy array in [0, 1],
                     shape (H, W, 3).
        transmission: Estimated transmission map t(x), shape (H, W),
                       values in (0, 1].
        atmospheric_light: Scalar A in [0, 1].
        t_min: Lower bound on transmission to avoid division by very
               small numbers (which would amplify noise).

    Returns:
        Recovered clear image J(x), float numpy array in [0, 1].
    """
    t_clamped = np.clip(transmission, t_min, 1.0)
    t_3ch = np.repeat(t_clamped[:, :, np.newaxis], 3, axis=2)

    recovered = (hazy_image - atmospheric_light) / t_3ch + atmospheric_light
    return np.clip(recovered, 0.0, 1.0)


if __name__ == "__main__":
    # Demonstration: synthesize haze on a random "clear" image
    np.random.seed(0)
    h, w = 64, 64
    clear = np.random.rand(h, w, 3).astype(np.float32) * 0.6 + 0.2  # mid-tone image

    # Simulated depth: increases linearly toward the top of the image
    # (sky/far objects at top, near objects at bottom) - common in
    # outdoor scenes.
    depth = np.tile(np.linspace(1.0, 0.0, h).reshape(h, 1), (1, w))

    hazy = apply_haze(clear, depth, atmospheric_light=0.85, beta=1.5)

    print("Clear image stats  -> mean:", clear.mean().round(3),
          "std:", clear.std().round(3))
    print("Hazy  image stats  -> mean:", hazy.mean().round(3),
          "std:", hazy.std().round(3))
    print("\nAs expected, the hazy image has higher mean intensity "
          "(washed out by atmospheric light) and lower contrast (std).")
