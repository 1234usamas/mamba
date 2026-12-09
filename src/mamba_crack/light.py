"""Underwater light-propagation correction.

Implements the preprocessing in Ai et al., Algorithms 2025: Beer-Lambert
absorption compensation, Henyey-Greenstein wide-angle scatter removal, and
luminance histogram equalization. Depth is not measured, so it is estimated
from how much the red channel has fallen behind green.
"""

from __future__ import annotations

import numpy as np

_WIDE_ANGLE_CACHE: dict[tuple[float, float], float] = {}


def _trapz(values: np.ndarray, abscissa: np.ndarray) -> float:
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(values, abscissa))


def wide_angle_fraction(asymmetry: float, angle_deg: float = 30.0) -> float:
    """Share of Henyey-Greenstein scatter at angles wider than ``angle_deg``."""
    key = (round(float(asymmetry), 4), round(float(angle_deg), 2))
    cached = _WIDE_ANGLE_CACHE.get(key)
    if cached is not None:
        return cached
    theta = np.linspace(0.0, np.pi, 512, dtype=np.float64)
    cos_theta = np.cos(theta)
    asymmetry_sq = asymmetry * asymmetry
    phase = (1.0 - asymmetry_sq) / np.maximum(1.0 + asymmetry_sq - 2.0 * asymmetry * cos_theta, 1e-8) ** 1.5
    weight = phase * np.sin(theta)
    total = _trapz(weight, theta)
    wide = theta >= np.deg2rad(angle_deg)
    wide_mass = _trapz(weight[wide], theta[wide]) if np.any(wide) else 0.0
    fraction = float(np.clip(wide_mass / max(total, 1e-8), 0.05, 0.95))
    _WIDE_ANGLE_CACHE[key] = fraction
    return fraction


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return image
    try:
        import cv2

        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    except Exception:
        radius = max(1, int(round(sigma)))
        kernel = np.ones(2 * radius + 1, dtype=np.float32)
        kernel /= kernel.sum()
        return _separable_convolve(_separable_convolve(image, kernel, axis=0), kernel, axis=1)


def _separable_convolve(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = kernel.size // 2
    pad_width = [(0, 0)] * image.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(image, pad_width, mode="edge")
    slices = [slice(None)] * image.ndim
    accumulated = np.zeros_like(image, dtype=np.float32)
    for offset, weight in enumerate(kernel):
        slices[axis] = slice(offset, offset + image.shape[axis])
        accumulated += weight * padded[tuple(slices)]
    return accumulated


def estimate_depth(image: np.ndarray, attenuation: np.ndarray, depth_cap: float) -> np.ndarray:
    """Meters of water implied by I_g / I_r ≈ exp((c_r - c_g) z)."""
    delta = max(float(attenuation[0] - attenuation[1]), 1e-3)
    ratio = np.clip(image[..., 1], 1e-3, 1.0) / np.clip(image[..., 0], 1e-3, 1.0)
    depth = np.log(np.clip(ratio, 1.0, None)) / delta
    return np.clip(depth, 0.0, depth_cap).astype(np.float32)


def equalize_luminance(image: np.ndarray, scale_min: float = 0.5, scale_max: float = 3.0) -> np.ndarray:
    """Histogram-equalize luminance and reapply it without changing color ratios."""
    luma = image @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    levels = np.clip(np.rint(luma * 255.0), 0, 255).astype(np.int32)
    histogram = np.bincount(levels.ravel(), minlength=256).astype(np.float64)
    nonzero = np.flatnonzero(histogram)
    if nonzero.size < 2:
        return image
    cdf = np.cumsum(histogram)
    cdf_min = cdf[nonzero[0]]
    cdf = (cdf - cdf_min) / max(float(cdf[-1] - cdf_min), 1e-8)
    equalized = cdf[levels].astype(np.float32)
    scale = equalized / np.clip(luma, 1e-4, 1.0)
    scale = np.clip(scale, scale_min, scale_max)
    return np.clip(image * scale[..., None], 0.0, 1.0).astype(np.float32)


def correct_underwater_light(image: np.ndarray, light_config: dict | None) -> np.ndarray:
    """Return a float RGB image in ``[0, 1]`` with absorption and haze reduced."""
    config = light_config or {}
    corrected = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    if corrected.ndim != 3 or corrected.shape[2] != 3 or not config.get("enabled", False):
        return corrected

    attenuation = np.asarray(config.get("attenuation", [0.28, 0.20, 0.08]), dtype=np.float32)
    scatter = np.asarray(config.get("scatter", [0.04, 0.08, 0.14]), dtype=np.float32)
    depth_cap = float(config.get("depth_cap_m", 5.0))
    max_gain = float(config.get("max_gain", 5.0))
    asymmetry = float(config.get("asymmetry", 0.7))
    angle = float(config.get("scatter_angle_deg", 30.0))

    depth = _blur(estimate_depth(corrected, attenuation, depth_cap), sigma=8.0)
    fraction = wide_angle_fraction(asymmetry, angle)
    veil = _blur(corrected, sigma=12.0)
    removal = 1.0 - np.exp(-scatter * fraction * depth[..., None])
    removal = np.clip(removal, 0.0, 0.65)
    direct = np.clip(corrected - removal * veil, 0.0, 1.0)

    gain = np.clip(np.exp(attenuation * depth[..., None]), 1.0, max_gain)
    restored = np.clip(direct * gain, 0.0, 1.0)
    if config.get("equalize", True):
        restored = equalize_luminance(restored)
    return np.ascontiguousarray(restored, dtype=np.float32)
