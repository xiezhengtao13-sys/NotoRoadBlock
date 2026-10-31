"""Cloud screening of bi-temporal chips.

A pixel is cloud-like when it is bright, unsaturated and smooth. Bright smooth surfaces that exist in both acquisitions
(white roofs, greenhouses, concrete) are not clouds, so only the cloud-like pixels of one chip that are absent from the
other chip (dilated by a few pixels to tolerate the misregistration) count. The fractions are computed over the whole
chip and over the road corridor of the target segment.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter

V_MIN, S_MAX, GRAD_MAX, DILATE = 0.72, 0.16, 4.0, 4
CORRIDOR_PX = 17  # road corridor of the review outline (about 8 m on each side of the 6 m road mask)
CORRIDOR_MAX, CHIP_MAX = 0.30, 0.50  # reject a chip when its road corridor or the whole chip is cloudy,
GREY_CHIP, GREY_CORRIDOR = 0.30, 0.10  # or when a large, partly grey cloud also reaches the road corridor


def cloud_mask(rgb: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float32) / 255.0
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    g = (a @ np.array([0.299, 0.587, 0.114], np.float32)) * 255.0
    grad = np.zeros_like(g)
    grad[1:, :] += np.abs(np.diff(g, axis=0)); grad[:, 1:] += np.abs(np.diff(g, axis=1))
    return (mx >= V_MIN) & (sat <= S_MAX) & (uniform_filter(grad, 9) <= GRAD_MAX)


def corridor(road_mask: np.ndarray) -> np.ndarray:
    return binary_dilation(road_mask > 0, iterations=CORRIDOR_PX)


def new_cloud(rgb: np.ndarray, other: np.ndarray | None, road_corridor: np.ndarray) -> tuple[float, float]:
    """Share of cloud-like pixels in rgb that are not cloud-like in the other acquisition: in the road corridor and in
    the whole chip."""
    m = cloud_mask(rgb)
    if other is not None:
        m &= ~binary_dilation(cloud_mask(other), iterations=DILATE)
    return float(m[road_corridor].mean()), float(m.mean())


def is_cloudy(rgb: np.ndarray, other: np.ndarray | None, road_corridor: np.ndarray) -> bool:
    corr, chip = new_cloud(rgb, other, road_corridor)
    return corr > CORRIDOR_MAX or chip > CHIP_MAX or (chip > GREY_CHIP and corr > GREY_CORRIDOR)
