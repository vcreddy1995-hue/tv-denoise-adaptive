"""Image-quality metrics. All functions take (H, W) float arrays; u_hat is the estimate.

Primary metric (fixed before running the final experiments): PSNR in dB, larger is better.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def mse(u_hat: np.ndarray, u: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean squared error, optionally restricted to the pixels where `mask` is True."""
    d = (u_hat - u) ** 2
    return float(d[mask].mean() if mask is not None else d.mean())


def psnr(u_hat: np.ndarray, u: np.ndarray, peak: float = 1.0) -> float:
    """Peak signal-to-noise ratio 10 log10(peak^2 / MSE) in dB; +inf for zero error."""
    m = mse(u_hat, u)
    return float("inf") if m == 0 else float(10.0 * np.log10(peak ** 2 / m))


def edge_mask(clean: np.ndarray, width: int = 1) -> np.ndarray:
    """Pixels within `width` pixels of an intensity jump in the clean image.

    A pixel is an edge pixel if it differs from any 4-neighbour; the set is then dilated
    `width` times. Returns a boolean (H, W) array. The complement is the 'flat' region.
    """
    jump = np.zeros(clean.shape, dtype=bool)
    dv = clean[1:, :] != clean[:-1, :]
    dh = clean[:, 1:] != clean[:, :-1]
    jump[1:, :] |= dv
    jump[:-1, :] |= dv
    jump[:, 1:] |= dh
    jump[:, :-1] |= dh
    if width > 0:
        jump = ndimage.binary_dilation(jump, iterations=width)
    return jump


def texture_retention(u_hat: np.ndarray, base: np.ndarray, texture: np.ndarray,
                      mask: np.ndarray) -> float:
    """Fraction of a known texture component kept in the reconstruction.

    r = sum_mask (u_hat - base) * t / sum_mask t^2, where base is the clean image without
    texture and t the added texture. r = 1: texture fully kept; r = 0: texture erased.
    """
    t = texture[mask]
    return float(np.sum((u_hat - base)[mask] * t) / np.sum(t * t))
