"""Synthetic test images and the seed splits.

All images are SYNTHETIC: piecewise-constant rectangles and disks on a background, with
intensities in [0.15, 0.9], plus additive i.i.d. Gaussian noise N(0, sigma^2). Noise is
not clipped, so the additive Gaussian observation model holds exactly.

Splits (seeds never overlap)
----------------------------
development : seeds    0 -   9   debugging, lambda-vs-sigma scaling study (clean truth allowed)
validation  : seeds  100 - 119   choosing lambda (baseline) and kappa (modified)
test        : seeds 1000 - 1029  final comparison only; never used for any choice
stress      : seeds 2000 - 2029  textured images (checkerboard region), test-only

Pairing: for a given seed the clean image is identical for every sigma and every method,
and the standard-normal noise pattern is identical across sigma (only its scale changes).
"""

from __future__ import annotations

import numpy as np

SPLITS = {
    "development": list(range(0, 10)),
    "validation": list(range(100, 120)),
    "test": list(range(1000, 1030)),
    "stress": list(range(2000, 2030)),
}


def make_image(seed: int, size: int = 96, sigma: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Course-guide generator: 4 rectangles + 2 disks on a 0.15 background.

    Parameters
    ----------
    seed : int, random seed (controls shapes, intensities and noise).
    size : int, image is (size, size).
    sigma : float, noise standard deviation.

    Returns
    -------
    clean, noisy : two (size, size) float arrays.
    """
    if size < 32:
        raise ValueError("size must be at least 32 for the guide's shape ranges")
    rng = np.random.default_rng(seed)
    clean = np.full((size, size), 0.15)
    yy, xx = np.mgrid[:size, :size]

    for _ in range(4):
        row, col = rng.integers(0, size - 20, size=2)
        height, width = rng.integers(10, 22, size=2)
        clean[row:row + height, col:col + width] = rng.uniform(0.3, 0.9)

    for _ in range(2):
        cy, cx = rng.integers(15, size - 15, size=2)
        radius = rng.integers(6, 14)
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
        clean[mask] = rng.uniform(0.3, 0.9)

    noisy = clean + sigma * rng.normal(size=clean.shape)
    return clean, noisy


def make_textured_image(
    seed: int,
    size: int = 96,
    sigma: float = 0.05,
    cell: int = 2,
    amplitude: float = 0.2,
    region_frac: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stress-case image: the guide's image plus a checkerboard added to a square region.

    The checkerboard has square cells of `cell` pixels, values +/- amplitude/2 around the
    underlying image, and a random phase so it is not aligned with the noise estimator's
    pixel pairs. Fine, real texture like this is exactly what a small-TV prior removes, and
    it also inflates the MAD noise estimate (adjacent-pixel differences straddle cell edges).

    Parameters
    ----------
    seed, size, sigma : as in :func:`make_image` (shapes are identical for the same seed).
    cell : int, side of one checkerboard square in pixels.
    amplitude : float, peak-to-peak checkerboard contrast.
    region_frac : float, side of the textured square as a fraction of `size`.

    Returns
    -------
    clean : (size, size) clean image including texture.
    noisy : (size, size) clean + N(0, sigma^2) noise.
    texture_mask : (size, size) bool, True inside the textured square.
    texture : (size, size) the added checkerboard component (zero outside the mask).
    """
    base, _ = make_image(seed, size=size, sigma=0.0)
    rng = np.random.default_rng(10_000 + seed)  # separate stream for texture placement
    side = int(round(region_frac * size))
    r0, c0 = rng.integers(0, size - side + 1, size=2)
    phase_r, phase_c = rng.integers(0, 2 * cell, size=2)
    yy, xx = np.mgrid[:side, :side]
    board = (((yy + phase_r) // cell + (xx + phase_c) // cell) % 2) * 2.0 - 1.0
    texture = np.zeros((size, size))
    texture[r0:r0 + side, c0:c0 + side] = 0.5 * amplitude * board
    mask = texture != 0
    clean = base + texture
    noise_rng = np.random.default_rng(20_000 + seed)
    noisy = clean + sigma * noise_rng.normal(size=clean.shape)
    return clean, noisy, mask, texture
