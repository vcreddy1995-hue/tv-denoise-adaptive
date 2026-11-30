"""Modification: a noise-adaptive regularization weight  lambda = kappa * sigma_hat(f).

What changes (and nothing else)
-------------------------------
Baseline : lambda is ONE number, chosen on validation images, used for every test image.
Modified : lambda is recomputed for each image from that image alone,

    sigma_hat = MAD noise estimate of f        (course guide, page 3)
    lambda    = kappa * sigma_hat              (kappa chosen on the same validation images)

The solver (src/baseline.py: chambolle_tv), its tau, stopping rule and iteration cap are
identical. Only the line that sets lambda differs.

Why lambda proportional to sigma (not sigma^2)
----------------------------------------------
* MAP reading (guide page 1): lambda = alpha * sigma^2 for a FIXED prior strength alpha.
  But the TV prior is not the true image distribution, so alpha is not fixed in practice.
* Meyer (2001): the minimizer is flat on a region when lambda exceeds the dual ("G") norm
  of the oscillation to be removed. That norm is 1-homogeneous, ||sigma n||_G = sigma ||n||_G,
  so the lambda needed to flatten pure noise grows linearly with sigma.
* Development data (docs/progress.md): the PSNR-optimal lambda on dev images fits
  lambda* ~ sigma^1.03 (log-log slope), with lambda*/sigma ~ 1.0-1.15.
Related parameter-selection ideas (acknowledged, not reproduced): Morozov's discrepancy
principle, which Chambolle (2004, Sec. 4) uses to pick lambda so that ||u - f||^2 = N sigma^2;
Donoho & Johnstone's (1994) sigma-proportional wavelet thresholds with the same MAD estimate;
SURE-based selection (Stein, 1981).
"""

from __future__ import annotations

import numpy as np

from .baseline import TVResult, chambolle_tv

MAD_TO_SIGMA = 0.67449  # median |Z| for Z ~ N(0, 1)


def estimate_sigma(noisy: np.ndarray) -> float:
    """Course-guide MAD noise estimate from horizontal neighbour differences.

    Non-overlapping pixel pairs (columns 2k, 2k+1) give differences with variance 2 sigma^2
    in flat regions; dividing by sqrt(2) restores sigma^2. The median absolute deviation is
    robust to the minority of pairs that straddle an edge, and 0.67449 converts a Gaussian
    MAD to a standard deviation. Edges and texture bias the estimate upward.

    Parameters
    ----------
    noisy : (H, W) array with W >= 2. Not modified.

    Returns
    -------
    sigma_hat : float >= 0.
    """
    noisy = np.asarray(noisy, dtype=float)
    usable = 2 * (noisy.shape[1] // 2)
    if usable < 2:
        raise ValueError("need at least two columns to estimate noise")
    differences = (noisy[:, 1:usable:2] - noisy[:, :usable:2]) / np.sqrt(2.0)
    centre = np.median(differences)
    mad = np.median(np.abs(differences - centre))
    return float(mad / MAD_TO_SIGMA)


def adaptive_lambda(noisy: np.ndarray, kappa: float, sigma: float | None = None) -> tuple[float, float]:
    """Return (lambda, sigma_used) with lambda = kappa * sigma_used.

    sigma=None (the modified method) uses sigma_hat = estimate_sigma(noisy).
    Passing a number replaces the estimate. This is used ONLY for the ablation (a constant)
    and for the oracle reference (true sigma), never for the assessed method.
    """
    if kappa < 0:
        raise ValueError("kappa must be non-negative")
    sigma_used = estimate_sigma(noisy) if sigma is None else float(sigma)
    return kappa * sigma_used, sigma_used


def denoise_adaptive(noisy: np.ndarray, kappa: float, sigma: float | None = None,
                     **solver_kwargs) -> tuple[TVResult, float]:
    """MODIFIED method: TV denoising with lambda = kappa * sigma_hat(noisy).

    Returns (result, sigma_used). Solver keyword arguments are passed unchanged to
    chambolle_tv, so baseline and modified share tau, stopping rule and iteration cap.
    """
    lam, sigma_used = adaptive_lambda(noisy, kappa, sigma)
    return chambolle_tv(noisy, lam, **solver_kwargs), sigma_used
