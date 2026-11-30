"""Baseline: Chambolle's (2004) dual fixed-point iteration with a fixed lambda.

Problem solved
--------------
    min_u  F(u) = 0.5 * ||u - f||_F^2 + lam * TV(u)

Algorithm (Chambolle 2004, Section 3, eq. (9); course guide page 2)
-------------------------------------------------------------------
    p^0 = 0
    g^k = grad( div p^k - f / lam )                              shape 2 x (H, W)
    p^{k+1}_ij = (p^k_ij + tau * g^k_ij) / (1 + tau * |g^k_ij|)   per-pixel 2-vector
    u = f - lam * div p

with tau = 1/8 (inside the paper's proven range tau <= 1/8 for this 2-D discretization).
The denominator keeps |p_ij| <= 1 when p^0 = 0; it is NOT replaced by a projection.

Stopping rule
-------------
Every `check_every` iterations the duality gap G = F(u) - D(p) >= 0 is computed. The loop
stops when the RELATIVE gap G / F(u) <= rtol, or at `max_iter`. Since F is 1-strongly
convex, 0.5 * ||u - u*||^2 <= G, so a small gap certifies closeness to the unique minimizer
u* (a small change between iterates alone would not). The relative form is invariant to
rescaling f and lam together, and does not depend on the (unknown) noise level.
With rtol=None the solver runs exactly `max_iter` iterations (deterministic tests).
Development check (docs/progress.md): rtol=1e-4 kept PSNR within ~0.015 dB of a
60,000-iteration reference for lambda in [0.02, 0.4].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .operators import div, duality_gap, grad

DEFAULT_TAU = 0.125
DEFAULT_MAX_ITER = 10_000
DEFAULT_RTOL = 1e-4         # relative duality gap G / F(u)
DEFAULT_CHECK_EVERY = 20


@dataclass
class TVResult:
    """Output of :func:`chambolle_tv`.

    Attributes
    ----------
    u : (H, W) reconstructed image.
    p1, p2 : (H, W) final dual field.
    lam : regularization weight that was used.
    iterations : number of fixed-point iterations performed.
    gap : final duality gap F(u) - D(p) (absolute, not per pixel); NaN if never checked.
    converged : True if the relative-gap tolerance was met within max_iter.
    gap_history : list of (iteration, gap, F(u)) triples, filled when record_history=True.
    """

    u: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    lam: float
    iterations: int
    gap: float
    converged: bool
    gap_history: list = field(default_factory=list)


def chambolle_tv(
    f: np.ndarray,
    lam: float,
    tau: float = DEFAULT_TAU,
    max_iter: int = DEFAULT_MAX_ITER,
    rtol: float | None = DEFAULT_RTOL,
    check_every: int = DEFAULT_CHECK_EVERY,
    record_history: bool = False,
) -> TVResult:
    """Solve the ROF/TV denoising problem with Chambolle's dual fixed-point iteration.

    Parameters
    ----------
    f : (H, W) array-like, noisy image. Not modified.
    lam : float >= 0, regularization weight. lam == 0 returns a copy of f.
    tau : float, step of the fixed-point iteration (paper: 0 < tau <= 1/8).
    max_iter : int, iteration cap (or exact count when rtol is None).
    rtol : float or None, relative duality-gap tolerance G/F(u); None = fixed count.
    check_every : int, how often (in iterations) the gap is evaluated.
    record_history : bool, store (iteration, gap, F(u)) triples in the result.

    Returns
    -------
    TVResult
    """
    f = np.asarray(f, dtype=float)
    if f.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {f.shape}")
    if not np.all(np.isfinite(f)):
        raise ValueError("input image contains non-finite values")
    if lam < 0:
        raise ValueError("lam must be non-negative")
    if not 0 < tau <= 0.25:
        raise ValueError("tau must lie in (0, 0.25]; the paper proves convergence for tau <= 1/8")

    p1 = np.zeros_like(f)
    p2 = np.zeros_like(f)
    if lam == 0:
        return TVResult(f.copy(), p1, p2, 0.0, 0, 0.0, True, [])

    f_over_lam = f / lam
    gap = float("nan")
    history: list = []
    converged = False
    k = 0
    for k in range(1, max_iter + 1):
        g1, g2 = grad(div(p1, p2) - f_over_lam)
        denom = 1.0 + tau * np.sqrt(g1 * g1 + g2 * g2)
        p1 = (p1 + tau * g1) / denom
        p2 = (p2 + tau * g2) / denom

        if rtol is not None and (k % check_every == 0 or k == max_iter):
            gap, primal = duality_gap(p1, p2, f, lam, return_primal=True)
            if record_history:
                history.append((k, gap, primal))
            if gap <= rtol * primal:
                converged = True
                break

    if rtol is None:
        gap, primal = duality_gap(p1, p2, f, lam, return_primal=True)
        if record_history:
            history.append((k, gap, primal))

    u = f - lam * div(p1, p2)
    return TVResult(u, p1, p2, float(lam), k, float(gap), converged, history)


def denoise_fixed(f: np.ndarray, lam: float, **solver_kwargs) -> TVResult:
    """BASELINE method: TV denoising with one fixed lambda for every image.

    `lam` is chosen once on validation images (see run_experiments.py) and then held fixed.
    """
    return chambolle_tv(f, lam, **solver_kwargs)
