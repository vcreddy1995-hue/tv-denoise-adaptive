"""Discrete operators and objectives for isotropic total-variation (TV) denoising.

Notation (matches the course guide and Chambolle, 2004)
--------------------------------------------------------
f      : observed noisy image, array of shape (H, W), float.
u      : candidate / reconstructed image, shape (H, W).
p      : dual vector field, a pair (p1, p2) of arrays, each shape (H, W).
lam    : regularization weight lambda > 0 (same units as the image intensity).

Forward differences with a zero last row / column (Neumann-type boundary):

    (D1 u)[i, j] = u[i+1, j] - u[i, j]   for i < H-1,  0 on the last row
    (D2 u)[i, j] = u[i, j+1] - u[i, j]   for j < W-1,  0 on the last column

`div` is defined as the negative adjoint of `grad`, i.e. <grad u, p> = -<u, div p>,
which fixes both its signs and its boundary treatment.
"""

from __future__ import annotations

import numpy as np


def grad(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward-difference gradient.

    Parameters
    ----------
    u : (H, W) array.

    Returns
    -------
    (a, b) : two (H, W) arrays, vertical (row) and horizontal (column) differences.
    """
    a = np.zeros_like(u)
    b = np.zeros_like(u)
    a[:-1] = u[1:] - u[:-1]
    b[:, :-1] = u[:, 1:] - u[:, :-1]
    return a, b


def div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Discrete divergence, the negative adjoint of :func:`grad`.

    Parameters
    ----------
    a, b : (H, W) arrays, the two components of a vector field p.

    Returns
    -------
    (H, W) array with <grad(u), (a, b)> = -<u, div(a, b)> for every u.
    """
    out = np.zeros_like(a)
    out[:-1] += a[:-1]
    out[1:] -= a[:-1]
    out[:, :-1] += b[:, :-1]
    out[:, 1:] -= b[:, :-1]
    return out


def gradient_magnitude(u: np.ndarray) -> np.ndarray:
    """Per-pixel Euclidean length sqrt((D1 u)^2 + (D2 u)^2), shape (H, W)."""
    a, b = grad(u)
    return np.sqrt(a * a + b * b)


def total_variation(u: np.ndarray) -> float:
    """Isotropic TV(u) = sum_ij sqrt((D1 u)_ij^2 + (D2 u)_ij^2)."""
    return float(gradient_magnitude(u).sum())


def primal_objective(u: np.ndarray, f: np.ndarray, lam: float) -> float:
    """F(u) = 0.5 * ||u - f||_F^2 + lam * TV(u)."""
    r = u - f
    return float(0.5 * np.sum(r * r) + lam * total_variation(u))


def dual_objective(p1: np.ndarray, p2: np.ndarray, f: np.ndarray, lam: float) -> float:
    """D(p) = 0.5 * ||f||^2 - 0.5 * ||f - lam * div p||^2, valid for |p_ij| <= 1.

    Derivation: TV(u) = max_{|p_ij|<=1} -<u, div p>. Minimizing the Lagrangian
    0.5||u - f||^2 - lam <u, div p> over u gives u = f + lam div p; replacing p by -p
    (the constraint set is symmetric) gives the guide's convention u = f - lam div p
    and the value above. Weak duality: D(p) <= F(u) for every u and feasible p.
    """
    r = f - lam * div(p1, p2)
    return float(0.5 * np.sum(f * f) - 0.5 * np.sum(r * r))


def duality_gap(p1, p2, f, lam, return_primal: bool = False):
    """Gap F(u) - D(p) >= 0 for the image u = f - lam * div p recovered from p.

    Because F is 1-strongly convex, 0.5 * ||u - u*||^2 <= F(u) - F(u*) <= gap,
    so a small gap *certifies* that u is close to the unique minimizer u*.

    Returns the gap (float), or (gap, F(u)) when return_primal=True.
    """
    d = div(p1, p2)
    u = f - lam * d
    primal = primal_objective(u, f, lam)
    dual = float(0.5 * np.sum(f * f) - 0.5 * np.sum(u * u))   # D(p), since f - lam div p = u
    gap = primal - dual
    return (gap, primal) if return_primal else gap
