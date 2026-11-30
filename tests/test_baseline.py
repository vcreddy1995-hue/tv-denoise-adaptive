"""Verification checks for the operators and the baseline Chambolle solver.

Run from the repository root:   python -m pytest -q
"""

import numpy as np
import pytest

from src.baseline import chambolle_tv, denoise_fixed
from src.data import make_image
from src.operators import (
    div,
    dual_objective,
    duality_gap,
    grad,
    primal_objective,
    total_variation,
)

RNG = np.random.default_rng(12345)


# ---------------------------------------------------------------- operators

@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (6, 1), (5, 8), (32, 32)])
def test_div_is_negative_adjoint_of_grad(shape):
    """<grad u, p> = -<u, div p> for random u and p (defines div and its boundary)."""
    u = RNG.normal(size=shape)
    p1, p2 = RNG.normal(size=shape), RNG.normal(size=shape)
    a, b = grad(u)
    lhs = np.sum(a * p1) + np.sum(b * p2)
    rhs = -np.sum(u * div(p1, p2))
    assert np.isclose(lhs, rhs, rtol=1e-12, atol=1e-12)


def test_grad_boundary_and_hand_values():
    u = np.array([[0.0, 1.0], [1.0, 1.0]])
    a, b = grad(u)
    np.testing.assert_array_equal(a, [[1.0, 0.0], [0.0, 0.0]])  # last row is zero
    np.testing.assert_array_equal(b, [[1.0, 0.0], [0.0, 0.0]])  # last column is zero
    # isotropic: one pixel with gradient (1, 1) contributes sqrt(2), not 2
    assert np.isclose(total_variation(u), np.sqrt(2.0))
    assert np.isclose(total_variation(np.array([[0.0, 1.0], [0.0, 1.0]])), 2.0)


def test_weak_duality_holds_for_random_feasible_points():
    """D(p) <= F(u) for any u and any p with |p_ij| <= 1 (checks the dual formula)."""
    f = RNG.normal(size=(9, 11))
    for _ in range(50):
        u = RNG.normal(size=f.shape)
        p1, p2 = RNG.normal(size=f.shape), RNG.normal(size=f.shape)
        scale = np.maximum(1.0, np.sqrt(p1 ** 2 + p2 ** 2))
        p1, p2 = p1 / scale, p2 / scale
        lam = RNG.uniform(0.01, 2.0)
        assert dual_objective(p1, p2, f, lam) <= primal_objective(u, f, lam) + 1e-10


# ---------------------------------------------------------------- solver: hand examples

@pytest.mark.parametrize("lam, expected", [(0.2, [0.2, 0.8]), (0.45, [0.45, 0.55]),
                                           (1.0, [0.5, 0.5]), (3.0, [0.5, 0.5])])
def test_two_pixel_hand_computable_example(lam, expected):
    """f = [0, 1]: minimize 0.5(u1^2 + (u2-1)^2) + lam |u2 - u1|.

    By hand: for lam < 1/2 the jump shrinks by lam from each side, u = [lam, 1 - lam];
    for lam >= 1/2 the two values merge at the mean, u = [0.5, 0.5].
    """
    f = np.array([[0.0, 1.0]])
    res = chambolle_tv(f, lam, rtol=None, max_iter=3000)
    np.testing.assert_allclose(res.u, [expected], atol=1e-6)


def test_constant_image_stays_constant():
    f = np.full((20, 30), 0.37)
    res = chambolle_tv(f, 0.1, rtol=None, max_iter=50)
    np.testing.assert_array_equal(res.u, f)


def test_lambda_zero_returns_input_copy():
    _, f = make_image(1, size=32)
    res = chambolle_tv(f, 0.0)
    np.testing.assert_array_equal(res.u, f)
    assert res.u is not f


def test_very_large_lambda_gives_the_mean_image():
    """As lam grows the TV term dominates and the minimizer is the constant mean(f)."""
    f = RNG.uniform(size=(6, 6))
    res = chambolle_tv(f, 50.0, rtol=1e-12, max_iter=200_000, check_every=100)
    np.testing.assert_allclose(res.u, np.full_like(f, f.mean()), atol=1e-4)


# ---------------------------------------------------------------- solver: properties

@pytest.fixture(scope="module")
def solved():
    clean, f = make_image(7, size=48, sigma=0.1)
    f_before = f.copy()
    res = chambolle_tv(f, 0.08, record_history=True)
    return f, f_before, res


def test_shapes_finite_and_no_input_mutation(solved):
    f, f_before, res = solved
    assert res.u.shape == f.shape and res.p1.shape == f.shape and res.p2.shape == f.shape
    assert np.all(np.isfinite(res.u))
    np.testing.assert_array_equal(f, f_before)


def test_mean_is_preserved(solved):
    """sum(div p) = 0, so mean(u) = mean(f) up to roundoff."""
    f, _, res = solved
    assert abs(res.u.mean() - f.mean()) < 1e-12


def test_dual_field_stays_feasible(solved):
    _, _, res = solved
    assert np.max(np.sqrt(res.p1 ** 2 + res.p2 ** 2)) <= 1.0 + 1e-12


def test_gap_is_nonnegative_decreases_and_meets_tolerance(solved):
    f, _, res = solved
    gaps = np.array([g for _, g, _ in res.gap_history])
    assert np.all(gaps >= -1e-9)
    assert gaps[-1] < gaps[0]
    assert res.converged
    assert res.gap <= 1e-4 * primal_objective(res.u, f, res.lam) + 1e-12


def test_objective_beats_noisy_and_mean_images(solved):
    f, _, res = solved
    F = primal_objective(res.u, f, res.lam)
    assert F < primal_objective(f, f, res.lam)
    assert F < primal_objective(np.full_like(f, f.mean()), f, res.lam)


def test_random_perturbations_do_not_lower_the_objective():
    """Near-optimality: no small random perturbation improves F by more than the gap."""
    _, f = make_image(3, size=32, sigma=0.1)
    res = chambolle_tv(f, 0.08, rtol=1e-9, max_iter=200_000)
    F = primal_objective(res.u, f, 0.08)
    for _ in range(30):
        v = res.u + 1e-3 * RNG.normal(size=f.shape)
        assert primal_objective(v, f, 0.08) >= F - res.gap - 1e-12


def test_fixed_iteration_mode_is_deterministic():
    _, f = make_image(2, size=32)
    r1 = chambolle_tv(f, 0.1, rtol=None, max_iter=100)
    r2 = denoise_fixed(f, 0.1, rtol=None, max_iter=100)
    assert r1.iterations == r2.iterations == 100
    np.testing.assert_array_equal(r1.u, r2.u)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        chambolle_tv(np.zeros((3, 3, 3)), 0.1)
    with pytest.raises(ValueError):
        chambolle_tv(np.array([[np.nan, 0.0]]), 0.1)
    with pytest.raises(ValueError):
        chambolle_tv(np.zeros((3, 3)), -1.0)


# ---------------------------------------------------------------- optional external reference

def test_agrees_with_scikit_image_reference_if_installed():
    """OPTIONAL validation against an independent implementation (not used by the project).

    scikit-image's denoise_tv_chambolle(image, weight) solves the same ROF problem with
    weight = lam (van der Walt et al., 2014). Skipped when scikit-image is not installed.
    """
    restoration = pytest.importorskip("skimage.restoration")
    _, f = make_image(4, size=40, sigma=0.1)
    ours = chambolle_tv(f, 0.08, rtol=1e-10, max_iter=200_000).u
    theirs = restoration.denoise_tv_chambolle(f, weight=0.08, eps=1e-12, max_num_iter=200_000)
    assert np.max(np.abs(ours - theirs)) < 1e-4
