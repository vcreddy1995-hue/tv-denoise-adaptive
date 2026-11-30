"""Verification checks for the modification, data generators, metrics and statistics.

Run from the repository root:   python -m pytest -q
"""

import numpy as np
import pytest

from src.baseline import chambolle_tv, denoise_fixed
from src.data import SPLITS, make_image, make_textured_image
from src.metrics import edge_mask, mse, psnr, texture_retention
from src.modified import adaptive_lambda, denoise_adaptive, estimate_sigma
from src.stats import paired_summary


# ---------------------------------------------------------------- noise estimate

@pytest.mark.parametrize("sigma", [0.02, 0.05, 0.2])
def test_sigma_estimate_on_pure_noise(sigma):
    rng = np.random.default_rng(0)
    noise = sigma * rng.normal(size=(256, 256))
    assert abs(estimate_sigma(noise) / sigma - 1) < 0.05


def test_sigma_estimate_constant_image_is_zero_and_odd_width_ok():
    assert estimate_sigma(np.full((10, 11), 0.4)) == 0.0


def test_sigma_estimate_is_shift_invariant_and_scale_equivariant():
    _, f = make_image(5, sigma=0.1)
    s = estimate_sigma(f)
    assert np.isclose(estimate_sigma(f + 3.0), s, rtol=1e-9)
    assert np.isclose(estimate_sigma(2.5 * f), 2.5 * s, rtol=1e-12)


def test_sigma_estimate_does_not_mutate_input():
    _, f = make_image(6)
    before = f.copy()
    estimate_sigma(f)
    np.testing.assert_array_equal(f, before)


# ---------------------------------------------------------------- the adaptive rule

def test_adaptive_lambda_is_kappa_times_sigma_hat():
    _, f = make_image(8, sigma=0.2)
    lam, s = adaptive_lambda(f, 1.3)
    assert s == estimate_sigma(f)
    assert lam == pytest.approx(1.3 * s)
    lam_fixed, s_fixed = adaptive_lambda(f, 1.3, sigma=0.1)
    assert (lam_fixed, s_fixed) == (pytest.approx(0.13), 0.1)


def test_modified_differs_from_baseline_only_in_lambda():
    """denoise_adaptive must equal the baseline solver run at lambda = kappa * sigma_hat."""
    _, f = make_image(9, size=48, sigma=0.1)
    res, s = denoise_adaptive(f, 1.1, rtol=None, max_iter=150)
    ref = denoise_fixed(f, 1.1 * s, rtol=None, max_iter=150)
    np.testing.assert_array_equal(res.u, ref.u)
    assert res.iterations == ref.iterations


def test_ablation_switch_recovers_the_fixed_lambda_baseline():
    """With sigma frozen to a constant c, the modified method is a fixed-lambda method."""
    _, f = make_image(10, size=48, sigma=0.05)
    kappa, c = 1.2, 0.09
    res, _ = denoise_adaptive(f, kappa, sigma=c, rtol=None, max_iter=120)
    ref = chambolle_tv(f, kappa * c, rtol=None, max_iter=120)
    np.testing.assert_array_equal(res.u, ref.u)


def test_modified_method_is_intensity_scale_equivariant():
    """Rescaling the image rescales sigma_hat, lambda and the minimizer: T(c f) = c T(f).

    A fixed lambda does not have this property, which is one motivation for the change.
    """
    _, f = make_image(11, size=48, sigma=0.1)
    c = 3.0
    u1, _ = denoise_adaptive(f, 1.0, rtol=None, max_iter=200)
    u2, _ = denoise_adaptive(c * f, 1.0, rtol=None, max_iter=200)
    np.testing.assert_allclose(u2.u, c * u1.u, rtol=1e-10, atol=1e-12)
    b1 = denoise_fixed(f, 0.1, rtol=None, max_iter=200).u
    b2 = denoise_fixed(c * f, 0.1, rtol=None, max_iter=200).u
    assert np.max(np.abs(b2 - c * b1)) > 1e-3


def test_modified_output_shape_finite_and_mean_preserved():
    _, f = make_image(12, size=40, sigma=0.2)
    before = f.copy()
    res, _ = denoise_adaptive(f, 1.0)
    assert res.u.shape == f.shape and np.all(np.isfinite(res.u))
    assert abs(res.u.mean() - f.mean()) < 1e-12
    np.testing.assert_array_equal(f, before)


# ---------------------------------------------------------------- data

def test_generators_are_deterministic_and_paired_across_sigma():
    c1, n1 = make_image(3, sigma=0.05)
    c2, n2 = make_image(3, sigma=0.20)
    c3, n3 = make_image(3, sigma=0.05)
    np.testing.assert_array_equal(c1, c2)      # same clean image for every sigma
    np.testing.assert_array_equal(n1, n3)      # reproducible
    np.testing.assert_allclose((n2 - c2) / 0.20, (n1 - c1) / 0.05)  # same noise pattern


def test_noise_level_and_range_of_synthetic_images():
    clean, noisy = make_image(4, sigma=0.1)
    assert clean.min() >= 0.15 and clean.max() <= 0.9
    assert abs(np.std(noisy - clean) - 0.1) < 0.005


def test_textured_image_components_are_consistent():
    clean, noisy, mask, texture = make_textured_image(2001, sigma=0.05)
    base, _ = make_image(2001, sigma=0.0)
    np.testing.assert_allclose(clean, base + texture)
    assert np.all(texture[~mask] == 0) and np.all(np.abs(texture[mask]) == 0.1)


def test_seed_splits_are_disjoint_and_large_enough():
    sets = [set(v) for v in SPLITS.values()]
    assert sum(len(s) for s in sets) == len(set().union(*sets))
    assert len(SPLITS["test"]) >= 20 and len(SPLITS["stress"]) >= 20


# ---------------------------------------------------------------- metrics and stats

def test_psnr_known_values():
    u = np.zeros((4, 4))
    assert psnr(u, u) == float("inf")
    assert psnr(u + 0.1, u) == pytest.approx(20.0)
    assert mse(u + 0.1, u) == pytest.approx(0.01)


def test_edge_mask_marks_both_sides_of_a_step():
    clean = np.zeros((6, 6))
    clean[:, 3:] = 1.0
    m = edge_mask(clean, width=0)
    assert m[:, 2].all() and m[:, 3].all() and not m[:, [0, 1, 4, 5]].any()
    assert edge_mask(clean, width=1)[:, 1:5].all()


def test_texture_retention_endpoints():
    clean, _, mask, texture = make_textured_image(2002)
    base = clean - texture
    assert texture_retention(clean, base, texture, mask) == pytest.approx(1.0)
    assert texture_retention(base, base, texture, mask) == pytest.approx(0.0)


def test_paired_summary_on_known_differences():
    old = np.zeros(5)
    new = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    s = paired_summary(new, old)
    assert s["mean_diff"] == 3.0 and s["wins"] == 5 and s["n"] == 5
    assert s["ci_low"] < 3.0 < s["ci_high"]
    # t(0.975, 4) = 2.776; sd = 1.5811 -> half width 1.963
    assert s["ci_high"] - 3.0 == pytest.approx(2.776 * 1.5811 / np.sqrt(5), rel=1e-3)
