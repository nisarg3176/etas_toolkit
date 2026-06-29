"""Unit tests for triggering kernels and the magnitude distribution.

Covers normalisation (integral to unity), monotonicity, and parameter-validation
errors for the temporal, spatial, productivity and Gutenberg-Richter components.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate

from etas.kernels.magnitude import (
    estimate_b_value,
    gutenberg_richter_pdf,
    gutenberg_richter_survival,
    simulate_magnitudes,
)
from etas.kernels.productivity import productivity
from etas.kernels.spatial import simulate_spatial_offsets, spatial_kernel
from etas.kernels.temporal import omori_integral, omori_kernel, simulate_omori_times


def test_omori_normalisation():
    value, _ = integrate.quad(lambda t: float(omori_kernel(t, 0.02, 1.3)),
                              0.0, np.inf)
    assert value == pytest.approx(1.0, abs=1e-4)


def test_omori_integral_matches_cdf():
    # G(inf) - G(0) should equal 1.
    assert omori_integral(0.0, 1e15, 0.05, 1.5) == pytest.approx(1.0, abs=1e-3)


def test_omori_rejects_bad_params():
    with pytest.raises(ValueError):
        omori_kernel(1.0, c=-1.0, p=1.3)
    with pytest.raises(ValueError):
        omori_kernel(1.0, c=0.02, p=1.0)


def test_omori_acausal_is_zero():
    assert omori_kernel(-5.0, 0.02, 1.3) == 0.0


def test_spatial_normalisation():
    value, _ = integrate.quad(
        lambda r: float(spatial_kernel(r, 4.0, 2.0, 0.8, 1.9, 3.0)) * 2 * np.pi * r,
        0.0, np.inf, limit=400,
    )
    assert value == pytest.approx(1.0, abs=1e-3)


def test_spatial_rejects_bad_params():
    with pytest.raises(ValueError):
        spatial_kernel(1.0, 4.0, d=-1.0, gamma=0.8, q=1.9, m_ref=3.0)
    with pytest.raises(ValueError):
        spatial_kernel(1.0, 4.0, d=2.0, gamma=0.8, q=1.0, m_ref=3.0)


def test_productivity_reference():
    # At m == m_ref productivity equals K.
    assert productivity(3.0, k=0.5, alpha=1.2, m_ref=3.0) == pytest.approx(0.5)


def test_productivity_monotone_in_magnitude():
    vals = productivity([3.0, 4.0, 5.0], k=0.5, alpha=1.2, m_ref=3.0)
    assert np.all(np.diff(vals) > 0)


def test_gr_pdf_normalisation():
    beta = 1.0 * np.log(10.0)
    value, _ = integrate.quad(lambda m: float(gutenberg_richter_pdf(m, beta, 3.0)),
                              3.0, 12.0)
    assert value == pytest.approx(1.0, abs=1e-4)


def test_gr_survival_at_mc_is_one():
    beta = 1.0 * np.log(10.0)
    assert gutenberg_richter_survival(3.0, beta, 3.0) == pytest.approx(1.0)


def test_b_value_recovery():
    rng = np.random.default_rng(0)
    beta = 1.0 * np.log(10.0)
    mags = simulate_magnitudes(20000, beta, 3.0, rng=rng)
    assert estimate_b_value(mags, 3.0) == pytest.approx(1.0, abs=0.05)


def test_simulate_omori_times_distribution():
    rng = np.random.default_rng(1)
    t = simulate_omori_times(0.05, 1.3, 50000, rng)
    # All non-negative; empirical CDF matches the analytic Omori CDF at a point.
    assert np.all(t >= 0.0)
    target = 1.0
    empirical = np.mean(t <= target)
    analytic = omori_integral(0.0, target, 0.05, 1.3)
    assert empirical == pytest.approx(float(analytic), abs=0.02)


def test_simulate_spatial_offsets_isotropy():
    rng = np.random.default_rng(2)
    dx, dy = simulate_spatial_offsets(np.full(40000, 4.0), 2.0, 0.8, 1.9, 3.0, rng)
    # Mean offset should be ~0 by isotropy.
    assert abs(dx.mean()) < 0.5
    assert abs(dy.mean()) < 0.5
