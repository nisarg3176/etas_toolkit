"""Tests for m_c estimation, validation, and the stability safeguards."""

from __future__ import annotations

import numpy as np
import pytest

from etas import (
    Catalog,
    ETASCalibrator,
    estimate_mc,
    simulate_catalog,
    validate_mc,
    validate_model,
)
from etas.model.completeness import (
    estimate_mc_b_stability,
    estimate_mc_goodness_of_fit,
    estimate_mc_ks,
    estimate_mc_maxc,
)
from etas.model.parameters import ETASParameters
from etas.utils.transforms import LocalProjection


def _gr_sample(n: int, b: float, m_c: float, seed: int = 0) -> np.ndarray:
    """Draw a complete GR sample above m_c (no incompleteness)."""
    rng = np.random.default_rng(seed)
    beta = b * np.log(10.0)
    return m_c - np.log(1.0 - rng.uniform(size=n)) / beta


def _incomplete_catalog(seed: int = 0) -> np.ndarray:
    """GR sample complete at 3.6, with sub-3.6 events thinned out."""
    rng = np.random.default_rng(seed)
    mags = _gr_sample(8000, b=1.0, m_c=2.0, seed=seed)
    # detection probability ramps in below 3.6
    p_det = np.clip((mags - 3.0) / 0.6, 0.0, 1.0)
    return mags[rng.uniform(size=mags.size) < p_det]


@pytest.mark.parametrize("method", ["maxc", "mbs", "gft", "ks"])
def test_mc_estimators_recover_completeness(method):
    """All estimators should land near the true completeness (~3.6)."""
    mags = _incomplete_catalog(seed=1)
    est = estimate_mc(mags, method=method)
    assert 3.3 <= est.m_c <= 4.1, f"{method} gave m_c={est.m_c}"


def test_mc_estimators_direct():
    mags = _incomplete_catalog(seed=2)
    for fn in (estimate_mc_maxc, estimate_mc_b_stability,
               estimate_mc_goodness_of_fit, estimate_mc_ks):
        est = fn(mags)
        assert est.m_c > 3.0


def test_validate_mc_flags_below_minimum():
    """m_c below the smallest recorded magnitude must be flagged."""
    mags = _gr_sample(2000, b=1.0, m_c=3.6, seed=3)
    ok, msg = validate_mc(mags, 3.0)
    assert not ok and "below" in msg.lower()


def test_validate_mc_accepts_consistent():
    mags = _incomplete_catalog(seed=4)
    est = estimate_mc(mags, "maxc").m_c
    ok, _ = validate_mc(mags, est)
    assert ok


def test_b_value_correct_at_estimated_mc():
    """b recovers ~1.0 at the estimated m_c (vs being biased low below it)."""
    mags = _incomplete_catalog(seed=5)
    est = estimate_mc(mags, "mbs")
    assert 0.8 <= est.b_value <= 1.2


def test_simulation_refuses_supercritical():
    """A supercritical parameter set must raise, not exhaust memory."""
    params = ETASParameters(
        mu=0.1, k=0.4, alpha=1.5, c=0.01, p=1.1, d=1.0, gamma=1.0, q=2.0,
        b_value=0.5, m_ref=3.0,  # beta=1.15 < alpha -> supercritical
    )
    assert not np.isfinite(params.branching_ratio())
    proj = LocalProjection(-118.0, 34.0)
    with pytest.raises(ValueError, match="supercritical"):
        simulate_catalog(params, 100.0, (-50, 50, -50, 50), proj, 3.0, seed=0)


def test_validate_model_catches_supercritical():
    params = ETASParameters(
        mu=0.1, k=0.4, alpha=1.5, c=0.01, p=1.1, d=1.0, gamma=1.0, q=2.0,
        b_value=0.5, m_ref=3.0,
    )
    report = validate_model(params, m_c=3.0)
    assert not report.checks["branching_ratio_subcritical"]
    assert not report.checks["b_value_plausible"]
    assert not report.passed


def test_auto_mc_calibration_runs_and_recovers_b():
    """Full auto-m_c path on a real (subcritical) ETAS catalogue.

    Simulate a subcritical ETAS catalogue, drop a fraction of the smallest
    events to mimic incompleteness, then refit with ``m_c="auto"`` and check the
    pipeline completes with a plausible b-value and a finite branching ratio.
    """
    proj = LocalProjection(-118.0, 34.0)
    true = ETASParameters(
        mu=0.0, k=0.08, alpha=1.1, c=0.02, p=1.15, d=2.0, gamma=0.6, q=1.9,
        b_value=1.0, m_ref=2.5,
    )
    sim = simulate_catalog(true, 3000.0, (-100, 100, -100, 100), proj, 2.5,
                           m_max=8.0, mu_total=0.5, seed=3)
    # Introduce incompleteness below ~3.0.
    mags = sim.catalog.magnitudes
    rng = np.random.default_rng(0)
    keep = mags >= 3.0
    keep |= rng.uniform(size=mags.size) < np.clip((mags - 2.5) / 0.5, 0, 1)
    cat = Catalog.from_dataframe(
        sim.catalog.events[keep].drop(columns=["days"], errors="ignore"),
        sim.catalog.reference_time,
    )

    calib = ETASCalibrator(n_restarts=2, max_iterations=30,
                           max_time_days=400, max_distance_km=100, seed=1)
    result = calib.fit(cat, m_c="auto")
    assert 0.7 <= result.parameters.b_value <= 1.3
    assert np.isfinite(result.parameters.branching_ratio(m_max=8.0))
