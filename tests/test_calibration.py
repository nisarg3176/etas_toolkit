"""Integration tests for calibration, declustering, genealogy and simulation.

These exercise the scientific core on the shared simulated catalogue and assert
the key mathematical invariants: EM log-likelihood monotonicity and convergence,
parameter recovery within sampling tolerance, probability conservation of the
triggering matrix, and self-consistency of forward simulation.
"""

from __future__ import annotations

import numpy as np
import pytest

import etas
from etas.calibration.intensity import intensity_at_events, log_likelihood
from etas.simulation.simulate import simulate_catalog
from etas.validation.validate import (
    check_likelihood_monotonicity,
    check_probability_conservation,
    transformed_time_residuals,
    validate_model,
)


def test_em_converges(calibration):
    assert calibration.converged
    assert calibration.n_iterations >= 1


def test_em_log_likelihood_monotone(calibration):
    ok, worst = check_likelihood_monotonicity(calibration.ll_history, tol=1e-3)
    assert ok, f"log-likelihood decreased by {worst}"


def test_em_recovers_alpha(calibration, true_parameters):
    # alpha is well constrained; expect recovery within ~0.3.
    assert calibration.parameters.alpha == pytest.approx(
        true_parameters.alpha, abs=0.4
    )


def test_em_recovers_background_count(calibration, simulated):
    # Expected background count should be close to the simulated immigrant count.
    assert calibration.mu_total * float(simulated.days.max()) == pytest.approx(
        simulated.n_background, rel=0.4
    )


def test_em_b_value_recovery(calibration):
    assert calibration.parameters.b_value == pytest.approx(1.0, abs=0.15)


def test_decluster_probability_conservation(calibration):
    result = etas.decluster(calibration)
    ok, dev = check_probability_conservation(result)
    assert ok, f"max deviation {dev}"
    assert dev < 1e-9


def test_decluster_probabilities_in_range(calibration):
    result = etas.decluster(calibration)
    assert np.all(result.background_probability >= -1e-12)
    assert np.all(result.background_probability <= 1.0 + 1e-12)


def test_stochastic_decluster_partition(calibration, catalog):
    bg, trig = etas.stochastic_decluster(calibration, catalog, seed=1)
    assert len(bg) + len(trig) == len(catalog)


def test_genealogy_structure(calibration, catalog):
    result = etas.decluster(calibration)
    geneal = etas.build_genealogy(result, catalog)
    assert geneal.graph.number_of_nodes() == len(catalog)
    # Parent tree must be acyclic.
    import networkx as nx
    assert nx.is_directed_acyclic_graph(geneal.parent_tree)
    stats = etas.genealogy_statistics(geneal)
    assert stats["n_events"] == len(catalog)


def test_intensity_positive(calibration):
    geom = calibration.geometry
    mu_field = calibration.background_field.rate_at_events(
        geom.x, geom.y, leave_one_out=False
    ) * calibration.mu_total
    lam, _ = intensity_at_events(geom, calibration.pairs,
                                 calibration.parameters, mu_field)
    assert np.all(lam > 0.0)


def test_validation_report_passes(calibration):
    result = etas.decluster(calibration)
    report = validate_model(calibration.parameters, m_c=3.0,
                            decluster_result=result,
                            ll_history=calibration.ll_history)
    assert report.passed, str(report)


def test_simulation_reproducible(true_parameters, projection):
    kwargs = dict(
        duration_days=400.0, region_km=(-100.0, 100.0, -100.0, 100.0),
        projection=projection, m_c=3.0, mu_total=0.3, seed=11,
    )
    a = simulate_catalog(true_parameters, **kwargs)
    b = simulate_catalog(true_parameters, **kwargs)
    assert len(a.catalog) == len(b.catalog)
    assert np.allclose(a.days, b.days)


def test_simulation_respects_window(true_parameters, projection):
    sim = simulate_catalog(
        true_parameters, duration_days=300.0,
        region_km=(-100.0, 100.0, -100.0, 100.0), projection=projection,
        m_c=3.0, mu_total=0.3, seed=5,
    )
    assert sim.days.max() <= 300.0
    assert sim.days.min() >= 0.0


def test_simulation_parent_indices_valid(true_parameters, projection):
    sim = simulate_catalog(
        true_parameters, duration_days=400.0,
        region_km=(-100.0, 100.0, -100.0, 100.0), projection=projection,
        m_c=3.0, mu_total=0.3, seed=9,
    )
    n = len(sim.catalog)
    assert np.all(sim.parent < n)
    # Parents precede their children in time.
    has_parent = sim.parent >= 0
    assert np.all(sim.days[sim.parent[has_parent]] <= sim.days[has_parent] + 1e-9)


def test_transformed_residuals_finite(calibration):
    geom = calibration.geometry
    mu_field = calibration.background_field.rate_at_events(
        geom.x, geom.y, leave_one_out=False
    ) * calibration.mu_total
    res = transformed_time_residuals(geom, calibration.pairs,
                                     calibration.parameters, mu_field)
    assert np.all(np.isfinite(res))
    assert np.all(res >= 0.0)
