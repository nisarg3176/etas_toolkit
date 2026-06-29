"""Shared pytest fixtures.

A small ETAS-simulated catalogue (the only sanctioned synthetic source) is built
once per session and reused across tests. No network access or fabricated CSVs
are involved.
"""

from __future__ import annotations

import numpy as np
import pytest

import etas
from etas.simulation.simulate import simulate_catalog
from etas.utils.transforms import LocalProjection

etas.set_up_logging("ERROR")


@pytest.fixture(scope="session")
def true_parameters() -> etas.ETASParameters:
    """Known (subcritical) parameters used to simulate the test catalogue."""
    return etas.ETASParameters(
        mu=0.0, k=0.2, alpha=1.2, c=0.02, p=1.15, d=2.0, gamma=0.8, q=1.9,
        b_value=1.0, m_ref=3.0,
    )


@pytest.fixture(scope="session")
def projection() -> LocalProjection:
    """A fixed local azimuthal-equidistant projection."""
    return LocalProjection(lon0=-120.0, lat0=36.0)


@pytest.fixture(scope="session")
def simulated(true_parameters, projection):
    """A reproducible simulated catalogue with full ancestry."""
    return simulate_catalog(
        true_parameters, duration_days=1500.0,
        region_km=(-150.0, 150.0, -150.0, 150.0), projection=projection,
        m_c=3.0, mu_total=0.3, seed=7, max_generations=50,
    )


@pytest.fixture(scope="session")
def catalog(simulated):
    """The :class:`Catalog` extracted from the simulation."""
    return simulated.catalog


@pytest.fixture(scope="session")
def calibration(catalog):
    """A converged calibration result on the test catalogue."""
    calibrator = etas.ETASCalibrator(
        max_iterations=20, tolerance=1e-5, n_restarts=1, m_ref=3.0,
        kde_bandwidth_km=15.0, estimate_b=True, seed=0,
        max_time_days=300.0, max_distance_km=80.0,
    )
    return calibrator.fit(catalog, m_c=3.0)
