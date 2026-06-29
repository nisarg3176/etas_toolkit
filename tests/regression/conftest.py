"""Shared fixtures for the regression harness."""

from __future__ import annotations

import numpy as np
import pytest

from etas import ETASParameters, simulate_catalog
from etas.utils.transforms import LocalProjection

#: Ground-truth parameters for the parameter-recovery checkpoint.
RECOVERY_TRUTH = ETASParameters(
    mu=0.02, k=0.10, alpha=1.30, c=0.015, p=1.18,
    d=2.0, gamma=0.70, q=1.90, b_value=1.0, m_ref=2.5,
)


@pytest.fixture(scope="session")
def recovery_catalog():
    """A reproducible synthetic catalogue drawn from :data:`RECOVERY_TRUTH`."""
    proj = LocalProjection(-117.0, 36.0)
    sim = simulate_catalog(
        RECOVERY_TRUTH,
        duration_days=3000.0,
        region_km=(-80, 80, -80, 80),
        projection=proj,
        m_c=2.5,
        mu_total=0.45,
        max_generations=30,
        seed=7,
    )
    return sim.catalog
