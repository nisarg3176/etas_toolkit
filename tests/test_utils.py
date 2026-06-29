"""Unit tests for geometric and temporal utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etas.utils.distances import haversine, pairwise_distances_km
from etas.utils.timeconv import to_decimal_days
from etas.utils.transforms import LocalProjection


def test_haversine_known_distance():
    # London to Paris is ~344 km. Signature is haversine(lat1, lon1, lat2, lon2).
    dist = haversine(51.5074, -0.1278, 48.8566, 2.3522)
    assert dist == pytest.approx(344.0, abs=10.0)


def test_haversine_zero():
    assert haversine(20.0, 10.0, 20.0, 10.0) == pytest.approx(0.0, abs=1e-9)


def test_pairwise_distances_shape_and_symmetry():
    lat = np.array([0.0, 0.0, 0.0])
    lon = np.array([0.0, 1.0, 2.0])
    d = pairwise_distances_km(lat, lon)
    assert d.shape == (3, 3)
    assert np.allclose(d, d.T)
    assert np.allclose(np.diag(d), 0.0)


def test_projection_round_trip():
    proj = LocalProjection(-120.0, 36.0)
    lon = np.array([-121.0, -119.5, -120.2])
    lat = np.array([35.5, 36.8, 36.1])
    x, y = proj.forward(lon, lat)
    lon2, lat2 = proj.inverse(x, y)
    assert np.allclose(lon, lon2, atol=1e-6)
    assert np.allclose(lat, lat2, atol=1e-6)


def test_projection_origin_is_zero():
    proj = LocalProjection(-120.0, 36.0)
    x, y = proj.forward(np.array([-120.0]), np.array([36.0]))
    assert x[0] == pytest.approx(0.0, abs=1e-6)
    assert y[0] == pytest.approx(0.0, abs=1e-6)


def test_to_decimal_days():
    ref = pd.Timestamp("2000-01-01")
    times = pd.to_datetime(
        ["2000-01-01T00:00:00", "2000-01-02T00:00:00", "2000-01-01T12:00:00"]
    )
    days = to_decimal_days(times, ref)
    assert np.allclose(days, [0.0, 1.0, 0.5])
