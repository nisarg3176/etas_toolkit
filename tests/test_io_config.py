"""Tests for the catalogue container, configuration and parameter I/O."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import etas
from etas.config.config import ETASConfig, load_config
from etas.io.catalog import Catalog
from etas.io.preprocess import preprocess_catalog
from etas.model.parameters import ETASParameters


def test_catalog_requires_columns():
    with pytest.raises(ValueError):
        Catalog(pd.DataFrame({"time": [], "latitude": []}))


def test_catalog_adds_days_and_sorts():
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2000-01-03", "2000-01-01", "2000-01-02"]),
            "latitude": [1.0, 2.0, 3.0],
            "longitude": [1.0, 2.0, 3.0],
            "magnitude": [4.0, 5.0, 6.0],
        }
    )
    cat = Catalog(df)
    assert "days" in cat.events.columns
    assert list(cat.events["days"]) == [0.0, 1.0, 2.0]
    assert cat.magnitudes[0] == 5.0  # earliest event first after sorting


def test_catalog_filter_magnitude(catalog):
    filtered = catalog.filter_magnitude(4.0)
    assert filtered.magnitudes.min() >= 4.0
    assert len(filtered) <= len(catalog)


def test_catalog_csv_round_trip(tmp_path, catalog):
    path = tmp_path / "cat.csv"
    catalog.to_csv(path)
    reloaded = Catalog.from_csv(path)
    assert len(reloaded) == len(catalog)
    assert np.allclose(np.sort(reloaded.magnitudes), np.sort(catalog.magnitudes))


def test_catalog_parquet_round_trip(tmp_path, catalog):
    path = tmp_path / "cat.parquet"
    catalog.to_parquet(path)
    reloaded = Catalog.from_parquet(path)
    assert len(reloaded) == len(catalog)


def test_preprocess_filters_below_mc(catalog):
    pre = preprocess_catalog(catalog, completeness_magnitude=4.0)
    assert pre.magnitudes.min() >= 4.0


def test_config_yaml_round_trip(tmp_path):
    cfg = ETASConfig()
    cfg.calibration.max_iterations = 42
    path = tmp_path / "cfg.yaml"
    cfg.to_yaml(path)
    reloaded = load_config(path)
    assert reloaded.calibration.max_iterations == 42


def test_config_json_round_trip(tmp_path):
    cfg = ETASConfig()
    cfg.catalog.min_magnitude = 3.5
    path = tmp_path / "cfg.json"
    cfg.to_json(path)
    reloaded = load_config(path)
    assert reloaded.catalog.min_magnitude == 3.5


def test_parameters_array_round_trip():
    p = ETASParameters(mu=0.1, k=0.3, alpha=1.1, c=0.02, p=1.2, d=2.0,
                       gamma=0.7, q=1.9, b_value=1.0, m_ref=3.0)
    theta = p.to_array()
    q = ETASParameters.from_array(theta, b_value=1.0, m_ref=3.0)
    assert np.allclose(q.to_array(), theta)


def test_parameters_save_load(tmp_path):
    p = ETASParameters(mu=0.1, k=0.3, alpha=1.1, c=0.02, p=1.2, d=2.0,
                       gamma=0.7, q=1.9, b_value=1.0, m_ref=3.0)
    path = tmp_path / "params.json"
    p.save(path)
    q = ETASParameters.load(path)
    assert q.k == pytest.approx(0.3)
    assert q.p == pytest.approx(1.2)


def test_branching_ratio_positive():
    p = ETASParameters(mu=0.1, k=0.2, alpha=1.2, c=0.02, p=1.2, d=2.0,
                       gamma=0.7, q=1.9, b_value=1.0, m_ref=3.0)
    assert 0.0 < p.branching_ratio() < 1.0
