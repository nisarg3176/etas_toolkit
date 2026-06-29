"""USGS / FDSN download tests.

These require live network access to official seismological web services and are
skipped automatically when the service is unreachable (e.g. in a sandboxed CI
environment). No synthetic catalogue is ever fabricated as a substitute.
"""

from __future__ import annotations

import socket

import pytest
import requests

from etas.io.catalog import Catalog
from etas.io.download import download_usgs


def _online(host: str = "earthquake.usgs.gov", port: int = 443) -> bool:
    try:
        with socket.create_connection((host, port), timeout=5):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _online(), reason="USGS web service not reachable"
)


def _download_or_skip(**kwargs) -> Catalog:
    """Download, skipping the test if the service cannot actually be reached."""
    try:
        return download_usgs(**kwargs)
    except (requests.exceptions.RequestException, OSError) as exc:
        pytest.skip(f"USGS request failed: {exc}")


def test_download_usgs_small_window(tmp_path):
    cat = _download_or_skip(
        starttime="2019-07-05",
        endtime="2019-07-07",
        min_latitude=35.0,
        max_latitude=36.5,
        min_longitude=-118.0,
        max_longitude=-117.0,
        min_magnitude=4.5,
        cache_dir=tmp_path,
    )
    assert isinstance(cat, Catalog)
    # The 2019 Ridgecrest sequence guarantees several M>=4.5 events here.
    assert len(cat) >= 1
    assert cat.magnitudes.min() >= 4.5


def test_download_caching(tmp_path):
    kwargs = dict(
        starttime="2019-07-05", endtime="2019-07-06",
        min_latitude=35.0, max_latitude=36.5,
        min_longitude=-118.0, max_longitude=-117.0,
        min_magnitude=5.0, cache_dir=tmp_path,
    )
    first = _download_or_skip(**kwargs)
    cache_files = list(tmp_path.glob("*.parquet"))
    assert cache_files, "download was not cached"
    second = _download_or_skip(**kwargs)
    assert len(first) == len(second)
