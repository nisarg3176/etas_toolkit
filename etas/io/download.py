"""Authentic earthquake-catalogue download with local caching.

Catalogues are retrieved from official seismological web services -- the USGS
 comcat FDSN event service by default, or any FDSN-compliant event service. **No
synthetic or fabricated data is ever produced here.** Downloads are cached on
disk keyed by their query parameters so that repeated runs are fast and
offline-reproducible.

USGS FDSN event API
    https://earthquake.usgs.gov/fdsnws/event/1/

Generic FDSN event service
    https://www.fdsn.org/webservices/
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from etas.io.catalog import Catalog
from etas.utils.logging import get_logger

__all__ = ["download_usgs", "download_fdsn", "download_catalog"]

logger = get_logger(__name__)

USGS_BASE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
_DEFAULT_TIMEOUT = 120


def _cache_key(params: dict[str, object]) -> str:
    """Return a stable hash of the query parameters for cache file naming."""
    blob = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _load_cache(cache_dir: Path, key: str) -> pd.DataFrame | None:
    path = cache_dir / f"catalog_{key}.parquet"
    if path.exists():
        logger.info("Loading cached catalogue from %s", path)
        return pd.read_parquet(path)
    return None


def _store_cache(cache_dir: Path, key: str, df: pd.DataFrame) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"catalog_{key}.parquet"
    df.to_parquet(path, index=False)
    logger.info("Cached catalogue to %s", path)


def download_usgs(
    starttime: str,
    endtime: str,
    min_latitude: float,
    max_latitude: float,
    min_longitude: float,
    max_longitude: float,
    min_magnitude: float = 0.0,
    max_magnitude: float | None = None,
    cache_dir: str | Path = "data/cache",
    use_cache: bool = True,
    timeout: int = _DEFAULT_TIMEOUT,
) -> Catalog:
    """Download a real earthquake catalogue from the USGS FDSN event service.

    Args:
        starttime: Inclusive ISO start time (e.g. ``"1990-01-01"``).
        endtime: Exclusive ISO end time.
        min_latitude: Southern bound (degrees).
        max_latitude: Northern bound (degrees).
        min_longitude: Western bound (degrees).
        max_longitude: Eastern bound (degrees).
        min_magnitude: Minimum magnitude to request.
        max_magnitude: Optional maximum magnitude.
        cache_dir: Directory for the on-disk cache.
        use_cache: Whether to read/write the cache.
        timeout: HTTP timeout in seconds.

    Returns:
        A :class:`~etas.io.catalog.Catalog` of authentic events.

    Raises:
        requests.HTTPError: If the service returns an error status.
        ValueError: If the query returns no events.
    """
    params: dict[str, object] = {
        "format": "csv",
        "starttime": starttime,
        "endtime": endtime,
        "minlatitude": min_latitude,
        "maxlatitude": max_latitude,
        "minlongitude": min_longitude,
        "maxlongitude": max_longitude,
        "minmagnitude": min_magnitude,
        "orderby": "time-asc",
    }
    if max_magnitude is not None:
        params["maxmagnitude"] = max_magnitude

    cache_dir = Path(cache_dir)
    key = _cache_key({"provider": "usgs", **params})
    if use_cache:
        cached = _load_cache(cache_dir, key)
        if cached is not None:
            return Catalog.from_dataframe(cached)

    logger.info(
        "Requesting USGS catalogue %s to %s, M>=%s ...",
        starttime, endtime, min_magnitude,
    )
    response = requests.get(USGS_BASE_URL, params=params, timeout=timeout)
    response.raise_for_status()
    raw = pd.read_csv(StringIO(response.text))
    if raw.empty:
        raise ValueError("USGS query returned no events; widen the selection.")

    df = raw.rename(
        columns={
            "time": "time",
            "latitude": "latitude",
            "longitude": "longitude",
            "mag": "magnitude",
            "depth": "depth",
            "id": "event_id",
        }
    )[["time", "latitude", "longitude", "magnitude", "depth", "event_id"]]
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["latitude", "longitude", "magnitude"])
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if use_cache:
        _store_cache(cache_dir, key, df)
    logger.info("Downloaded %d events.", len(df))
    return Catalog.from_dataframe(df)


def download_fdsn(
    base_url: str,
    starttime: str,
    endtime: str,
    min_latitude: float,
    max_latitude: float,
    min_longitude: float,
    max_longitude: float,
    min_magnitude: float = 0.0,
    max_magnitude: float | None = None,
    cache_dir: str | Path = "data/cache",
    use_cache: bool = True,
    timeout: int = _DEFAULT_TIMEOUT,
) -> Catalog:
    """Download a catalogue from a generic FDSN event service (text format).

    Args:
        base_url: FDSN event-service query URL.
        starttime: Inclusive ISO start time.
        endtime: Exclusive ISO end time.
        min_latitude: Southern bound (degrees).
        max_latitude: Northern bound (degrees).
        min_longitude: Western bound (degrees).
        max_longitude: Eastern bound (degrees).
        min_magnitude: Minimum magnitude.
        max_magnitude: Optional maximum magnitude.
        cache_dir: Directory for the on-disk cache.
        use_cache: Whether to read/write the cache.
        timeout: HTTP timeout in seconds.

    Returns:
        A :class:`~etas.io.catalog.Catalog` of authentic events.

    Raises:
        requests.HTTPError: On HTTP failure.
        ValueError: If no events are returned.
    """
    params: dict[str, object] = {
        "format": "text",
        "starttime": starttime,
        "endtime": endtime,
        "minlatitude": min_latitude,
        "maxlatitude": max_latitude,
        "minlongitude": min_longitude,
        "maxlongitude": max_longitude,
        "minmagnitude": min_magnitude,
    }
    if max_magnitude is not None:
        params["maxmagnitude"] = max_magnitude

    cache_dir = Path(cache_dir)
    key = _cache_key({"provider": base_url, **params})
    if use_cache:
        cached = _load_cache(cache_dir, key)
        if cached is not None:
            return Catalog.from_dataframe(cached)

    logger.info("Requesting FDSN catalogue from %s ...", base_url)
    response = requests.get(base_url, params=params, timeout=timeout)
    response.raise_for_status()
    raw = pd.read_csv(StringIO(response.text), delimiter="|")
    raw.columns = [c.strip().lstrip("#").strip().lower() for c in raw.columns]
    if raw.empty:
        raise ValueError("FDSN query returned no events; widen the selection.")

    df = raw.rename(
        columns={
            "time": "time",
            "latitude": "latitude",
            "longitude": "longitude",
            "magnitude": "magnitude",
            "depth/km": "depth",
            "eventid": "event_id",
        }
    )
    keep = ["time", "latitude", "longitude", "magnitude"]
    if "depth" in df.columns:
        keep.append("depth")
    df = df[keep].copy()
    df["time"] = pd.to_datetime(df["time"])
    for col in ("latitude", "longitude", "magnitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "magnitude"])
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if use_cache:
        _store_cache(cache_dir, key, df)
    logger.info("Downloaded %d events.", len(df))
    return Catalog.from_dataframe(df)


def download_catalog(config, use_cache: bool = True) -> Catalog:
    """Download a catalogue described by a :class:`CatalogConfig`-like object.

    Args:
        config: An object exposing the fields of
            :class:`etas.config.config.CatalogConfig` (``source``, time bounds,
            spatial bounds, magnitude bounds, ``fdsn_base_url``).
        use_cache: Whether to use the on-disk cache.

    Returns:
        A :class:`~etas.io.catalog.Catalog`.

    Raises:
        ValueError: If ``config.source`` is unknown.
    """
    if config.source == "usgs":
        return download_usgs(
            starttime=config.starttime,
            endtime=config.endtime,
            min_latitude=config.min_latitude,
            max_latitude=config.max_latitude,
            min_longitude=config.min_longitude,
            max_longitude=config.max_longitude,
            min_magnitude=config.min_magnitude,
            max_magnitude=config.max_magnitude,
            use_cache=use_cache,
        )
    if config.source == "fdsn":
        return download_fdsn(
            base_url=config.fdsn_base_url,
            starttime=config.starttime,
            endtime=config.endtime,
            min_latitude=config.min_latitude,
            max_latitude=config.max_latitude,
            min_longitude=config.min_longitude,
            max_longitude=config.max_longitude,
            min_magnitude=config.min_magnitude,
            max_magnitude=config.max_magnitude,
            use_cache=use_cache,
        )
    raise ValueError(f"Unknown catalogue source {config.source!r}.")


# Named regions (min_lon, max_lon, min_lat, max_lat) for query_region.
_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "california": (-125.0, -114.0, 32.0, 42.0),
    "socal": (-122.0, -114.0, 32.0, 37.0),
    "japan": (128.0, 146.0, 30.0, 46.0),
    "italy": (6.0, 19.0, 36.0, 47.0),
    "chile": (-76.0, -66.0, -45.0, -17.0),
    "greece": (19.0, 29.0, 34.0, 42.0),
    "turkey": (25.0, 45.0, 35.0, 43.0),
    "newzealand": (165.0, 179.0, -48.0, -34.0),
    "taiwan": (119.0, 123.0, 21.0, 26.0),
}


def geojson_to_catalog(payload: dict) -> Catalog:
    """Convert a USGS GeoJSON FeatureCollection payload into a :class:`Catalog`.

    Args:
        payload: A parsed GeoJSON dict with ``features`` whose ``properties``
            carry ``time`` (ms epoch) and ``mag`` and whose ``geometry``
            coordinates are ``[lon, lat, depth]``.

    Returns:
        A :class:`Catalog`.

    Raises:
        ValueError: If the payload has no usable features.
    """
    rows = []
    for feat in payload.get("features", []):
        props = feat.get("properties", {})
        geom = feat.get("geometry", {}) or {}
        coords = geom.get("coordinates", [None, None, None])
        if props.get("mag") is None or coords[0] is None:
            continue
        rows.append(
            {
                "time": pd.to_datetime(props["time"], unit="ms"),
                "longitude": float(coords[0]),
                "latitude": float(coords[1]),
                "depth": float(coords[2]) if coords[2] is not None else np.nan,
                "magnitude": float(props["mag"]),
                "magnitude_type": props.get("magType"),
                "event_id": feat.get("id"),
            }
        )
    if not rows:
        raise ValueError("GeoJSON payload contained no usable earthquake features.")
    return Catalog(pd.DataFrame(rows))


def query_region(
    region: str,
    start: str,
    end: str,
    min_magnitude: float = 0.0,
    **kwargs,
) -> Catalog:
    """Download a catalogue for a named tectonic region from USGS.

    Args:
        region: One of the keys in :data:`_REGIONS` (e.g. ``"socal"``,
            ``"japan"``, ``"italy"``).
        start: ISO start date.
        end: ISO end date.
        min_magnitude: Minimum magnitude.
        **kwargs: Forwarded to :func:`download_usgs`.

    Returns:
        A :class:`Catalog`.

    Raises:
        ValueError: If the region name is unknown.
    """
    key = region.lower().replace(" ", "")
    if key not in _REGIONS:
        raise ValueError(
            f"Unknown region {region!r}; choose from {sorted(_REGIONS)}."
        )
    min_lon, max_lon, min_lat, max_lat = _REGIONS[key]
    return download_usgs(
        starttime=start,
        endtime=end,
        min_magnitude=min_magnitude,
        min_longitude=min_lon,
        max_longitude=max_lon,
        min_latitude=min_lat,
        max_latitude=max_lat,
        **kwargs,
    )


__all__ += ["geojson_to_catalog", "query_region"]


def query_usgs(*args, **kwargs) -> Catalog:
    """Alias of :func:`download_usgs` (friend-port / API.md naming)."""
    return download_usgs(*args, **kwargs)


__all__ += ["query_usgs"]
