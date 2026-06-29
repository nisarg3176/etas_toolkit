"""Great-circle distance utilities for epicentral separations.

ETAS spatial kernels operate on epicentral distances in kilometres. On the
regional scales of seismicity catalogues the spherical (haversine) distance is
accurate to better than 0.5%, which is well within the modelling error of ETAS.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "haversine",
    "pairwise_distances_km",
    "pairwise_squared_distances_km",
]

#: Mean Earth radius in kilometres (IUGG).
EARTH_RADIUS_KM: float = 6371.0


def _hav(theta: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.square(np.sin(theta / 2.0))


def haversine(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
    earth_radius_km: float = EARTH_RADIUS_KM,
) -> NDArray[np.float64]:
    """Great-circle distance(s) in km between point pairs given in degrees.

    Args:
        lat1: Latitude(s) of the first point(s), degrees.
        lon1: Longitude(s) of the first point(s), degrees.
        lat2: Latitude(s) of the second point(s), degrees.
        lon2: Longitude(s) of the second point(s), degrees.
        earth_radius_km: Sphere radius (km).

    Returns:
        Distance(s) in km, broadcast over the inputs.
    """
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(a, dtype=np.float64)) for a in (lat1, lon1, lat2, lon2)
    )
    inner = _hav(lat1 - lat2) + np.cos(lat1) * np.cos(lat2) * _hav(lon1 - lon2)
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(np.clip(inner, 0.0, 1.0)))


def pairwise_distances_km(
    lat: ArrayLike,
    lon: ArrayLike,
    lat_other: ArrayLike | None = None,
    lon_other: ArrayLike | None = None,
    earth_radius_km: float = EARTH_RADIUS_KM,
) -> NDArray[np.float64]:
    """Matrix of great-circle distances (km) between two sets of points.

    Args:
        lat: Latitudes of the first set (length ``n``), degrees.
        lon: Longitudes of the first set, degrees.
        lat_other: Latitudes of the second set (length ``m``); defaults to the
            first set (square self-distance matrix).
        lon_other: Longitudes of the second set.
        earth_radius_km: Sphere radius (km).

    Returns:
        ``(n, m)`` distance matrix in km.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if lat_other is None:
        lat_other, lon_other = lat, lon
    lat_other = np.asarray(lat_other, dtype=np.float64)
    lon_other = np.asarray(lon_other, dtype=np.float64)
    return haversine(
        lat[:, None], lon[:, None], lat_other[None, :], lon_other[None, :],
        earth_radius_km,
    )


def pairwise_squared_distances_km(
    lat: ArrayLike,
    lon: ArrayLike,
    lat_other: ArrayLike | None = None,
    lon_other: ArrayLike | None = None,
    earth_radius_km: float = EARTH_RADIUS_KM,
) -> NDArray[np.float64]:
    """Matrix of squared great-circle distances (km^2).

    Convenience wrapper around :func:`pairwise_distances_km` because the ETAS
    spatial kernel is naturally a function of ``r^2``.

    Args:
        lat: Latitudes of the first set, degrees.
        lon: Longitudes of the first set, degrees.
        lat_other: Optional latitudes of the second set.
        lon_other: Optional longitudes of the second set.
        earth_radius_km: Sphere radius (km).

    Returns:
        ``(n, m)`` matrix of squared distances in km^2.
    """
    dist = pairwise_distances_km(lat, lon, lat_other, lon_other, earth_radius_km)
    return np.square(dist)
