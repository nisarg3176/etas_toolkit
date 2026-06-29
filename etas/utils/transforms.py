"""Local map projection for converting lon/lat to planar km coordinates.

ETAS spatial kernels are defined on a plane. For regional catalogues an
azimuthal-equidistant projection centred on the catalogue centroid keeps
distance distortion negligible while giving Cartesian coordinates in km.

The default implementation is a dependency-free spherical azimuthal-equidistant
projection, matching the simple lon/lat -> xy conversion used by the MATLAB
reference (``compute_conversionsLonLat2XY.m``). If :mod:`pyproj` is installed a
WGS84 ellipsoidal AEQD is used instead for slightly higher accuracy.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["LocalProjection"]

_EARTH_RADIUS_KM = 6371.0088

try:  # optional, higher-accuracy backend
    import pyproj  # type: ignore

    _HAVE_PYPROJ = True
except Exception:  # pragma: no cover - pyproj is optional
    _HAVE_PYPROJ = False


class LocalProjection:
    """Azimuthal-equidistant projection centred on a reference point.

    The forward transform maps ``(lon, lat)`` in degrees to ``(x, y)`` in km;
    the inverse maps back. Centring on the catalogue centroid minimises
    distortion across the modelled region.

    Attributes:
        lon0: Central meridian (degrees).
        lat0: Central parallel (degrees).
    """

    def __init__(self, lon0: float, lat0: float) -> None:
        """Build a projection centred at ``(lon0, lat0)``.

        Args:
            lon0: Central longitude in degrees.
            lat0: Central latitude in degrees.
        """
        self.lon0 = float(lon0)
        self.lat0 = float(lat0)
        self._fwd = None
        self._inv = None
        if _HAVE_PYPROJ:
            crs_geo = pyproj.CRS.from_epsg(4326)
            crs_local = pyproj.CRS.from_proj4(
                f"+proj=aeqd +lat_0={self.lat0} +lon_0={self.lon0} "
                "+x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
            )
            self._fwd = pyproj.Transformer.from_crs(crs_geo, crs_local, always_xy=True)
            self._inv = pyproj.Transformer.from_crs(crs_local, crs_geo, always_xy=True)

    @classmethod
    def from_points(cls, lon: ArrayLike, lat: ArrayLike) -> "LocalProjection":
        """Construct a projection centred on the centroid of given points.

        Args:
            lon: Longitudes in degrees.
            lat: Latitudes in degrees.

        Returns:
            A :class:`LocalProjection` centred on the mean coordinate.
        """
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        return cls(float(lon.mean()), float(lat.mean()))

    def forward(
        self, lon: ArrayLike, lat: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Project lon/lat (degrees) to local x/y (km).

        Args:
            lon: Longitudes in degrees.
            lat: Latitudes in degrees.

        Returns:
            Tuple ``(x_km, y_km)``.
        """
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        if self._fwd is not None:
            x_m, y_m = self._fwd.transform(lon, lat)
            return np.asarray(x_m) / 1000.0, np.asarray(y_m) / 1000.0
        # Spherical azimuthal-equidistant.
        lam = np.radians(lon - self.lon0)
        phi = np.radians(lat)
        phi0 = np.radians(self.lat0)
        cos_c = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(lam)
        cos_c = np.clip(cos_c, -1.0, 1.0)
        c = np.arccos(cos_c)
        k = np.where(np.abs(c) < 1e-12, 1.0, c / np.sin(np.where(c == 0, 1.0, c)))
        x = _EARTH_RADIUS_KM * k * np.cos(phi) * np.sin(lam)
        y = _EARTH_RADIUS_KM * k * (
            np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(lam)
        )
        return x, y

    def inverse(
        self, x_km: ArrayLike, y_km: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Inverse-project local x/y (km) back to lon/lat (degrees).

        Args:
            x_km: Eastings in km.
            y_km: Northings in km.

        Returns:
            Tuple ``(lon, lat)`` in degrees.
        """
        x = np.asarray(x_km, dtype=np.float64)
        y = np.asarray(y_km, dtype=np.float64)
        if self._inv is not None:
            lon, lat = self._inv.transform(x * 1000.0, y * 1000.0)
            return np.asarray(lon), np.asarray(lat)
        phi0 = np.radians(self.lat0)
        rho = np.sqrt(x**2 + y**2)
        c = rho / _EARTH_RADIUS_KM
        safe = np.where(rho < 1e-12, 1.0, rho)
        sin_c, cos_c = np.sin(c), np.cos(c)
        phi = np.arcsin(
            np.clip(cos_c * np.sin(phi0) + (y * sin_c * np.cos(phi0)) / safe, -1.0, 1.0)
        )
        lam = np.arctan2(
            x * sin_c,
            rho * np.cos(phi0) * cos_c - y * np.sin(phi0) * sin_c,
        )
        lon = self.lon0 + np.degrees(lam)
        lat = np.degrees(phi)
        return np.where(rho < 1e-12, self.lon0, lon), np.where(
            rho < 1e-12, self.lat0, lat
        )
