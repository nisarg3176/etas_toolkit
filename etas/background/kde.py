"""Kernel-density estimation of the spatial background rate ``mu(x, y)``.

Following Zhuang et al. (2002) and Helmstetter et al. (2007), the background
seismicity field is a Gaussian kernel density of event locations weighted by
each event's background probability ``phi_j`` (from the EM E-step). Two
bandwidth policies are supported, resolving SCOPE deviation 3:

* **fixed** (Helmstetter, Kagan & Jackson, 2007): one bandwidth for the whole
  field, chosen by leave-one-out likelihood cross-validation;
* **adaptive** (Zhuang, Ogata & Vere-Jones, 2002): a per-event bandwidth equal
  to the distance to the ``n_p``-th nearest neighbour, so crowded regions get
  sharp kernels and sparse regions smooth ones.

The estimated *density* ``u(x, y)`` integrates to one over the plane; the
absolute background rate is ``mu * u(x, y)`` with ``mu`` (events/day) set in the
M-step so the expected background count equals ``sum_j phi_j``.

References
----------
Zhuang, J., Ogata, Y., & Vere-Jones, D. (2002). *JASA*, 97(458), 369-380.
Helmstetter, A., Kagan, Y. Y., & Jackson, D. D. (2007). *SRL*, 78(1), 78-86.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from etas.utils.logging import get_logger

__all__ = [
    "BackgroundField",
    "estimate_background_field",
    "cross_validate_bandwidth",
    "nearest_neighbour_bandwidths",
    "select_bandwidth",
]

logger = get_logger(__name__)
_TWO_PI = 2.0 * np.pi


@dataclass
class BackgroundField:
    """A weighted Gaussian KDE representation of ``u(x, y)``.

    Attributes:
        x: Source x-coordinates (km) of the KDE kernels.
        y: Source y-coordinates (km).
        weights: Per-kernel weights (background probabilities).
        bandwidth: Either a scalar bandwidth (fixed, Helmstetter) or a
            per-kernel array (adaptive, Zhuang), in km.
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    weights: NDArray[np.float64]
    bandwidth: float | NDArray[np.float64]

    @property
    def h2(self) -> NDArray[np.float64]:
        """Squared bandwidth(s)."""
        return np.asarray(self.bandwidth, dtype=np.float64) ** 2

    def _eval(self, qx: float, qy: float, mask_idx: int | None) -> float:
        """Evaluate the (weight-normalised) density at one query point."""
        dx = qx - self.x
        dy = qy - self.y
        h2 = self.h2
        kern = np.exp(-0.5 * (dx**2 + dy**2) / h2) / (_TWO_PI * h2)
        w = self.weights
        if mask_idx is not None:
            w = w.copy()
            w[mask_idx] = 0.0
        denom = w.sum()
        return float(np.dot(w, kern) / max(denom, 1e-300))

    def density(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the normalised background density at query points.

        Args:
            x: Query x-coordinates (km).
            y: Query y-coordinates (km).

        Returns:
            Density values (km^-2) integrating to one over the plane.
        """
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.empty(x.shape, dtype=np.float64)
        for idx in range(x.size):
            out.flat[idx] = self._eval(float(x.flat[idx]), float(y.flat[idx]), None)
        return out

    def rate_at_events(
        self, x: NDArray[np.float64], y: NDArray[np.float64], leave_one_out: bool
    ) -> NDArray[np.float64]:
        """Background density at the event locations themselves.

        Args:
            x: Event x-coordinates (km).
            y: Event y-coordinates (km).
            leave_one_out: If ``True`` exclude each event's own kernel.

        Returns:
            Density at each event (km^-2).
        """
        n = x.size
        out = np.empty(n, dtype=np.float64)
        for idx in range(n):
            out[idx] = self._eval(
                float(x[idx]), float(y[idx]), idx if leave_one_out else None
            )
        return out


def estimate_background_field(
    x: ArrayLike,
    y: ArrayLike,
    weights: ArrayLike,
    bandwidth: float | ArrayLike,
) -> BackgroundField:
    """Build a weighted Gaussian KDE background field.

    Args:
        x: Event x-coordinates (km).
        y: Event y-coordinates (km).
        weights: Background probabilities ``phi_j`` (non-negative).
        bandwidth: Scalar (fixed) or per-event array (adaptive) bandwidth (km).

    Returns:
        A :class:`BackgroundField`.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    bw = (
        float(bandwidth)
        if np.isscalar(bandwidth)
        else np.asarray(bandwidth, dtype=np.float64)
    )
    return BackgroundField(x=x, y=y, weights=weights, bandwidth=bw)


def nearest_neighbour_bandwidths(
    x: ArrayLike,
    y: ArrayLike,
    n_p: int = 15,
    floor_km: float = 0.5,
    cap_km: float | None = None,
) -> NDArray[np.float64]:
    """Adaptive per-event bandwidth = distance to the ``n_p``-th neighbour.

    This is the Zhuang et al. (2002) variable bandwidth. Each event's kernel
    width is the radius of the smallest disk around it containing ``n_p`` other
    events, clipped to ``[floor_km, cap_km]``.

    Args:
        x: Event x-coordinates (km).
        y: Event y-coordinates (km).
        n_p: Neighbour rank controlling smoothing (typically 10-100).
        floor_km: Lower clip on the bandwidth (km).
        cap_km: Optional upper clip on the bandwidth (km).

    Returns:
        Per-event bandwidth array (km).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    k = int(min(n_p, max(n - 1, 1)))
    bws = np.empty(n, dtype=np.float64)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(np.column_stack([x, y]))
        dists, _ = tree.query(np.column_stack([x, y]), k=k + 1)
        bws = np.atleast_2d(dists)[:, -1]
    except Exception:  # pragma: no cover - fallback without scipy.spatial
        for i in range(n):
            d = np.sqrt((x - x[i]) ** 2 + (y - y[i]) ** 2)
            d.sort()
            bws[i] = d[min(k, n - 1)]
    bws = np.maximum(bws, floor_km)
    if cap_km is not None:
        bws = np.minimum(bws, cap_km)
    return bws


def cross_validate_bandwidth(
    x: ArrayLike,
    y: ArrayLike,
    weights: ArrayLike,
    bandwidths_km: ArrayLike,
) -> float:
    """Select the fixed KDE bandwidth by leave-one-out likelihood CV.

    The objective is the weighted leave-one-out log-likelihood of the event
    locations under the KDE; the maximising bandwidth is returned
    (Helmstetter et al., 2007).

    Args:
        x: Event x-coordinates (km).
        y: Event y-coordinates (km).
        weights: Background probabilities ``phi_j``.
        bandwidths_km: Candidate bandwidths (km).

    Returns:
        The cross-validated bandwidth (km).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    bandwidths = np.asarray(bandwidths_km, dtype=np.float64)

    best_bw = float(bandwidths[0])
    best_ll = -np.inf
    for bw in bandwidths:
        field = estimate_background_field(x, y, weights, float(bw))
        dens = field.rate_at_events(x, y, leave_one_out=True)
        dens = np.clip(dens, 1e-300, None)
        ll = float(np.sum(weights * np.log(dens)))
        logger.debug("CV bandwidth %.2f km -> LOO-LL %.4f", bw, ll)
        if ll > best_ll:
            best_ll, best_bw = ll, float(bw)
    # DEBUG, not INFO: this runs once per EM M-step, so at INFO it floods the
    # log with identical "Selected bandwidth" lines. Per-iteration progress is
    # reported once, with the bandwidth included, by the EM loop instead.
    logger.debug("Selected background KDE bandwidth: %.2f km", best_bw)
    return best_bw


def select_bandwidth(
    x: ArrayLike,
    y: ArrayLike,
    weights: ArrayLike,
    method: str = "fixed",
    bandwidths_km: ArrayLike | None = None,
    n_p: int = 15,
) -> float | NDArray[np.float64]:
    """Dispatch bandwidth selection by ``method``.

    Args:
        x: Event x-coordinates (km).
        y: Event y-coordinates (km).
        weights: Background probabilities.
        method: ``"fixed"`` (Helmstetter CV) or ``"adaptive"`` (Zhuang n_p).
        bandwidths_km: Candidate bandwidths for the fixed method.
        n_p: Neighbour rank for the adaptive method.

    Returns:
        Scalar bandwidth (fixed) or per-event array (adaptive).

    Raises:
        ValueError: If ``method`` is unknown.
    """
    if method == "fixed":
        candidates = bandwidths_km
        if candidates is None:
            candidates = [2.0, 5.0, 10.0, 20.0, 40.0]
        return cross_validate_bandwidth(x, y, weights, candidates)
    if method == "adaptive":
        return nearest_neighbour_bandwidths(x, y, n_p=n_p)
    raise ValueError(f"Unknown bandwidth method {method!r}.")


class KDEBackground:
    """Convenience wrapper around the weighted-KDE background estimator.

    Mirrors the ``KDEBackground(bandwidth).fit(...)`` API of the sibling port.
    ``fit`` accepts either planar ``(x, y)`` km arrays or a :class:`Catalog`
    (projected internally) and returns a fitted :class:`BackgroundField`.

    Args:
        bandwidth: Fixed bandwidth (km); if ``None`` it is cross-validated on
            ``fit`` using ``bandwidths_km``.
        method: ``"fixed"`` (Helmstetter CV) or ``"adaptive"`` (Zhuang n_p).
        bandwidths_km: Candidate bandwidths for the fixed method.
        n_p: Neighbour rank for the adaptive method.
    """

    def __init__(
        self,
        bandwidth: float | None = None,
        method: str = "fixed",
        bandwidths_km=None,
        n_p: int = 15,
    ) -> None:
        self.bandwidth = bandwidth
        self.method = method
        self.bandwidths_km = bandwidths_km or [2.0, 5.0, 10.0, 20.0, 40.0]
        self.n_p = n_p

    def fit(self, x, y=None, weights=None) -> BackgroundField:
        """Fit the KDE field.

        Args:
            x: Planar x-coordinates (km), or a :class:`Catalog` if ``y`` is
                ``None`` (projected with a local AEQD projection).
            y: Planar y-coordinates (km).
            weights: Per-event background probabilities (default uniform).

        Returns:
            A fitted :class:`BackgroundField`.
        """
        if y is None:
            from etas.utils.transforms import LocalProjection

            cat = x
            proj = LocalProjection.from_points(cat.longitudes, cat.latitudes)
            x, y = proj.forward(cat.longitudes, cat.latitudes)
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if weights is None:
            weights = np.ones(x.size, dtype=np.float64)
        bw = self.bandwidth
        if bw is None:
            bw = select_bandwidth(
                x, y, weights, method=self.method,
                bandwidths_km=self.bandwidths_km, n_p=self.n_p,
            )
        return estimate_background_field(x, y, weights, bw)


__all__.append("KDEBackground")
