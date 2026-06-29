"""Magnitude-of-completeness (``m_c``) estimation and validation.

The completeness magnitude ``m_c`` is the lowest magnitude above which a
catalogue records (essentially) every earthquake. Below it the network misses
events, so the Gutenberg-Richter (GR) frequency-magnitude distribution (FMD)
departs from the straight line ``log10 N(>=m) = a - b m`` and rolls over. Every
catalogue -- and every time window and region within it -- has its own ``m_c``,
so it must be *estimated from the data*, never hard-coded.

This module implements the standard estimators and a single dispatcher
:func:`estimate_mc`. All operate on a 1-D array of magnitudes.

================  =====================================================  ========
Method            Idea                                                   Cost
================  =====================================================  ========
``maxc``          Peak of the (binned) non-cumulative FMD + correction.  O(N)
``mbs``           Lowest ``m_c`` at which the GR ``b``-value stabilises.  O(N*K)
``gft``           Lowest ``m_c`` whose fitted GR matches the data to R%.  O(N*K)
``ks``            ``m_c`` minimising the KS distance to the fitted GR.    O(N*K)
================  =====================================================  ========

``maxc`` (maximum curvature; Wiemer & Wyss, 2000) is the fast, robust default.
``mbs`` (b-value stability; Cao & Gao, 2002; Woessner & Wiemer, 2005) is the
recommended cross-check. ``b``-positive (van der Elst, 2021), exposed in
:mod:`etas.kernels.magnitude`, sidesteps ``m_c`` entirely for short-term
aftershock incompleteness.

References
----------
Wiemer, S., & Wyss, M. (2000). Minimum magnitude of completeness in earthquake
catalogs. *BSSA*, 90(4), 859-869.
Cao, A., & Gao, S. S. (2002). Temporal variation of seismic b-values. *GRL*, 29.
Woessner, J., & Wiemer, S. (2005). Assessing the quality of earthquake
catalogues. *BSSA*, 95(2), 684-698.
Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). Power-law distributions
in empirical data. *SIAM Review*, 51(4), 661-703.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from etas.kernels.magnitude import estimate_beta_tinti
from etas.utils.logging import get_logger

__all__ = [
    "McEstimate",
    "estimate_mc",
    "estimate_mc_maxc",
    "estimate_mc_b_stability",
    "estimate_mc_goodness_of_fit",
    "estimate_mc_ks",
    "validate_mc",
]

logger = get_logger(__name__)
_LOG10E = np.log10(np.e)


@dataclass
class McEstimate:
    """Result of a completeness-magnitude estimation.

    Attributes:
        m_c: The estimated completeness magnitude.
        method: The estimator used.
        b_value: The GR ``b``-value at ``m_c`` (``None`` if not computed).
        n_above: Number of events at or above ``m_c``.
        details: Method-specific diagnostics.
    """

    m_c: float
    method: str
    b_value: float | None
    n_above: int
    details: dict[str, float]


def _binned(magnitudes: NDArray[np.float64], delta_m: float):
    """Return bin centres and non-cumulative counts of the FMD.

    Bins are centred on the magnitude grid (edges offset by ``delta_m/2``) so
    that, for magnitudes quantised to ``delta_m``, each bin centre coincides
    with an actual magnitude value and the maximum-curvature peak is exact.
    """
    lo = np.round(magnitudes.min() / delta_m) * delta_m
    hi = magnitudes.max() + delta_m
    edges = np.arange(lo - delta_m / 2.0, hi + delta_m, delta_m)
    counts, _ = np.histogram(magnitudes, bins=edges)
    centres = np.round(edges[:-1] + delta_m / 2.0, 4)
    return centres, counts


def _b_aki(magnitudes: NDArray[np.float64], m_c: float, delta_m: float) -> float:
    """Aki/Utsu maximum-likelihood ``b``-value (binning-corrected)."""
    above = magnitudes[magnitudes >= m_c - delta_m / 2.0 - 1e-9]
    if above.size < 2:
        return float("nan")
    beta = estimate_beta_tinti(above, m_c, delta_m=delta_m)
    return beta * _LOG10E


def estimate_mc_maxc(
    magnitudes: ArrayLike, delta_m: float = 0.1, correction: float = 0.2
) -> McEstimate:
    """Maximum-curvature estimate (Wiemer & Wyss, 2000).

    ``m_c`` is the magnitude of the most populated bin of the non-cumulative
    FMD -- the point of maximum curvature of the cumulative FMD -- plus an
    empirical ``correction`` (commonly ``+0.2``) that compensates for MAXC's
    known tendency to underestimate.

    Assumptions: a single, time-invariant ``m_c`` and a well-sampled FMD whose
    peak is resolved by the binning.

    Args:
        magnitudes: Event magnitudes.
        delta_m: Magnitude bin width.
        correction: Additive correction applied to the peak bin.

    Returns:
        An :class:`McEstimate`.
    """
    mags = np.asarray(magnitudes, dtype=np.float64)
    centres, counts = _binned(mags, delta_m)
    peak = float(centres[int(np.argmax(counts))])
    m_c = round(peak + correction, 4)
    n_above = int(np.sum(mags >= m_c - delta_m / 2.0 - 1e-9))
    b = _b_aki(mags, m_c, delta_m)
    return McEstimate(m_c, "maxc", b, n_above, {"peak_bin": peak})


def estimate_mc_b_stability(
    magnitudes: ArrayLike,
    delta_m: float = 0.1,
    stability_window: float = 0.5,
) -> McEstimate:
    """Completeness by ``b``-value stability (Cao & Gao, 2002).

    Scanning trial cutoffs upward, the ``b``-value is biased low while the
    catalogue is still incomplete and stabilises once ``m_c`` is reached. The
    estimate is the lowest trial ``m_c`` at which ``b`` agrees with the average
    over the next ``stability_window`` magnitude units to within the Shi & Bolt
    (1982) uncertainty.

    Assumptions: the FMD is GR-distributed above the true ``m_c``; enough events
    per trial level for a meaningful ``b``.

    Args:
        magnitudes: Event magnitudes.
        delta_m: Magnitude bin width / trial-cutoff step.
        stability_window: Width (magnitude units) of the forward averaging band.

    Returns:
        An :class:`McEstimate`; falls back to MAXC if no level stabilises.
    """
    mags = np.asarray(magnitudes, dtype=np.float64)
    n_steps = int(round(stability_window / delta_m))
    trials = np.arange(mags.min(), mags.max() - stability_window, delta_m)
    for mc in trials:
        b_vals = []
        for k in range(n_steps + 1):
            above = mags[mags >= mc + k * delta_m - delta_m / 2.0 - 1e-9]
            if above.size < 25:
                b_vals = []
                break
            b_vals.append(_b_aki(mags, mc + k * delta_m, delta_m))
        if not b_vals:
            continue
        b_here = b_vals[0]
        b_avg = float(np.mean(b_vals))
        above0 = mags[mags >= mc - delta_m / 2.0 - 1e-9]
        # Shi & Bolt (1982) standard error of b.
        sigma_b = 2.3 * b_here**2 * float(np.std(above0)) / np.sqrt(above0.size)
        if abs(b_here - b_avg) <= sigma_b:
            mc_r = round(float(mc), 4)
            return McEstimate(
                mc_r, "mbs", b_here, int(above0.size),
                {"sigma_b": sigma_b, "b_avg": b_avg},
            )
    logger.warning("b-stability did not converge; falling back to MAXC.")
    return estimate_mc_maxc(mags, delta_m)


def estimate_mc_goodness_of_fit(
    magnitudes: ArrayLike,
    delta_m: float = 0.1,
    target_r: float = 90.0,
) -> McEstimate:
    """Goodness-of-fit estimate (Wiemer & Wyss, 2000).

    For each trial ``m_c`` the GR law is fitted and a synthetic cumulative FMD
    is compared with the observed one through the residual
    ``R = 100 (1 - sum|obs - syn| / sum obs)``. ``m_c`` is the lowest level
    reaching ``target_r`` (typically 90 or 95). Falls back to the best-R level,
    then MAXC, if the target is never met.

    Args:
        magnitudes: Event magnitudes.
        delta_m: Magnitude bin width.
        target_r: Required goodness-of-fit percentage.

    Returns:
        An :class:`McEstimate`.
    """
    mags = np.asarray(magnitudes, dtype=np.float64)
    centres, counts = _binned(mags, delta_m)
    cum_obs = np.cumsum(counts[::-1])[::-1]  # N(>= m) per bin
    best = (-np.inf, float(centres[0]), float("nan"))
    for i, mc in enumerate(centres[:-2]):
        above = mags[mags >= mc - delta_m / 2.0 - 1e-9]
        if above.size < 25:
            continue
        b = _b_aki(mags, float(mc), delta_m)
        a = np.log10(above.size) + b * mc
        syn = np.power(10.0, a - b * centres[i:])
        obs = cum_obs[i:]
        denom = float(np.sum(obs))
        r = 100.0 * (1.0 - float(np.sum(np.abs(obs - syn))) / denom)
        if r > best[0]:
            best = (r, float(mc), b)
        if r >= target_r:
            n_above = int(np.sum(mags >= mc - delta_m / 2.0 - 1e-9))
            return McEstimate(round(float(mc), 4), "gft", b, n_above, {"R": r})
    logger.warning("GFT did not reach R=%.0f; using best-fit level.", target_r)
    r, mc, b = best
    n_above = int(np.sum(mags >= mc - delta_m / 2.0 - 1e-9))
    return McEstimate(round(mc, 4), "gft", b, n_above, {"R": r})


def estimate_mc_ks(
    magnitudes: ArrayLike, delta_m: float = 0.1
) -> McEstimate:
    """KS-distance estimate (Clauset et al., 2009, applied to the GR law).

    For each trial ``m_c`` the exponential (GR) tail is fitted and the
    Kolmogorov-Smirnov distance between the empirical and fitted distributions
    of ``m - m_c`` is computed. ``m_c`` is the level minimising that distance.

    Args:
        magnitudes: Event magnitudes.
        delta_m: Trial-cutoff step.

    Returns:
        An :class:`McEstimate`.
    """
    from scipy import stats

    mags = np.asarray(magnitudes, dtype=np.float64)
    centres, _ = _binned(mags, delta_m)
    best = (np.inf, float(centres[0]), float("nan"))
    for mc in centres[:-2]:
        above = mags[mags >= mc - delta_m / 2.0 - 1e-9]
        if above.size < 25:
            continue
        beta = estimate_beta_tinti(above, float(mc), delta_m=delta_m)
        ks = float(stats.kstest(above - mc, "expon", args=(0.0, 1.0 / beta))[0])
        if ks < best[0]:
            best = (ks, float(mc), beta * _LOG10E)
    ks, mc, b = best
    n_above = int(np.sum(mags >= mc - delta_m / 2.0 - 1e-9))
    return McEstimate(round(mc, 4), "ks", b, n_above, {"ks_distance": ks})


_METHODS = {
    "maxc": estimate_mc_maxc,
    "mbs": estimate_mc_b_stability,
    "gft": estimate_mc_goodness_of_fit,
    "ks": estimate_mc_ks,
}


def estimate_mc(
    magnitudes: ArrayLike,
    method: str = "maxc",
    delta_m: float = 0.1,
) -> McEstimate:
    """Estimate the completeness magnitude with the requested ``method``.

    Args:
        magnitudes: Event magnitudes.
        method: One of ``"maxc"`` (default), ``"mbs"``, ``"gft"``, ``"ks"``.
        delta_m: Magnitude bin width.

    Returns:
        An :class:`McEstimate`.

    Raises:
        ValueError: If ``method`` is unknown or there are too few events.
    """
    mags = np.asarray(magnitudes, dtype=np.float64)
    if mags.size < 25:
        raise ValueError(
            f"Need >=25 magnitudes to estimate m_c, got {mags.size}."
        )
    if method not in _METHODS:
        raise ValueError(
            f"Unknown m_c method {method!r}; choose from {sorted(_METHODS)}."
        )
    est = _METHODS[method](mags, delta_m=delta_m)
    logger.info(
        "Estimated m_c=%.2f (%s, b=%.2f, N>=mc=%d).",
        est.m_c, est.method, est.b_value if est.b_value is not None else float("nan"),
        est.n_above,
    )
    return est


def validate_mc(
    magnitudes: ArrayLike,
    m_c: float,
    method: str = "maxc",
    delta_m: float = 0.1,
    tolerance: float = 0.3,
) -> tuple[bool, str]:
    """Sanity-check a user-supplied ``m_c`` against the catalogue.

    Flags the two failure modes that silently corrupt calibration: an ``m_c``
    *below the smallest recorded magnitude* (the catalogue cannot be complete
    there, and the ``b``-estimator then divides by a partly empty range), and an
    ``m_c`` far below the data-driven estimate.

    Args:
        magnitudes: Event magnitudes.
        m_c: The user-supplied completeness magnitude.
        method: Estimator used for the comparison.
        delta_m: Magnitude bin width.
        tolerance: Allowed shortfall below the estimated ``m_c`` (mag units).

    Returns:
        Tuple ``(ok, message)``. ``ok`` is ``False`` when ``m_c`` is unsafe.
    """
    mags = np.asarray(magnitudes, dtype=np.float64)
    m_min = float(mags.min())
    if m_c < m_min - 1e-9:
        return False, (
            f"m_c={m_c:.2f} is below the smallest recorded magnitude "
            f"{m_min:.2f}; the catalogue cannot be complete there, so the "
            f"b-value (and hence the branching ratio) will be wrong. "
            f"Estimate m_c from the data instead."
        )
    try:
        est = estimate_mc(mags, method=method, delta_m=delta_m).m_c
    except ValueError:
        return True, "too few events to cross-check m_c."
    if m_c < est - tolerance:
        return False, (
            f"m_c={m_c:.2f} is well below the estimated completeness "
            f"{est:.2f} ({method}); b will be underestimated. Consider "
            f"m_c>={est:.2f}."
        )
    return True, f"m_c={m_c:.2f} is consistent with estimate {est:.2f} ({method})."
