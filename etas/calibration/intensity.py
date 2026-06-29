"""Conditional intensity, triggering densities and the ETAS log-likelihood.

This module builds the causal source-target pairs once and exposes:

* :func:`build_trigger_pairs`  -- enumerate causal ``(i -> j)`` pairs with their
  time separations and squared distances (optionally sparsified by cutoffs);
* :func:`triggering_density`   -- the per-pair triggering density ``g_ij``;
* :func:`intensity_at_events`  -- total conditional intensity at each event;
* :func:`log_likelihood`       -- the observed-data ETAS log-likelihood;
* :func:`expected_q`           -- the latent-variable expected complete-data
  log-likelihood maximised in the M-step.

The conditional intensity is

.. math::

    \\lambda(t_j) = \\mu\\, u_j + \\sum_{i:\\,t_i<t_j}
        \\kappa(m_i)\\, g(t_j - t_i)\\, f(r_{ij}; m_i),

with the productivity, Omori and spatial kernels from :mod:`etas.kernels`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from etas.kernels.productivity import productivity
from etas.kernels.spatial import spatial_kernel
from etas.kernels.temporal import omori_integral, omori_kernel
from etas.model.parameters import ETASParameters

__all__ = [
    "EventGeometry",
    "TriggerPairs",
    "build_trigger_pairs",
    "triggering_density",
    "intensity_at_events",
    "log_likelihood",
    "expected_q",
]


@dataclass
class EventGeometry:
    """Planar geometry of a catalogue for intensity computations.

    Attributes:
        days: Event times as decimal days (sorted ascending).
        x: Event x-coordinates (km).
        y: Event y-coordinates (km).
        magnitude: Event magnitudes.
        t_end: End of the observation window (decimal days); offspring after
            this time are outside the window.
        m_ref: Reference magnitude for the kernels.
    """

    days: NDArray[np.float64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    magnitude: NDArray[np.float64]
    t_end: float
    m_ref: float

    @property
    def n(self) -> int:
        """Number of events."""
        return self.days.size


@dataclass
class TriggerPairs:
    """Flat arrays describing every causal source-target pair ``(i -> j)``.

    Attributes:
        source: Source indices ``i`` (the earlier, triggering events).
        target: Target indices ``j`` (the later, triggered events).
        time_delta: ``days[j] - days[i]`` (> 0), in days.
        dist_sq: Squared epicentral distance ``r_ij^2`` (km^2).
        source_mag: Magnitude of the source event ``m_i``.
    """

    source: NDArray[np.int64]
    target: NDArray[np.int64]
    time_delta: NDArray[np.float64]
    dist_sq: NDArray[np.float64]
    source_mag: NDArray[np.float64]


def build_trigger_pairs(
    geom: EventGeometry,
    max_time_days: float | None = None,
    max_distance_km: float | None = None,
) -> TriggerPairs:
    """Enumerate causal source-target pairs, optionally sparsified by cutoffs.

    For each target event ``j`` every earlier event ``i`` (``t_i < t_j``) is a
    potential source. Optional time/distance cutoffs drop negligible far pairs,
    which makes large catalogues tractable without materially changing the
    intensity (the kernels decay quickly).

    Args:
        geom: Catalogue geometry.
        max_time_days: If set, drop pairs with ``time_delta`` above this.
        max_distance_km: If set, drop pairs farther apart than this.

    Returns:
        A :class:`TriggerPairs` with one entry per retained causal pair.
    """
    n = geom.n
    src_list: list[NDArray[np.int64]] = []
    tgt_list: list[NDArray[np.int64]] = []
    dt_list: list[NDArray[np.float64]] = []
    dsq_list: list[NDArray[np.float64]] = []
    smag_list: list[NDArray[np.float64]] = []

    max_dsq = None if max_distance_km is None else max_distance_km**2
    for j in range(1, n):
        i_idx = np.arange(0, j, dtype=np.int64)
        dt = geom.days[j] - geom.days[i_idx]
        if max_time_days is not None:
            keep = dt <= max_time_days
            i_idx, dt = i_idx[keep], dt[keep]
        if i_idx.size == 0:
            continue
        dx = geom.x[j] - geom.x[i_idx]
        dy = geom.y[j] - geom.y[i_idx]
        dsq = dx * dx + dy * dy
        if max_dsq is not None:
            keep = dsq <= max_dsq
            i_idx, dt, dsq = i_idx[keep], dt[keep], dsq[keep]
        if i_idx.size == 0:
            continue
        src_list.append(i_idx)
        tgt_list.append(np.full(i_idx.size, j, dtype=np.int64))
        dt_list.append(dt)
        dsq_list.append(dsq)
        smag_list.append(geom.magnitude[i_idx])

    if not src_list:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return TriggerPairs(empty_i, empty_i, empty_f, empty_f, empty_f)

    return TriggerPairs(
        source=np.concatenate(src_list),
        target=np.concatenate(tgt_list),
        time_delta=np.concatenate(dt_list),
        dist_sq=np.concatenate(dsq_list),
        source_mag=np.concatenate(smag_list),
    )


def triggering_density(
    pairs: TriggerPairs,
    params: ETASParameters,
) -> NDArray[np.float64]:
    """Per-pair triggering density ``g_ij = kappa(m_i) g(dt) f(r; m_i)``.

    Args:
        pairs: Causal pairs.
        params: ETAS parameters.

    Returns:
        Array of triggering densities, one per pair.
    """
    kappa = productivity(pairs.source_mag, params.k, params.alpha, params.m_ref)
    g_t = omori_kernel(pairs.time_delta, params.c, params.p)
    dist = np.sqrt(pairs.dist_sq)
    f_s = spatial_kernel(
        dist, pairs.source_mag, params.d, params.gamma, params.q, params.m_ref
    )
    return kappa * g_t * f_s


def intensity_at_events(
    geom: EventGeometry,
    pairs: TriggerPairs,
    params: ETASParameters,
    mu_field: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Total conditional intensity at every event and the per-pair densities.

    Args:
        geom: Catalogue geometry.
        pairs: Causal pairs.
        params: ETAS parameters.
        mu_field: Background rate ``mu * u_j`` at each event (events/day),
            length ``geom.n``.

    Returns:
        Tuple ``(lambda_j, g_ij)`` where ``lambda_j`` has length ``geom.n`` and
        ``g_ij`` is the per-pair triggering density.
    """
    g_ij = triggering_density(pairs, params)
    lam = np.array(mu_field, dtype=np.float64, copy=True)
    np.add.at(lam, pairs.target, g_ij)
    return lam, g_ij


def expected_integral(
    geom: EventGeometry,
    params: ETASParameters,
    mu_total: float,
) -> float:
    """Compensator: expected total number of events ``int lambda dt dx dy``.

    Splits into a background part ``mu_total * T`` (the field integrates to one
    over space) and a triggering part ``sum_i kappa(m_i) * G_i`` where ``G_i``
    is the fraction of offspring inside the temporal window and the spatial
    integral is taken as one (full-plane normalisation; edge effects neglected).

    Args:
        geom: Catalogue geometry.
        params: ETAS parameters.
        mu_total: Global background rate ``mu`` (events/day) such that
            ``mu * T`` is the expected background count.

    Returns:
        The expected total event count (a positive float).
    """
    window = geom.t_end - geom.days[0]
    background = mu_total * window
    kappa = productivity(geom.magnitude, params.k, params.alpha, params.m_ref)
    g_window = omori_integral(0.0, geom.t_end - geom.days, params.c, params.p)
    triggering = float(np.sum(kappa * g_window))
    return float(background + triggering)


def log_likelihood(
    geom: EventGeometry,
    pairs: TriggerPairs,
    params: ETASParameters,
    mu_field: NDArray[np.float64],
    mu_total: float,
) -> float:
    """Observed-data ETAS log-likelihood ``sum log lambda_j - compensator``.

    Args:
        geom: Catalogue geometry.
        pairs: Causal pairs.
        params: ETAS parameters.
        mu_field: Background rate at each event (events/day).
        mu_total: Global background rate ``mu``.

    Returns:
        The log-likelihood value.
    """
    lam, _ = intensity_at_events(geom, pairs, params, mu_field)
    lam = np.clip(lam, 1e-300, None)
    compensator = expected_integral(geom, params, mu_total)
    return float(np.sum(np.log(lam)) - compensator)


def expected_q(
    geom: EventGeometry,
    pairs: TriggerPairs,
    params: ETASParameters,
    rho: NDArray[np.float64],
    phi: NDArray[np.float64],
    mu_field: NDArray[np.float64],
    mu_total: float,
) -> float:
    """Expected complete-data log-likelihood (the EM Q-function).

    .. math::

        Q = \\sum_j \\phi_j \\log(\\mu u_j)
            + \\sum_{(i,j)} \\rho_{ij}\\big[\\log\\kappa(m_i)
              + \\log g(\\Delta t) + \\log f(r; m_i)\\big]
            - \\Big(\\mu T + \\sum_i \\kappa(m_i) G_i\\Big).

    Args:
        geom: Catalogue geometry.
        pairs: Causal pairs.
        params: ETAS parameters.
        rho: Triggering responsibilities ``rho_ij`` (one per pair).
        phi: Background probabilities ``phi_j`` (length ``geom.n``).
        mu_field: Background rate at each event (events/day).
        mu_total: Global background rate ``mu``.

    Returns:
        The Q-function value.
    """
    kappa_pair = productivity(
        pairs.source_mag, params.k, params.alpha, params.m_ref
    )
    g_t = omori_kernel(pairs.time_delta, params.c, params.p)
    dist = np.sqrt(pairs.dist_sq)
    f_s = spatial_kernel(
        dist, pairs.source_mag, params.d, params.gamma, params.q, params.m_ref
    )
    trig_term = float(
        np.sum(
            rho
            * (
                np.log(np.clip(kappa_pair, 1e-300, None))
                + np.log(np.clip(g_t, 1e-300, None))
                + np.log(np.clip(f_s, 1e-300, None))
            )
        )
    )
    bg_term = float(np.sum(phi * np.log(np.clip(mu_field, 1e-300, None))))
    compensator = expected_integral(geom, params, mu_total)
    return bg_term + trig_term - compensator
