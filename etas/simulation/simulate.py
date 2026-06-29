"""Forward simulation of ETAS catalogues via the branching-process construction.

The epidemic-type aftershock sequence (ETAS) model is a marked Hawkes process.
Because every triggering kernel used in this toolkit is separately normalised in
time, space and magnitude, the process admits an exact *thinning-free* branching
construction (Hawkes & Oakes, 1974; Zhuang & Touati, 2015):

1.  **Immigrants (background).** Draw a homogeneous Poisson number of background
    events over the observation window with rate ``mu_total`` (events/day).
    Their times are uniform on ``[0, T]`` and their locations are drawn either
    uniformly over the simulation box or from a calibrated background field.
2.  **Offspring.** Each event of magnitude ``m`` independently spawns a Poisson
    number of direct aftershocks with mean ``kappa(m) = K exp(alpha (m - m_ref))``.
    Each child's elapsed time is sampled from the normalised Omori kernel, its
    spatial offset from the normalised power-law kernel, and its magnitude from
    the Gutenberg-Richter law. Offspring whose time exceeds ``T`` are discarded.
3.  Step 2 recurses over generations until no new events fall inside the window
    (or a safety generation cap is reached).

References:
    Hawkes, A. G. & Oakes, D. (1974). A cluster process representation of a
        self-exciting process. *J. Appl. Probab.* 11, 493-503.
    Ogata, Y. (1998). Space-time point-process models for earthquake
        occurrences. *Ann. Inst. Statist. Math.* 50, 379-402.
    Zhuang, J. & Touati, S. (2015). Stochastic simulation of earthquake
        catalogs. *CORSSA*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..background.kde import BackgroundField
from ..io.catalog import Catalog
from ..kernels.magnitude import simulate_magnitudes
from ..kernels.productivity import productivity
from ..kernels.spatial import simulate_spatial_offsets
from ..kernels.temporal import simulate_omori_times
from ..model.parameters import ETASParameters
from ..utils.logging import get_logger
from ..utils.transforms import LocalProjection

logger = get_logger(__name__)

_SIM_REFERENCE_TIME = pd.Timestamp("2000-01-01T00:00:00")


@dataclass
class SimulatedCatalog:
    """Result of a forward ETAS simulation.

    Attributes:
        catalog: The simulated :class:`Catalog` (geographic coordinates).
        x: Simulated x-coordinates (km) in the projection plane.
        y: Simulated y-coordinates (km).
        days: Elapsed days of each event since the window start.
        magnitude: Event magnitudes.
        parent: Parent index for each event (``-1`` for background events).
        generation: Branching generation (``0`` for background).
        projection: Projection used to map km back to lon/lat.
    """

    catalog: Catalog
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    days: NDArray[np.float64]
    magnitude: NDArray[np.float64]
    parent: NDArray[np.int64]
    generation: NDArray[np.int64]
    projection: LocalProjection

    @property
    def n_background(self) -> int:
        """Number of background (immigrant) events."""
        return int(np.sum(self.parent < 0))

    @property
    def n_triggered(self) -> int:
        """Number of triggered (aftershock) events."""
        return int(np.sum(self.parent >= 0))


def _sample_background_locations(
    n: int,
    region_km: tuple[float, float, float, float],
    background_field: BackgroundField | None,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample ``n`` background locations (km).

    If a calibrated :class:`BackgroundField` is supplied, locations are drawn by
    weighted resampling of its kernel centres followed by Gaussian jitter equal
    to the field bandwidth (exact sampling from a Gaussian KDE). Otherwise the
    locations are uniform over ``region_km``.

    Args:
        n: Number of locations to draw.
        region_km: ``(xmin, xmax, ymin, ymax)`` simulation box in km.
        background_field: Optional calibrated background field.
        rng: Random generator.

    Returns:
        Tuple ``(x, y)`` of length-``n`` coordinate arrays (km).
    """
    if n == 0:
        return np.empty(0), np.empty(0)
    if background_field is None or background_field.weights.sum() <= 0.0:
        xmin, xmax, ymin, ymax = region_km
        return (
            rng.uniform(xmin, xmax, size=n),
            rng.uniform(ymin, ymax, size=n),
        )
    probs = background_field.weights / background_field.weights.sum()
    idx = rng.choice(background_field.x.size, size=n, p=probs)
    jitter_x = rng.normal(0.0, background_field.bandwidth, size=n)
    jitter_y = rng.normal(0.0, background_field.bandwidth, size=n)
    return background_field.x[idx] + jitter_x, background_field.y[idx] + jitter_y


def simulate_catalog(
    parameters: ETASParameters,
    duration_days: float,
    region_km: tuple[float, float, float, float],
    projection: LocalProjection,
    m_c: float,
    *,
    m_max: float | None = None,
    background_field: BackgroundField | None = None,
    mu_total: float | None = None,
    max_generations: int = 100,
    seed: int | None = None,
) -> SimulatedCatalog:
    """Simulate an ETAS catalogue by the branching-process construction.

    Args:
        parameters: Calibrated (or hypothesised) ETAS parameters. ``mu`` is the
            background rate per unit area (events/day/km^2); it is used only if
            ``mu_total`` is not given.
        duration_days: Length ``T`` of the observation window (days).
        region_km: ``(xmin, xmax, ymin, ymax)`` simulation box in km. Used for
            uniform background sampling and to compute the total background rate
            from ``parameters.mu`` when ``mu_total`` is ``None``.
        projection: Projection mapping plane km back to longitude/latitude.
        m_c: Completeness magnitude; minimum simulated magnitude.
        m_max: Optional upper truncation magnitude for the GR law.
        background_field: Optional calibrated field for spatially heterogeneous
            immigrant locations. Its weights set ``mu_total`` if that argument is
            ``None`` and the field is supplied.
        mu_total: Optional explicit total background rate (events/day) over the
            whole window. Overrides the area-integrated ``parameters.mu``.
        max_generations: Safety cap on the number of branching generations.
        seed: Random seed for reproducibility.

    Returns:
        A :class:`SimulatedCatalog` with full ancestry information.

    Raises:
        ValueError: If ``duration_days`` is non-positive.

    Notes:
        The expected immigrant count is ``mu_total * T``. The expected number of
        direct offspring of an event is its productivity ``kappa(m)``; the total
        cluster size is finite in expectation provided the branching ratio
        ``n = K beta / (beta - alpha) < 1`` (Helmstetter & Sornette, 2002).
    """
    if duration_days <= 0.0:
        raise ValueError(f"duration_days must be > 0, got {duration_days}.")

    # Stability guard: a supercritical branching process has an infinite
    # expected cluster size and will exhaust memory if simulated. Refuse it
    # with a clear, actionable error instead of crashing with a MemoryError.
    n_branch = parameters.branching_ratio(m_max=m_max)
    if not np.isfinite(n_branch) or n_branch >= 1.0:
        raise ValueError(
            f"Refusing to simulate a supercritical ETAS process: branching "
            f"ratio n={n_branch:.3f} >= 1 (alpha={parameters.alpha:.3f}, "
            f"beta={parameters.beta:.3f}, K={parameters.k:.3f}). The expected "
            f"cluster size is infinite, so simulation would not terminate. "
            f"This usually means the calibration used an m_c below the "
            f"catalogue's true completeness, which underestimates b. Re-estimate "
            f"m_c (etas.model.completeness.estimate_mc) and recalibrate, or pass "
            f"a finite m_max small enough to make n<1."
        )

    rng = np.random.default_rng(seed)
    beta = parameters.beta
    xmin, xmax, ymin, ymax = region_km
    area = max((xmax - xmin) * (ymax - ymin), 0.0)

    if mu_total is None:
        if background_field is not None and background_field.weights.sum() > 0.0:
            mu_total = float(background_field.weights.sum() / duration_days)
        else:
            mu_total = float(parameters.mu * area)
    if mu_total < 0.0:
        raise ValueError(f"mu_total must be >= 0, got {mu_total}.")

    # --- generation 0: background immigrants ----------------------------
    n_background = int(rng.poisson(mu_total * duration_days))
    bg_x, bg_y = _sample_background_locations(
        n_background, region_km, background_field, rng
    )
    bg_t = rng.uniform(0.0, duration_days, size=n_background)
    bg_m = simulate_magnitudes(n_background, beta, m_c, m_max, rng)

    days_list: list[NDArray[np.float64]] = [bg_t]
    x_list: list[NDArray[np.float64]] = [bg_x]
    y_list: list[NDArray[np.float64]] = [bg_y]
    mag_list: list[NDArray[np.float64]] = [bg_m]
    parent_list: list[NDArray[np.int64]] = [np.full(n_background, -1, dtype=np.int64)]
    gen_list: list[NDArray[np.int64]] = [np.zeros(n_background, dtype=np.int64)]

    # Global index bookkeeping: parents reference the flattened event order.
    offset = 0  # global index of the first event in the current generation
    current_x, current_y = bg_x, bg_y
    current_t, current_m = bg_t, bg_m

    for generation in range(1, max_generations + 1):
        n_parents = current_t.size
        if n_parents == 0:
            break
        expected = productivity(current_m, parameters.k, parameters.alpha,
                                parameters.m_ref)
        n_children = rng.poisson(expected)
        total_children = int(n_children.sum())
        if total_children == 0:
            break

        parent_local = np.repeat(np.arange(n_parents), n_children)
        parent_global = offset + parent_local

        dt = simulate_omori_times(parameters.c, parameters.p, total_children, rng)
        child_t = current_t[parent_local] + dt
        dx, dy = simulate_spatial_offsets(
            current_m[parent_local], parameters.d, parameters.gamma,
            parameters.q, parameters.m_ref, rng,
        )
        child_x = current_x[parent_local] + dx
        child_y = current_y[parent_local] + dy
        child_m = simulate_magnitudes(total_children, beta, m_c, m_max, rng)

        inside = child_t <= duration_days
        if not np.any(inside):
            break
        child_t = child_t[inside]
        child_x = child_x[inside]
        child_y = child_y[inside]
        child_m = child_m[inside]
        parent_global = parent_global[inside]

        days_list.append(child_t)
        x_list.append(child_x)
        y_list.append(child_y)
        mag_list.append(child_m)
        parent_list.append(parent_global.astype(np.int64))
        gen_list.append(np.full(child_t.size, generation, dtype=np.int64))

        offset += n_parents
        current_x, current_y = child_x, child_y
        current_t, current_m = child_t, child_m
    else:
        logger.warning(
            "Reached max_generations=%d; simulation may be supercritical.",
            max_generations,
        )

    days = np.concatenate(days_list)
    x = np.concatenate(x_list)
    y = np.concatenate(y_list)
    magnitude = np.concatenate(mag_list)
    parent = np.concatenate(parent_list)
    generation_arr = np.concatenate(gen_list)

    # Sort by time and remap parent indices to the sorted order.
    order = np.argsort(days, kind="mergesort")
    inverse = np.empty(order.size, dtype=np.int64)
    inverse[order] = np.arange(order.size)
    days = days[order]
    x = x[order]
    y = y[order]
    magnitude = magnitude[order]
    generation_arr = generation_arr[order]
    parent_sorted = parent[order]
    has_parent = parent_sorted >= 0
    parent_remapped = parent_sorted.copy()
    parent_remapped[has_parent] = inverse[parent_sorted[has_parent]]

    lon, lat = projection.inverse(x, y)
    frame = pd.DataFrame(
        {
            "time": _SIM_REFERENCE_TIME + pd.to_timedelta(days, unit="D"),
            "latitude": lat,
            "longitude": lon,
            "magnitude": magnitude,
        }
    )
    catalog = Catalog(frame, reference_time=_SIM_REFERENCE_TIME)

    logger.info(
        "Simulated %d events (%d background, %d triggered) over %.1f days.",
        days.size, int(np.sum(~has_parent)), int(np.sum(has_parent)),
        duration_days,
    )
    return SimulatedCatalog(
        catalog=catalog,
        x=x,
        y=y,
        days=days,
        magnitude=magnitude,
        parent=parent_remapped,
        generation=generation_arr,
        projection=projection,
    )


def simulate_from_result(
    result: "object",
    duration_days: float | None = None,
    *,
    m_c: float | None = None,
    m_max: float | None = None,
    use_background_field: bool = True,
    seed: int | None = None,
) -> SimulatedCatalog:
    """Convenience wrapper to simulate from a :class:`CalibrationResult`.

    Args:
        result: A ``CalibrationResult`` from :class:`etas.calibration.ETASCalibrator`.
        duration_days: Window length; defaults to the calibrated catalogue span.
        m_c: Completeness magnitude; defaults to the calibration ``m_ref``.
        m_max: Optional GR truncation magnitude.
        use_background_field: If ``True``, draw immigrants from the calibrated
            background field; otherwise sample uniformly over the data box.
        seed: Random seed.

    Returns:
        A :class:`SimulatedCatalog`.
    """
    geom = result.geometry
    params = result.parameters
    if duration_days is None:
        duration_days = float(geom.t_end)
    if m_c is None:
        m_c = float(geom.m_ref)
    region_km = (
        float(geom.x.min()), float(geom.x.max()),
        float(geom.y.min()), float(geom.y.max()),
    )
    field = result.background_field if use_background_field else None
    return simulate_catalog(
        params,
        duration_days,
        region_km,
        result.projection,
        m_c,
        m_max=m_max,
        background_field=field,
        mu_total=result.mu_total,
        seed=seed,
    )
