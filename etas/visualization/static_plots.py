"""Publication-quality static visualisations (matplotlib).

Every function returns a :class:`matplotlib.figure.Figure` so the caller decides
whether to display, save (PNG/SVG/PDF) or further annotate it. Colour choices are
perceptually uniform and colour-blind friendly where a sequential map is needed.

The module deliberately avoids any global pyplot state (no ``plt.show`` side
effects) so that figures can be generated headlessly in scripts and notebooks.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from numpy.typing import NDArray

from ..calibration.em import CalibrationResult
from ..declustering.decluster import DeclusteringResult
from ..genealogy.genealogy import GenealogyGraph
from ..io.catalog import Catalog
from ..kernels.magnitude import estimate_b_value, gutenberg_richter_survival
from ..kernels.temporal import omori_kernel
from ..model.parameters import ETASParameters

_SEQUENTIAL = "viridis"


def plot_catalog_map(
    catalog: Catalog,
    title: str = "Earthquake catalogue",
    figsize: tuple[float, float] = (7.0, 6.0),
) -> Figure:
    """Scatter map of epicentres sized by magnitude and coloured by time.

    Args:
        catalog: Catalogue to plot.
        title: Figure title.
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    mags = catalog.magnitudes
    sizes = 2.0 ** (mags - mags.min() + 1.0)
    sc = ax.scatter(
        catalog.longitudes, catalog.latitudes, s=sizes, c=catalog.days,
        cmap=_SEQUENTIAL, alpha=0.7, edgecolors="none",
    )
    fig.colorbar(sc, ax=ax, label="days since start")
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    return fig


def plot_declustered_map(
    catalog: Catalog,
    result: DeclusteringResult,
    figsize: tuple[float, float] = (7.0, 6.0),
) -> Figure:
    """Map coloured by background probability (immigrants vs aftershocks).

    Args:
        catalog: Catalogue.
        result: Declustering result providing background probabilities.
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    mags = catalog.magnitudes
    sizes = 2.0 ** (mags - mags.min() + 1.0)
    sc = ax.scatter(
        catalog.longitudes, catalog.latitudes, s=sizes,
        c=result.background_probability, cmap="coolwarm_r", vmin=0.0, vmax=1.0,
        alpha=0.8, edgecolors="none",
    )
    fig.colorbar(sc, ax=ax, label="background probability")
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title("Stochastic declustering")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    return fig


def plot_background_intensity(
    result: CalibrationResult,
    grid_size: int = 120,
    figsize: tuple[float, float] = (7.0, 6.0),
) -> Figure:
    """Filled-contour map of the estimated background intensity field.

    Args:
        result: Calibration result carrying the background field and projection.
        grid_size: Number of grid cells per axis.
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure.
    """
    field = result.background_field
    geom = result.geometry
    xs = np.linspace(geom.x.min(), geom.x.max(), grid_size)
    ys = np.linspace(geom.y.min(), geom.y.max(), grid_size)
    gx, gy = np.meshgrid(xs, ys)
    density = field.density(gx.ravel(), gy.ravel()).reshape(gx.shape)
    rate = density * result.mu_total

    lon, lat = result.projection.inverse(gx.ravel(), gy.ravel())
    lon = lon.reshape(gx.shape)
    lat = lat.reshape(gx.shape)

    fig, ax = plt.subplots(figsize=figsize)
    cf = ax.contourf(lon, lat, rate, levels=20, cmap=_SEQUENTIAL)
    fig.colorbar(cf, ax=ax, label="background rate (events/day/km$^2$)")
    ax.scatter(
        result.projection.inverse(geom.x, geom.y)[0],
        result.projection.inverse(geom.x, geom.y)[1],
        s=3, c="white", alpha=0.4, edgecolors="none",
    )
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title("Background intensity field")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    return fig


def plot_likelihood_convergence(
    result: CalibrationResult, figsize: tuple[float, float] = (6.0, 4.0)
) -> Figure:
    """Plot the EM log-likelihood as a function of iteration.

    Args:
        result: Calibration result with ``ll_history``.
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(range(1, len(result.ll_history) + 1), result.ll_history,
            marker="o", ms=3)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("log-likelihood")
    ax.set_title("EM convergence")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_magnitude_frequency(
    catalog: Catalog,
    m_c: float,
    figsize: tuple[float, float] = (6.0, 4.5),
    b_value: float | None = None,
    b_value_method: str = "tinti",
    branching_ratio: float | None = None,
) -> Figure:
    """Gutenberg-Richter frequency-magnitude distribution with a fitted line.

    Plots the empirical complementary cumulative count alongside the
    maximum-likelihood GR survival curve.

    .. important::
        ``m_c`` **must** be the same completeness magnitude that calibration
        used. Passing an ``m_c`` *below* the catalogue's true completeness keeps
        events in the FMD roll-over region, which inflates the mean magnitude
        excess and drives the GR slope ``b`` artificially low (e.g. a catalogue
        complete at ``M3.6`` plotted with ``m_c=3.0`` yields ``b~0.44`` instead
        of ``~1.1``). To guarantee the line matches calibration, pass the
        already-fitted ``b_value`` (``result.parameters.b_value``) rather than
        letting this function recompute it.

    Args:
        catalog: Catalogue.
        m_c: Completeness magnitude (the value calibration used).
        figsize: Figure size in inches.
        b_value: Pre-computed GR ``b``-value to draw the reference line. When
            ``None`` it is estimated here from the events at or above ``m_c``
            using ``b_value_method``. Supplying the calibrated value keeps the
            figure consistent with the fitted ETAS parameters.
        b_value_method: Estimator used only when ``b_value is None``
            (``"tinti"``, ``"b_positive"`` or ``"jalilian"``). For continuous
            magnitudes ``"tinti"`` and ``"jalilian"`` are identical
            (``1 / mean-excess``), so this matches the calibrator's default.
        branching_ratio: Optional branching ratio ``n`` to annotate.

    Returns:
        The matplotlib figure.
    """
    mags = np.sort(catalog.magnitudes)
    mags = mags[mags >= m_c]
    counts = np.arange(mags.size, 0, -1)
    if b_value is None:
        b_value = estimate_b_value(mags, m_c, method=b_value_method)
    beta = b_value * np.log(10.0)
    grid = np.linspace(m_c, mags.max(), 100)
    survival = gutenberg_richter_survival(grid, beta, m_c) * mags.size

    fig, ax = plt.subplots(figsize=figsize)
    ax.semilogy(mags, counts, ".", ms=4, label="observed")
    ax.semilogy(grid, survival, "-", color="crimson",
                label=f"GR fit (b={b_value:.2f})")
    ax.axvline(m_c, color="grey", ls="--", lw=0.8, alpha=0.7,
               label=f"$m_c$={m_c:.2f}")
    ax.set_xlabel("magnitude")
    ax.set_ylabel("N($\\geq$ m)")
    ax.set_title("Frequency-magnitude distribution")

    annotations = [f"N($\\geq m_c$) = {mags.size}", f"b = {b_value:.2f}",
                   f"$m_c$ = {m_c:.2f}"]
    if branching_ratio is not None and np.isfinite(branching_ratio):
        annotations.append(f"n = {branching_ratio:.2f}")
    ax.text(
        0.97, 0.97, "\n".join(annotations), transform=ax.transAxes,
        ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85),
    )
    ax.legend(loc="lower left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_omori_kernel(
    params: ETASParameters,
    t_max: float = 100.0,
    figsize: tuple[float, float] = (6.0, 4.0),
) -> Figure:
    """Plot the fitted modified-Omori temporal kernel on log-log axes.

    Args:
        params: ETAS parameters.
        t_max: Maximum elapsed time to plot (days).
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure.
    """
    t = np.logspace(-3, np.log10(t_max), 200)
    g = omori_kernel(t, params.c, params.p)
    fig, ax = plt.subplots(figsize=figsize)
    ax.loglog(t, g)
    ax.set_xlabel("time since mainshock (days)")
    ax.set_ylabel("g(t) (1/day)")
    ax.set_title(f"Omori kernel (c={params.c:.3g}, p={params.p:.3g})")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_trigger_graph(
    genealogy: GenealogyGraph,
    catalog: Catalog,
    min_probability: float = 0.05,
    figsize: tuple[float, float] = (7.0, 6.0),
) -> Figure:
    """Draw triggering edges on the map, weighted by probability.

    Args:
        genealogy: Genealogy graph.
        catalog: Catalogue (for coordinates).
        min_probability: Minimum edge probability to draw.
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure.
    """
    lon = catalog.longitudes
    lat = catalog.latitudes
    segments: list[list[tuple[float, float]]] = []
    weights: list[float] = []
    for src, tgt, data in genealogy.graph.edges(data=True):
        if data["weight"] >= min_probability:
            segments.append([(lon[src], lat[src]), (lon[tgt], lat[tgt])])
            weights.append(data["weight"])

    fig, ax = plt.subplots(figsize=figsize)
    if segments:
        lc = LineCollection(
            segments, array=np.asarray(weights), cmap="magma",
            linewidths=0.6, alpha=0.6,
        )
        ax.add_collection(lc)
        fig.colorbar(lc, ax=ax, label="triggering probability")
    ax.scatter(lon, lat, s=6, c="black", alpha=0.6, edgecolors="none")
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title("Probabilistic trigger graph")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    return fig


def plot_observed_vs_simulated(
    observed: Catalog,
    simulated: Catalog,
    figsize: tuple[float, float] = (9.0, 4.0),
) -> Figure:
    """Compare observed and simulated catalogues (cumulative count and FMD).

    Args:
        observed: Observed catalogue.
        simulated: Simulated catalogue.
        figsize: Figure size in inches.

    Returns:
        The matplotlib figure.
    """
    fig, (ax_time, ax_mag) = plt.subplots(1, 2, figsize=figsize)

    for cat, label, colour in (
        (observed, "observed", "navy"),
        (simulated, "simulated", "darkorange"),
    ):
        days = np.sort(cat.days)
        ax_time.plot(days, np.arange(1, days.size + 1), label=label, color=colour)
        mags = np.sort(cat.magnitudes)
        counts = np.arange(mags.size, 0, -1)
        ax_mag.semilogy(mags, counts, ".", ms=3, label=label, color=colour)

    ax_time.set_xlabel("days")
    ax_time.set_ylabel("cumulative count")
    ax_time.set_title("Cumulative occurrence")
    ax_time.legend()
    ax_time.grid(True, alpha=0.3)

    ax_mag.set_xlabel("magnitude")
    ax_mag.set_ylabel("N($\\geq$ m)")
    ax_mag.set_title("Frequency-magnitude")
    ax_mag.legend()
    ax_mag.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    return fig


def save_figure(
    fig: Figure,
    path_stem: str,
    formats: tuple[str, ...] = ("png",),
    dpi: int = 150,
) -> list[str]:
    """Save a figure to one or more formats.

    Args:
        fig: Figure to save.
        path_stem: Output path without extension.
        formats: Iterable of extensions (e.g. ``("png", "svg", "pdf")``).
        dpi: Raster resolution.

    Returns:
        List of written file paths.
    """
    written: list[str] = []
    for fmt in formats:
        out = f"{path_stem}.{fmt}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        written.append(out)
    return written
