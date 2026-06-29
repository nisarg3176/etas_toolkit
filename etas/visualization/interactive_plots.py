"""Interactive visualisations (Plotly) exportable to standalone HTML.

These complement the static matplotlib figures with hover-enabled, zoomable
views suitable for exploratory analysis and embedding in HTML reports. Plotly is
imported lazily, so this module imports cleanly even when Plotly is not
installed; calling a function then raises a clear error. Install with
``pip install plotly`` (or ``pip install etas-toolkit[viz]``).
"""

from __future__ import annotations

import numpy as np

from ..calibration.em import CalibrationResult
from ..declustering.decluster import DeclusteringResult
from ..io.catalog import Catalog

__all__ = [
    "interactive_catalog_map",
    "interactive_convergence",
    "interactive_trigger_graph",
    "save_interactive",
]


def _go():
    """Lazily import plotly.graph_objects with a helpful error message."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Interactive plots require Plotly. Install with "
            "`pip install plotly` or `pip install etas-toolkit[viz]`."
        ) from exc
    return go


def interactive_catalog_map(
    catalog: Catalog,
    result: DeclusteringResult | None = None,
    title: str = "Earthquake catalogue",
):
    """Interactive epicentre map with magnitude/time hover information.

    Args:
        catalog: The catalogue to plot.
        result: Optional declustering result; if given, points are coloured by
            background probability.
        title: Figure title.

    Returns:
        A Plotly ``Figure``.
    """
    go = _go()
    lon = catalog.longitudes
    lat = catalog.latitudes
    mag = catalog.magnitudes
    if result is not None:
        color = result.background_probability
        colorbar = dict(title="P(background)")
        cmin, cmax = 0.0, 1.0
    else:
        color = mag
        colorbar = dict(title="magnitude")
        cmin, cmax = float(mag.min()), float(mag.max())
    fig = go.Figure(
        go.Scattergeo(
            lon=lon, lat=lat, mode="markers",
            marker=dict(
                size=3 + 2 * (mag - mag.min()),
                color=color, colorscale="Viridis",
                colorbar=colorbar, cmin=cmin, cmax=cmax,
                line=dict(width=0),
            ),
            text=[f"m{m:.1f}" for m in mag],
        )
    )
    fig.update_layout(title=title, geo=dict(scope="world", resolution=50))
    fig.update_geos(fitbounds="locations")
    return fig


def interactive_convergence(result: CalibrationResult):
    """Interactive EM log-likelihood convergence curve.

    Args:
        result: A calibration result with an ``ll_history``.

    Returns:
        A Plotly ``Figure``.
    """
    go = _go()
    ll = result.ll_history
    fig = go.Figure(
        go.Scatter(x=list(range(1, len(ll) + 1)), y=ll, mode="lines+markers")
    )
    fig.update_layout(
        title="EM convergence",
        xaxis_title="iteration",
        yaxis_title="log-likelihood",
    )
    return fig


def interactive_trigger_graph(
    catalog: Catalog,
    result: DeclusteringResult,
    probability_threshold: float = 0.05,
):
    """Interactive triggering graph: edges weighted by ``rho_ij``.

    Args:
        catalog: The catalogue.
        result: Declustering result carrying the sparse ``rho`` matrix.
        probability_threshold: Minimum ``rho_ij`` for an edge to be drawn.

    Returns:
        A Plotly ``Figure``.
    """
    go = _go()
    lon, lat = catalog.longitudes, catalog.latitudes
    coo = result.rho_matrix.tocoo()
    edge_lon, edge_lat = [], []
    for i, j, w in zip(coo.row, coo.col, coo.data):
        if w >= probability_threshold:
            edge_lon += [lon[i], lon[j], None]
            edge_lat += [lat[i], lat[j], None]
    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lon=edge_lon, lat=edge_lat, mode="lines",
            line=dict(width=0.5, color="rgba(120,120,120,0.5)"),
            name="triggering",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=lon, lat=lat, mode="markers",
            marker=dict(
                size=3, color=result.background_probability,
                colorscale="RdBu", colorbar=dict(title="P(background)"),
            ),
            name="events",
        )
    )
    fig.update_layout(title="Probabilistic triggering graph")
    fig.update_geos(fitbounds="locations")
    return fig


def save_interactive(fig, path: str) -> str:
    """Write a Plotly figure to a self-contained HTML file.

    Args:
        fig: A Plotly ``Figure``.
        path: Output ``.html`` path.

    Returns:
        The path written.
    """
    fig.write_html(path, include_plotlyjs="cdn")
    return path
