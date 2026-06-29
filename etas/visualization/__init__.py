"""Static (matplotlib) and interactive (plotly, optional) ETAS visualisations."""

from __future__ import annotations

from .interactive_plots import (
    interactive_catalog_map,
    interactive_convergence,
    interactive_trigger_graph,
    save_interactive,
)
from .static_plots import (
    plot_background_intensity,
    plot_catalog_map,
    plot_declustered_map,
    plot_likelihood_convergence,
    plot_magnitude_frequency,
    plot_observed_vs_simulated,
    plot_omori_kernel,
    plot_trigger_graph,
    save_figure,
)

__all__ = [
    "plot_background_intensity",
    "plot_catalog_map",
    "plot_declustered_map",
    "plot_likelihood_convergence",
    "plot_magnitude_frequency",
    "plot_observed_vs_simulated",
    "plot_omori_kernel",
    "plot_trigger_graph",
    "save_figure",
    "interactive_catalog_map",
    "interactive_convergence",
    "interactive_trigger_graph",
    "save_interactive",
]
