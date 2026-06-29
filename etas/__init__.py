"""etas_toolkit -- a research-grade Python toolkit for ETAS earthquake forecasting.

The Epidemic-Type Aftershock Sequence (ETAS) model represents seismicity as a
marked space-time Hawkes process in which every earthquake raises the rate of
subsequent events. This package provides an end-to-end, scientifically faithful
implementation:

* :mod:`etas.io`            -- authentic catalogue download (USGS/FDSN), caching,
  the :class:`~etas.io.catalog.Catalog` container and preprocessing.
* :mod:`etas.kernels`       -- normalised triggering kernels (Omori temporal,
  power-law spatial, productivity) and the Gutenberg-Richter magnitude law.
* :mod:`etas.background`    -- weighted-KDE background-rate estimation with
  cross-validated bandwidth selection.
* :mod:`etas.calibration`  -- the EM (Veen-Schoenberg) parameter estimator with
  multi-restart optimisation and the exact observed-data log-likelihood.
* :mod:`etas.declustering` -- stochastic declustering and the ``rho_ij``
  triggering matrix.
* :mod:`etas.genealogy`    -- the probabilistic trigger graph and its statistics.
* :mod:`etas.simulation`   -- exact branching-process forward simulation.
* :mod:`etas.validation`   -- kernel-normalisation, probability-conservation and
  residual diagnostics.
* :mod:`etas.visualization`-- publication-quality static and interactive figures.
* :mod:`etas.config`       -- a single typed, serialisable run configuration.

The only synthetic catalogues produced anywhere in the toolkit come from the
forward-simulation module; all empirical analyses use real catalogues retrieved
from official seismological web services.
"""

from __future__ import annotations

__version__ = "0.1.0"

from etas.background.kde import (
    BackgroundField,
    KDEBackground,
    cross_validate_bandwidth,
    estimate_background_field,
    nearest_neighbour_bandwidths,
    select_bandwidth,
)
from etas.calibration.em import CalibrationResult, ETASCalibrator
from etas.config.config import (
    CalibrationConfig,
    CatalogConfig,
    ETASConfig,
    OutputConfig,
    SimulationConfig,
    load_config,
    parameters_from_config,
)
from etas.declustering.decluster import (
    DeclusteringResult,
    decluster,
    stochastic_decluster,
)
from etas.genealogy.genealogy import (
    GenealogyGraph,
    build_genealogy,
    compute_genealogy,
    genealogy_statistics,
)
from etas.io.catalog import Catalog
from etas.io.download import download_catalog, query_region, query_usgs
from etas.io.preprocess import preprocess_catalog
from etas.model.parameters import ETASParameters, ParameterBounds
from etas.model.completeness import (
    McEstimate,
    estimate_mc,
    validate_mc,
)
from etas.simulation.simulate import (
    SimulatedCatalog,
    simulate_catalog,
    simulate_from_result,
)
from etas.utils.logging import get_logger, set_up_logging
from etas.validation.validate import ValidationReport, validate_model

__all__ = [
    "__version__",
    # io
    "Catalog",
    "download_catalog",
    "query_usgs",
    "query_region",
    "preprocess_catalog",
    # model & kernels
    "ETASParameters",
    "estimate_mc",
    "validate_mc",
    "McEstimate",
    "ParameterBounds",
    "BackgroundField",
    "KDEBackground",
    "estimate_background_field",
    "cross_validate_bandwidth",
    "select_bandwidth",
    "nearest_neighbour_bandwidths",
    # calibration
    "ETASCalibrator",
    "CalibrationResult",
    # declustering & genealogy
    "decluster",
    "stochastic_decluster",
    "DeclusteringResult",
    "build_genealogy",
    "compute_genealogy",
    "genealogy_statistics",
    "GenealogyGraph",
    # simulation
    "simulate_catalog",
    "simulate_from_result",
    "SimulatedCatalog",
    # validation
    "validate_model",
    "ValidationReport",
    # config & logging
    "ETASConfig",
    "CatalogConfig",
    "CalibrationConfig",
    "SimulationConfig",
    "OutputConfig",
    "load_config",
    "parameters_from_config",
    "set_up_logging",
    "get_logger",
]
