"""Typed configuration dataclasses for end-to-end ETAS runs.

A single :class:`ETASConfig` captures the spatial region, time interval,
completeness, EM settings, simulation settings and output options, so that an
entire calibration + declustering + simulation workflow is reproducible from one
file.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "CatalogConfig",
    "CalibrationConfig",
    "SimulationConfig",
    "OutputConfig",
    "ETASConfig",
    "load_config",
]


@dataclass
class CatalogConfig:
    """Spatio-temporal-magnitude selection for the input catalogue.

    Attributes:
        source: Catalogue provider, ``"usgs"`` or ``"fdsn"``.
        starttime: ISO date string, inclusive lower time bound.
        endtime: ISO date string, exclusive upper time bound.
        min_latitude: Southern bound (degrees).
        max_latitude: Northern bound (degrees).
        min_longitude: Western bound (degrees).
        max_longitude: Eastern bound (degrees).
        min_magnitude: Lower magnitude bound requested from the provider.
        max_magnitude: Optional upper magnitude bound.
        completeness_magnitude: Completeness magnitude ``m_c`` for fitting;
            ``None`` (the default) estimates it automatically from each
            catalogue. Spatial/temporal bounds default to the whole globe so an
            under-specified config is never silently region-specific.
        delta_m: Magnitude bin width (``0`` for continuous magnitudes).
        fdsn_base_url: Base FDSN event URL when ``source == "fdsn"``.
    """

    source: str = "usgs"
    starttime: str = "1990-01-01"
    endtime: str = "2020-01-01"
    min_latitude: float = -90.0
    max_latitude: float = 90.0
    min_longitude: float = -180.0
    max_longitude: float = 180.0
    min_magnitude: float = 3.0
    max_magnitude: float | None = None
    completeness_magnitude: float | None = None
    delta_m: float = 0.1
    fdsn_base_url: str = "http://eida.ethz.ch/fdsnws/event/1/query"


@dataclass
class CalibrationConfig:
    """Expectation-Maximisation calibration settings.

    Attributes:
        max_iterations: Maximum number of EM iterations.
        tolerance: Convergence tolerance on the relative parameter change.
        n_restarts: Number of random restarts (non-convex likelihood).
        m_ref: Reference magnitude for productivity / spatial scaling; if
            ``None`` the completeness magnitude is used.
        kde_bandwidth_km: Fixed background KDE bandwidth (km); if ``None`` the
            bandwidth is chosen by cross-validation.
        kde_cv_bandwidths_km: Candidate bandwidths (km) for cross-validation.
        estimate_b_value: Whether to estimate ``b`` from the data.
        b_value_method: ``"tinti"`` or ``"b_positive"``.
        seed: Random seed for restart reproducibility.
        max_time_days: Temporal cutoff for trigger pairs (days). Defaults to
            ``500``; pairs older than this contribute negligible Omori weight,
            so cutting them keeps calibration tractable on real catalogues with
            no meaningful change to the fit. Set to ``null`` to use all causal
            pairs (exact, but can be very slow on large catalogues).
        max_distance_km: Spatial cutoff for trigger pairs (km). Defaults to
            ``120``; set to ``null`` to use all pairs.
    """

    max_iterations: int = 100
    tolerance: float = 1e-4
    n_restarts: int = 5
    m_ref: float | None = None
    kde_bandwidth_km: float | None = None
    kde_cv_bandwidths_km: list[float] = field(
        default_factory=lambda: [2.0, 5.0, 10.0, 20.0, 40.0]
    )
    estimate_b_value: bool = True
    b_value_method: str = "tinti"
    seed: int = 42
    max_time_days: float | None = 500.0
    max_distance_km: float | None = 120.0


@dataclass
class SimulationConfig:
    """Forward-simulation settings.

    Attributes:
        duration_days: Length of the simulated time window (days).
        seed: Random seed.
        max_generations: Safety cap on branching generations.
        m_max: Optional truncation magnitude for simulated marks.
    """

    duration_days: float = 365.0
    seed: int = 0
    max_generations: int = 100
    m_max: float | None = None


@dataclass
class OutputConfig:
    """Where and in which formats to write outputs.

    Attributes:
        output_dir: Root output directory.
        cache_dir: Directory for cached downloaded catalogues.
        save_formats: Catalogue export formats (subset of
            ``{"csv", "parquet", "json", "npz"}``).
        figure_formats: Figure export formats (subset of
            ``{"png", "svg", "pdf", "html"}``).
        dpi: Raster figure resolution.
    """

    output_dir: str = "output"
    cache_dir: str = "data/cache"
    save_formats: list[str] = field(default_factory=lambda: ["csv", "parquet"])
    figure_formats: list[str] = field(default_factory=lambda: ["png"])
    dpi: int = 150


@dataclass
class ETASConfig:
    """Top-level configuration aggregating all sub-configs.

    Attributes:
        catalog: Catalogue selection config.
        calibration: EM calibration config.
        simulation: Forward-simulation config.
        output: Output config.
        log_level: Logging level name.
    """

    catalog: CatalogConfig = field(default_factory=CatalogConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    log_level: str = "INFO"

    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested ``dict`` representation."""
        return dataclasses.asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        """Write the configuration to a YAML file.

        Args:
            path: Destination path.
        """
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    def to_json(self, path: str | Path) -> None:
        """Write the configuration to a JSON file.

        Args:
            path: Destination path.
        """
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ETASConfig":
        """Build an :class:`ETASConfig` from a nested ``dict``.

        Args:
            data: Mapping with optional ``catalog``/``calibration``/
                ``simulation``/``output`` sub-mappings.

        Returns:
            A fully-populated :class:`ETASConfig`.
        """
        return cls(
            catalog=CatalogConfig(**data.get("catalog", {})),
            calibration=CalibrationConfig(**data.get("calibration", {})),
            simulation=SimulationConfig(**data.get("simulation", {})),
            output=OutputConfig(**data.get("output", {})),
            log_level=data.get("log_level", "INFO"),
        )


def load_config(path: str | Path) -> ETASConfig:
    """Load an :class:`ETASConfig` from a YAML or JSON file.

    Args:
        path: Path to a ``.yaml``/``.yml`` or ``.json`` file.

    Returns:
        The parsed configuration.

    Raises:
        ValueError: If the file extension is unsupported.
    """
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    elif path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        raise ValueError(f"Unsupported config extension: {path.suffix}")
    return ETASConfig.from_dict(data or {})


def parameters_from_config(config) -> "ETASParameters":
    """Build :class:`~etas.model.parameters.ETASParameters` from a config mapping.

    Accepts a dict (or a path to a JSON/YAML file) of parameter values using
    either canonical keys (``mu, k, alpha, c, p, d, gamma, q, b_value, m_ref``)
    or the sibling-port / MATLAB aliases (``A`` -> ``k``, ``D`` -> ``d``,
    ``Mc`` -> ``m_ref``, ``beta`` -> ``b_value`` via ``b = beta / ln 10``).

    Args:
        config: A mapping of parameter values, or a path to a JSON/YAML file.

    Returns:
        An :class:`ETASParameters` instance.
    """
    import json
    import math

    from etas.model.parameters import ETASParameters

    if isinstance(config, (str, Path)):
        text = Path(config).read_text()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            import yaml

            data = yaml.safe_load(text)
    else:
        data = dict(config)

    alias = {"A": "k", "D": "d", "Mc": "m_ref"}
    out: dict[str, float] = {}
    for key, value in data.items():
        out[alias.get(key, key)] = value
    if "beta" in out and "b_value" not in out:
        out["b_value"] = float(out.pop("beta")) / math.log(10.0)
    fields = {"mu", "k", "alpha", "c", "p", "d", "gamma", "q", "b_value", "m_ref"}
    out = {k: float(v) for k, v in out.items() if k in fields}
    return ETASParameters(**out)
