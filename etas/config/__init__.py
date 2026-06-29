"""Configuration objects and (de)serialisation.

The toolkit is driven by a single typed :class:`~etas.config.config.ETASConfig`
dataclass that can be loaded from / dumped to YAML or JSON. This keeps every
run fully specified and reproducible.
"""

from etas.config.config import (
    CalibrationConfig,
    CatalogConfig,
    ETASConfig,
    OutputConfig,
    SimulationConfig,
    load_config, parameters_from_config,
)

__all__ = [
    "ETASConfig",
    "CatalogConfig",
    "CalibrationConfig",
    "SimulationConfig",
    "OutputConfig",
    "load_config",
]
