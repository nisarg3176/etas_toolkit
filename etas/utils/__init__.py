"""Shared utilities: geometry, time handling, projection, logging.

* :mod:`etas.utils.distances`  -- haversine / pairwise great-circle distances
* :mod:`etas.utils.transforms` -- local equal-area projection helpers
* :mod:`etas.utils.timeconv`   -- datetime <-> decimal-day conversions
* :mod:`etas.utils.logging`    -- consistent ``rich``-aware logging setup
"""

from etas.utils.distances import (
    haversine,
    pairwise_distances_km,
    pairwise_squared_distances_km,
)
from etas.utils.logging import get_logger, set_up_logging
from etas.utils.timeconv import days_to_timedelta, to_decimal_days
from etas.utils.transforms import LocalProjection

__all__ = [
    "haversine",
    "pairwise_distances_km",
    "pairwise_squared_distances_km",
    "LocalProjection",
    "to_decimal_days",
    "days_to_timedelta",
    "get_logger",
    "set_up_logging",
]
