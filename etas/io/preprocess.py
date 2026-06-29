"""Catalogue preprocessing: completeness, ordering, de-duplication.

These steps put a raw downloaded catalogue into the canonical form assumed by
the calibration: events at or above the completeness magnitude, strictly time
ordered, with duplicate detections removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etas.io.catalog import Catalog
from etas.utils.logging import get_logger

__all__ = ["preprocess_catalog"]

logger = get_logger(__name__)


def preprocess_catalog(
    catalog: Catalog,
    completeness_magnitude: float,
    dedupe_seconds: float = 1.0,
    dedupe_km: float = 1.0,
) -> Catalog:
    """Apply completeness filtering and duplicate removal.

    Args:
        catalog: Raw input catalogue.
        completeness_magnitude: Events below ``m_c`` are dropped.
        dedupe_seconds: Two events within this time separation *and*
            ``dedupe_km`` are treated as duplicates.
        dedupe_km: Spatial separation (km) for the duplicate test.

    Returns:
        A cleaned :class:`~etas.io.catalog.Catalog`.
    """
    from etas.utils.distances import haversine

    df = catalog.events.copy()
    n0 = len(df)
    df = df[df["magnitude"] >= completeness_magnitude - 1e-12].copy()
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Duplicate detection: consecutive events very close in time and space.
    if len(df) > 1:
        dt_s = df["time"].diff().dt.total_seconds().to_numpy()
        dist = haversine(
            df["latitude"].to_numpy()[1:], df["longitude"].to_numpy()[1:],
            df["latitude"].to_numpy()[:-1], df["longitude"].to_numpy()[:-1],
        )
        is_dup = np.zeros(len(df), dtype=bool)
        close = (dt_s[1:] <= dedupe_seconds) & (dist <= dedupe_km)
        is_dup[1:] = close
        df = df[~is_dup].reset_index(drop=True)

    logger.info(
        "Preprocess: %d -> %d events (m_c=%.2f).",
        n0, len(df), completeness_magnitude,
    )
    return Catalog.from_dataframe(
        df.drop(columns=["days"], errors="ignore"), catalog.reference_time
    )
