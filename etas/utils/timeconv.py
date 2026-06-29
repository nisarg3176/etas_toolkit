"""Conversions between absolute timestamps and decimal elapsed days.

ETAS works in continuous time. Internally the toolkit represents event times as
decimal *days elapsed since a reference epoch* (typically the catalogue start),
which keeps the Omori kernel numerically well-scaled.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = ["to_decimal_days", "days_to_timedelta"]


def to_decimal_days(
    times: pd.Series | pd.DatetimeIndex,
    reference: pd.Timestamp | dt.datetime,
) -> NDArray[np.float64]:
    """Convert timestamps to decimal days elapsed since ``reference``.

    Args:
        times: Timestamps (``pandas`` datetime-like).
        reference: Reference epoch; the returned value is ``0`` at this instant.

    Returns:
        Array of decimal days (float64), possibly negative for times before the
        reference.
    """
    times = pd.to_datetime(times)
    reference = pd.Timestamp(reference)
    delta = times - reference
    return np.asarray(delta / pd.Timedelta(days=1), dtype=np.float64)


def days_to_timedelta(days: float) -> pd.Timedelta:
    """Convert a decimal number of days to a ``pandas.Timedelta``.

    Args:
        days: Decimal days.

    Returns:
        Equivalent :class:`pandas.Timedelta`.
    """
    return pd.Timedelta(days=float(days))
