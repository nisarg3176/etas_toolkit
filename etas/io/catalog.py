"""The :class:`Catalog` container: a validated earthquake catalogue.

A catalogue is a time-ordered table of events with columns ``time``,
``latitude``, ``longitude``, ``magnitude`` and optional ``depth``. The container
adds a reference epoch and derived decimal-day times used throughout the
toolkit, plus convenient (de)serialisation to CSV, Parquet, JSON and NPZ.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from etas.utils.timeconv import to_decimal_days

__all__ = ["Catalog"]

REQUIRED_COLUMNS = ("time", "latitude", "longitude", "magnitude")


@dataclass
class Catalog:
    """A validated, time-ordered earthquake catalogue.

    Attributes:
        events: DataFrame with at least ``time`` (datetime), ``latitude``,
            ``longitude`` and ``magnitude`` columns, sorted by time. A
            ``days`` column (decimal days since :attr:`reference_time`) is added
            on construction.
        reference_time: Epoch for the ``days`` column (defaults to the first
            event time).
    """

    events: pd.DataFrame
    reference_time: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        missing = [c for c in REQUIRED_COLUMNS if c not in self.events.columns]
        if missing:
            raise ValueError(f"Catalog is missing required columns: {missing}")
        self.events = self.events.copy()
        self.events["time"] = pd.to_datetime(self.events["time"])
        self.events.sort_values("time", inplace=True)
        self.events.reset_index(drop=True, inplace=True)
        if self.reference_time is None:
            self.reference_time = pd.Timestamp(self.events["time"].iloc[0])
        else:
            self.reference_time = pd.Timestamp(self.reference_time)
        self.events["days"] = to_decimal_days(
            self.events["time"], self.reference_time
        )

    # -- properties -------------------------------------------------------
    def __len__(self) -> int:
        """Number of events in the catalogue."""
        return len(self.events)

    @property
    def magnitudes(self) -> NDArray[np.float64]:
        """Event magnitudes as a float array."""
        return self.events["magnitude"].to_numpy(dtype=np.float64)

    @property
    def latitudes(self) -> NDArray[np.float64]:
        """Event latitudes (degrees)."""
        return self.events["latitude"].to_numpy(dtype=np.float64)

    @property
    def longitudes(self) -> NDArray[np.float64]:
        """Event longitudes (degrees)."""
        return self.events["longitude"].to_numpy(dtype=np.float64)

    @property
    def days(self) -> NDArray[np.float64]:
        """Event times as decimal days since :attr:`reference_time`."""
        return self.events["days"].to_numpy(dtype=np.float64)

    @property
    def duration_days(self) -> float:
        """Span of the catalogue in days (last minus first event)."""
        return float(self.days[-1] - self.days[0])

    @property
    def bounds(self) -> dict[str, float]:
        """Spatial bounding box as a dict of min/max lon/lat."""
        return {
            "min_longitude": float(self.longitudes.min()),
            "max_longitude": float(self.longitudes.max()),
            "min_latitude": float(self.latitudes.min()),
            "max_latitude": float(self.latitudes.max()),
        }

    # -- selection --------------------------------------------------------
    def filter_magnitude(self, m_c: float) -> "Catalog":
        """Return a new catalogue with events of magnitude ``>= m_c``.

        Args:
            m_c: Lower magnitude threshold.

        Returns:
            A new :class:`Catalog` sharing the same reference epoch.
        """
        sub = self.events[self.events["magnitude"] >= m_c - 1e-12]
        return Catalog(sub.drop(columns=["days"]), self.reference_time)

    # -- IO ---------------------------------------------------------------

    @classmethod
    def from_numpy(
        cls,
        array: NDArray[np.float64],
        columns: tuple[str, ...] | None = None,
        reference_time: "pd.Timestamp | None" = None,
    ) -> "Catalog":
        """Build a catalogue from a numeric array.

        Args:
            array: 2-D array; columns default to
                ``(time_days, latitude, longitude, magnitude)`` where the time
                column is decimal days since ``reference_time``.
            columns: Optional column names overriding the default order.
            reference_time: Epoch for a decimal-day time column.

        Returns:
            A new :class:`Catalog`.
        """
        array = np.asarray(array, dtype=np.float64)
        cols = columns or ("time", "latitude", "longitude", "magnitude")
        df = pd.DataFrame(array, columns=list(cols))
        ref = pd.Timestamp("1970-01-01") if reference_time is None else pd.Timestamp(
            reference_time
        )
        if np.issubdtype(df["time"].dtype, np.number):
            df["time"] = ref + pd.to_timedelta(df["time"].to_numpy(), unit="D")
        return cls(df, reference_time=ref)

    def as_matlab_table(self) -> pd.DataFrame:
        """Return a MATLAB-style table (columns ``t``, ``lat``, ``lon``, ``mag``).

        Mirrors the column names used by the ``ETASanisotropic`` reference so
        catalogues round-trip cleanly when comparing against MATLAB output.
        """
        return pd.DataFrame(
            {
                "t": self.days,
                "lat": self.latitudes,
                "lon": self.longitudes,
                "mag": self.magnitudes,
            }
        )

    def filter_bbox(
        self, min_lon: float, max_lon: float, min_lat: float, max_lat: float
    ) -> "Catalog":
        """Return a copy restricted to a lon/lat bounding box."""
        e = self.events
        keep = (
            (e["longitude"] >= min_lon)
            & (e["longitude"] <= max_lon)
            & (e["latitude"] >= min_lat)
            & (e["latitude"] <= max_lat)
        )
        return Catalog(e[keep].copy(), reference_time=self.reference_time)

    @classmethod
    def from_pandas(
        cls, df, reference_time=None
    ) -> "Catalog":
        """Alias of :meth:`from_dataframe` (friend-port API naming)."""
        return cls.from_dataframe(df, reference_time=reference_time)

    @classmethod
    def from_dataframe(
        cls, df: pd.DataFrame, reference_time: pd.Timestamp | None = None
    ) -> "Catalog":
        """Build a catalogue from a raw DataFrame.

        Args:
            df: DataFrame with the required columns.
            reference_time: Optional reference epoch.

        Returns:
            A new :class:`Catalog`.
        """
        return cls(df, reference_time)

    @classmethod
    def from_csv(cls, path: str | Path) -> "Catalog":
        """Load a catalogue from CSV.

        Args:
            path: CSV path with a ``time`` column parseable as datetime.

        Returns:
            A new :class:`Catalog`.
        """
        df = pd.read_csv(path, parse_dates=["time"])
        return cls(df)

    @classmethod
    def from_parquet(cls, path: str | Path) -> "Catalog":
        """Load a catalogue from a Parquet file.

        Args:
            path: Parquet path.

        Returns:
            A new :class:`Catalog`.
        """
        return cls(pd.read_parquet(path))

    def to_csv(self, path: str | Path) -> None:
        """Write the catalogue to CSV.

        Args:
            path: Destination path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.events.to_csv(path, index=False)

    def to_parquet(self, path: str | Path) -> None:
        """Write the catalogue to Parquet.

        Args:
            path: Destination path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.events.to_parquet(path, index=False)

    def to_npz(self, path: str | Path) -> None:
        """Write core arrays to a compressed ``.npz`` file.

        Args:
            path: Destination path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            days=self.days,
            latitude=self.latitudes,
            longitude=self.longitudes,
            magnitude=self.magnitudes,
        )

    def head(self, n: int = 5) -> pd.DataFrame:
        """Return the first ``n`` events (for quick inspection)."""
        return self.events.head(n)
