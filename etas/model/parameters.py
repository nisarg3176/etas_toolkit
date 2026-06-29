"""The :class:`ETASParameters` container and its (de)serialisation.

Holds the eight ETAS parameters plus the metadata needed to interpret them:

============  =====================================================
Symbol        Meaning
============  =====================================================
``mu``        Background rate (events per day per unit area*)
``k``         Productivity scale ``K`` (expected offspring at m_ref)
``alpha``     Productivity magnitude exponent
``c``         Omori time offset (days)
``p``         Omori decay exponent
``d``         Spatial base scale ``D`` (km^2)
``gamma``     Spatial magnitude scaling
``q``         Spatial power-law exponent
``b_value``   Gutenberg-Richter b-value
``m_ref``     Reference magnitude (usually m_c)
============  =====================================================

\\*When a spatial background field ``mu(x, y)`` is used, ``mu`` is the global
multiplier and the normalised field is stored separately by the calibration.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

__all__ = ["ETASParameters"]

#: Canonical free-parameter order used by the optimiser.
PARAM_ORDER = ("mu", "k", "alpha", "c", "p", "d", "gamma", "q")


@dataclass
class ETASParameters:
    """Container for a calibrated (or initial) set of ETAS parameters.

    Attributes:
        mu: Background rate multiplier (events/day; per unit area when a
            background field is attached).
        k: Productivity scale ``K``.
        alpha: Productivity magnitude exponent.
        c: Omori offset (days).
        p: Omori exponent.
        d: Spatial base scale (km^2).
        gamma: Spatial magnitude scaling.
        q: Spatial power-law exponent.
        b_value: Gutenberg-Richter ``b``-value (magnitude-distribution mark).
        m_ref: Reference magnitude for productivity / spatial scaling.
    """

    mu: float
    k: float
    alpha: float
    c: float
    p: float
    d: float
    gamma: float
    q: float
    b_value: float = 1.0
    m_ref: float = 0.0

    @property
    def A(self) -> float:
        """Alias for the productivity scale ``k`` (MATLAB/ETAS naming ``A``)."""
        return self.k

    @property
    def Mc(self) -> float:
        """Alias for the reference magnitude ``m_ref`` (completeness ``Mc``)."""
        return self.m_ref

    @property
    def beta(self) -> float:
        """GR ``beta`` parameter (``= b_value * ln 10``)."""
        return self.b_value * np.log(10.0)

    def to_array(self) -> np.ndarray:
        """Return the eight free parameters in :data:`PARAM_ORDER`."""
        return np.array([getattr(self, name) for name in PARAM_ORDER], dtype=np.float64)

    @classmethod
    def from_array(
        cls, theta: np.ndarray, b_value: float = 1.0, m_ref: float = 0.0
    ) -> "ETASParameters":
        """Construct from an array of the eight free parameters.

        Args:
            theta: Array in :data:`PARAM_ORDER`.
            b_value: Gutenberg-Richter ``b``-value.
            m_ref: Reference magnitude.

        Returns:
            A new :class:`ETASParameters`.
        """
        values = dict(zip(PARAM_ORDER, np.asarray(theta, dtype=np.float64)))
        return cls(b_value=b_value, m_ref=m_ref, **values)

    def branching_ratio(self, m_max: float | None = None) -> float:
        """Theoretical branching ratio ``n`` (mean offspring per event).

        For unbounded GR magnitudes with ``alpha < beta`` this is
        ``n = K * beta / (beta - alpha)``; for magnitudes truncated at
        ``m_max`` the finite correction is applied. ``n < 1`` indicates a
        subcritical (stationary) process.

        Args:
            m_max: Optional truncation magnitude.

        Returns:
            The branching ratio ``n``.
        """
        beta = self.beta
        if m_max is None:
            if self.alpha >= beta:
                return float("inf")
            return float(self.k * beta / (beta - self.alpha))
        dm = m_max - self.m_ref
        if abs(self.alpha - beta) < 1e-12:
            mag_int = beta * dm
        else:
            mag_int = beta * (np.exp((self.alpha - beta) * dm) - 1.0) / (
                self.alpha - beta
            )
        return float(self.k * mag_int)

    def to_dict(self) -> dict[str, float]:
        """Return a plain ``dict`` of all fields."""
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """Serialise the parameters to a JSON file.

        Args:
            path: Destination path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ETASParameters":
        """Load parameters from a JSON file.

        Args:
            path: Source path.

        Returns:
            A new :class:`ETASParameters`.
        """
        data = json.loads(Path(path).read_text())
        return cls(**data)

    def __str__(self) -> str:
        return (
            "ETASParameters("
            f"mu={self.mu:.4g}, K={self.k:.4g}, alpha={self.alpha:.4g}, "
            f"c={self.c:.4g}, p={self.p:.4g}, D={self.d:.4g}, "
            f"gamma={self.gamma:.4g}, q={self.q:.4g}, b={self.b_value:.4g})"
        )


@dataclass
class ParameterBounds:
    """Optimiser bounds for the eight free ETAS parameters.

    Each attribute is a ``(low, high)`` tuple. :meth:`as_list` returns them in
    :data:`PARAM_ORDER`, ready for ``scipy.optimize`` style optimisers.

    Attributes:
        mu: Bounds on the background-rate multiplier.
        k: Bounds on the productivity scale ``K``.
        alpha: Bounds on the productivity magnitude exponent.
        c: Bounds on the Omori offset ``c`` (days).
        p: Bounds on the Omori exponent ``p``.
        d: Bounds on the spatial base scale ``D`` (km^2).
        gamma: Bounds on the spatial magnitude scaling.
        q: Bounds on the spatial power-law exponent.
    """

    mu: tuple[float, float] = (1e-6, 1e3)
    k: tuple[float, float] = (1e-6, 1e2)
    alpha: tuple[float, float] = (0.0, 8.0)
    c: tuple[float, float] = (1e-5, 10.0)
    p: tuple[float, float] = (1.01, 4.0)
    d: tuple[float, float] = (1e-4, 1e3)
    gamma: tuple[float, float] = (0.0, 5.0)
    q: tuple[float, float] = (1.01, 4.0)

    @classmethod
    def default(cls) -> "ParameterBounds":
        """Return conservative default bounds covering common regional fits."""
        return cls()

    def as_list(self) -> list[tuple[float, float]]:
        """Return the bounds in :data:`PARAM_ORDER`."""
        return [getattr(self, name) for name in PARAM_ORDER]

    def clip(self, params: "ETASParameters") -> "ETASParameters":
        """Clip a parameter set into the bounds (returns a new instance)."""
        theta = params.to_array()
        for i, (lo, hi) in enumerate(self.as_list()):
            theta[i] = min(max(theta[i], lo), hi)
        return ETASParameters.from_array(
            theta, b_value=params.b_value, m_ref=params.m_ref
        )


__all__.append("ParameterBounds")
