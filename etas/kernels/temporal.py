"""Temporal triggering kernel: the modified Omori-Utsu law.

The probability density of the *waiting time* between a source event and one of
its direct offspring is the normalised modified Omori-Utsu law:

.. math::

    g(t) = \\frac{(p - 1)\\, c^{\\,p-1}}{(t + c)^{p}}, \\qquad t \\ge 0,\\ p > 1.

This density integrates to one over :math:`t \\in [0, \\infty)`, so the
amplitude of the triggering term is carried entirely by the magnitude
productivity :func:`etas.kernels.productivity.productivity`. The cumulative
distribution (needed for likelihood window corrections and for inverse-transform
simulation) is

.. math::

    G(t) = 1 - \\Big(\\frac{c}{t + c}\\Big)^{p-1}.

References
----------
Utsu, T., Ogata, Y., & Matsu'ura, R. S. (1995). The centenary of the Omori
formula for a decay law of aftershock activity. *J. Phys. Earth*, 43, 1-33.
Ogata, Y. (1988). *JASA*, 83(401), 9-27.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["omori_kernel", "omori_integral", "simulate_omori_times"]


def omori_kernel(
    time_delta: ArrayLike,
    c: float,
    p: float,
) -> NDArray[np.float64]:
    """Normalised modified Omori-Utsu temporal density ``g(t)``.

    Args:
        time_delta: Elapsed time ``t = t_target - t_source`` in days
            (must be ``>= 0``).
        c: Omori time offset ``c`` in days (``> 0``); regularises the ``t -> 0``
            singularity.
        p: Omori decay exponent ``p`` (``> 1`` for an integrable, normalisable
            density).

    Returns:
        Density values ``g(t)`` with the same shape as ``time_delta``. Negative
        ``time_delta`` (acausal) yields ``0``.

    Raises:
        ValueError: If ``c <= 0`` or ``p <= 1``.
    """
    if c <= 0.0:
        raise ValueError(f"Omori c must be > 0, got {c}.")
    if p <= 1.0:
        raise ValueError(f"Omori p must be > 1 for a normalisable kernel, got {p}.")
    time_delta = np.asarray(time_delta, dtype=np.float64)
    norm = (p - 1.0) * np.power(c, p - 1.0)
    safe = np.where(time_delta >= 0.0, time_delta, 0.0)
    density = norm / np.power(safe + c, p)
    return np.where(time_delta >= 0.0, density, 0.0)


def omori_integral(
    t_start: ArrayLike,
    t_end: ArrayLike,
    c: float,
    p: float,
) -> NDArray[np.float64]:
    """Fraction of offspring expected in the window ``[t_start, t_end]``.

    Computes ``G(t_end) - G(t_start)`` where ``G`` is the Omori CDF. This is the
    temporal window correction needed by the ETAS log-likelihood: it accounts
    for offspring that fall outside the observation window.

    Args:
        t_start: Lower elapsed-time bound(s) in days (``>= 0``).
        t_end: Upper elapsed-time bound(s) in days (``>= t_start``).
        c: Omori offset ``c`` (days, ``> 0``).
        p: Omori exponent ``p`` (``> 1``).

    Returns:
        Array of expected offspring fractions in ``[0, 1]``.
    """
    if c <= 0.0:
        raise ValueError(f"Omori c must be > 0, got {c}.")
    if p <= 1.0:
        raise ValueError(f"Omori p must be > 1, got {p}.")
    t_start = np.maximum(np.asarray(t_start, dtype=np.float64), 0.0)
    t_end = np.maximum(np.asarray(t_end, dtype=np.float64), 0.0)

    def cdf(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return 1.0 - np.power(c / (t + c), p - 1.0)

    return cdf(t_end) - cdf(t_start)


def simulate_omori_times(
    c: float,
    p: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Draw offspring waiting times by inverse-transform sampling of ``g(t)``.

    Inverting ``G(t) = u`` gives ``t = c * ((1 - u)^{-1/(p-1)} - 1)``.

    Args:
        c: Omori offset ``c`` (days, ``> 0``).
        p: Omori exponent ``p`` (``> 1``).
        size: Number of waiting times to draw.
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        Array of ``size`` non-negative waiting times in days.
    """
    if rng is None:
        rng = np.random.default_rng()
    u = rng.uniform(0.0, 1.0, size=size)
    return c * (np.power(1.0 - u, -1.0 / (p - 1.0)) - 1.0)


def tapered_omori_kernel(
    time_delta: ArrayLike,
    c: float,
    p: float,
    tau: float,
) -> NDArray[np.float64]:
    """Modified Omori kernel with an exponential taper at long lag ``tau``.

    ``g(t) = N * (t + c)^{-p} * exp(-t / tau)`` (unnormalised constant ``N``
    folded into the productivity). The taper suppresses the heavy power-law tail
    beyond ``tau`` days, used for sequences with a finite aftershock duration.

    Args:
        time_delta: Elapsed time ``t`` (days, ``>= 0``).
        c: Omori offset ``c`` (days, ``> 0``).
        p: Omori exponent ``p``.
        tau: Taper time-scale (days, ``> 0``).

    Returns:
        Kernel values; ``0`` for negative ``time_delta``.

    Raises:
        ValueError: If ``c <= 0`` or ``tau <= 0``.
    """
    if c <= 0.0:
        raise ValueError(f"Omori c must be > 0, got {c}.")
    if tau <= 0.0:
        raise ValueError(f"Taper tau must be > 0, got {tau}.")
    time_delta = np.asarray(time_delta, dtype=np.float64)
    safe = np.where(time_delta >= 0.0, time_delta, 0.0)
    val = np.power(safe + c, -p) * np.exp(-safe / tau)
    return np.where(time_delta >= 0.0, val, 0.0)


__all__.append("tapered_omori_kernel")
