"""Magnitude-frequency distribution: Gutenberg-Richter law and ``b``-value.

ETAS treats magnitudes as marks drawn independently from the Gutenberg-Richter
(GR) distribution, an exponential law above the completeness magnitude
``m_c``:

.. math::

    P(M \\ge m) = 10^{-b\\,(m - m_c)} = e^{-\\beta\\,(m - m_c)},
    \\qquad \\beta = b \\ln 10.

The ``b``-value (equivalently ``beta``) is estimated from the catalogue by
maximum likelihood. Two estimators are provided:

* Tinti & Mulargia (1987), the standard MLE for binned magnitudes;
* the b-positive estimator of van der Elst (2021), robust to short-term
  aftershock incompleteness (uses positive magnitude differences).

References
----------
Aki, K. (1965). Maximum likelihood estimate of b. *Bull. Earthq. Res. Inst.*,
43, 237-239.
Tinti, S., & Mulargia, F. (1987). Confidence intervals of b values.
*BSSA*, 77(6), 2125-2134.
van der Elst, N. J. (2021). b-positive. *JGR Solid Earth*, 126, e2020JB021027.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "estimate_beta_tinti",
    "estimate_beta_jalilian",
    "estimate_b_value",
    "estimate_beta_positive",
    "gutenberg_richter_pdf",
    "gutenberg_richter_survival",
    "simulate_magnitudes",
]

_LN10 = np.log(10.0)


def estimate_beta_tinti(
    magnitudes: ArrayLike,
    m_c: float,
    delta_m: float = 0.0,
) -> float:
    """Maximum-likelihood ``beta`` estimate (Tinti & Mulargia, 1987).

    Args:
        magnitudes: Observed magnitudes (only ``m >= m_c`` are used).
        m_c: Completeness magnitude ``m_c``.
        delta_m: Magnitude bin width (``0`` for continuous magnitudes). The
            binning correction shifts the effective reference by ``delta_m / 2``.

    Returns:
        The MLE of ``beta = b * ln(10)``.

    Raises:
        ValueError: If no magnitudes are at or above ``m_c``.
    """
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    above = magnitudes[magnitudes >= m_c - 1e-12]
    if above.size == 0:
        raise ValueError("No magnitudes at or above the completeness magnitude.")
    mean_excess = above.mean() - (m_c - delta_m / 2.0)
    if mean_excess <= 0.0:
        raise ValueError("Mean magnitude excess is non-positive; check m_c.")
    if delta_m <= 0.0:
        return 1.0 / mean_excess
    # Binned (Tinti & Mulargia) correction.
    return (1.0 / delta_m) * np.log(1.0 + delta_m / mean_excess)


def estimate_beta_positive(
    magnitudes: ArrayLike,
    delta_m: float = 0.1,
    d_mc: float = 0.0,
) -> float:
    """``b``-positive ``beta`` estimate (van der Elst, 2021).

    Uses only positive successive magnitude differences, which are unaffected by
    short-term aftershock incompleteness.

    Args:
        magnitudes: Magnitudes in time order.
        delta_m: Magnitude bin width.
        d_mc: Threshold on positive differences (default ``0``); only
            differences ``> d_mc`` are used.

    Returns:
        The b-positive estimate of ``beta``.

    Raises:
        ValueError: If there are too few positive differences.
    """
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    diffs = np.diff(magnitudes)
    positive = diffs[diffs > d_mc + 1e-12]
    if positive.size < 2:
        raise ValueError("Not enough positive magnitude differences for b-positive.")
    mean_excess = positive.mean() - (d_mc + delta_m / 2.0 if delta_m > 0 else d_mc)
    if mean_excess <= 0.0:
        raise ValueError("Non-positive mean difference; check delta_m / d_mc.")
    if delta_m <= 0.0:
        return 1.0 / mean_excess
    return (1.0 / delta_m) * np.log(1.0 + delta_m / mean_excess)



def estimate_beta_jalilian(
    magnitudes: ArrayLike,
    m_c: float,
) -> float:
    """MATLAB-reference ``beta`` estimate (Jalilian, 2019; ``estimate_beta.m``).

    The MATLAB ``ETASanisotropic`` toolkit uses the simple maximum-likelihood
    estimator ``beta = N / sum(m_i - m_c)`` over target events. This is the
    continuous-magnitude Aki/Utsu MLE and is the canonical estimator for
    regression against the MATLAB reference.

    Args:
        magnitudes: Target-event magnitudes (assumed all ``>= m_c``).
        m_c: Completeness magnitude.

    Returns:
        The MLE of ``beta = b * ln(10)``.

    Raises:
        ValueError: If the magnitude excess sum is non-positive.
    """
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    above = magnitudes[magnitudes >= m_c - 1e-12]
    excess = float(np.sum(above - m_c))
    if above.size == 0 or excess <= 0.0:
        raise ValueError("Non-positive magnitude excess; check m_c.")
    return above.size / excess


def estimate_b_value(
    magnitudes: ArrayLike,
    m_c: float,
    delta_m: float = 0.0,
    method: str = "tinti",
) -> float:
    """Estimate the Gutenberg-Richter ``b``-value.

    Args:
        magnitudes: Observed magnitudes.
        m_c: Completeness magnitude.
        delta_m: Magnitude bin width.
        method: ``"tinti"`` (default) or ``"b_positive"``.

    Returns:
        The ``b``-value (``= beta / ln 10``).

    Raises:
        ValueError: If ``method`` is unknown.
    """
    if method == "tinti":
        beta = estimate_beta_tinti(magnitudes, m_c, delta_m)
    elif method == "b_positive":
        beta = estimate_beta_positive(magnitudes, delta_m)
    elif method == "jalilian":
        beta = estimate_beta_jalilian(magnitudes, m_c)
    else:
        raise ValueError(f"Unknown b-value method {method!r}.")
    return beta / _LN10


def gutenberg_richter_pdf(
    magnitude: ArrayLike,
    beta: float,
    m_c: float,
) -> NDArray[np.float64]:
    """Probability density of the (exponential) GR magnitude distribution.

    Args:
        magnitude: Magnitude value(s) ``>= m_c``.
        beta: GR ``beta`` parameter.
        m_c: Completeness magnitude.

    Returns:
        Density values; ``0`` below ``m_c``.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    pdf = beta * np.exp(-beta * (magnitude - m_c))
    return np.where(magnitude >= m_c, pdf, 0.0)


def gutenberg_richter_survival(
    magnitude: ArrayLike,
    beta: float,
    m_c: float,
) -> NDArray[np.float64]:
    """Survival function ``P(M >= m)`` of the GR distribution.

    Args:
        magnitude: Magnitude value(s).
        beta: GR ``beta`` parameter.
        m_c: Completeness magnitude.

    Returns:
        Exceedance probabilities; clipped to ``1`` below ``m_c``.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    surv = np.exp(-beta * (magnitude - m_c))
    return np.where(magnitude >= m_c, surv, 1.0)


def simulate_magnitudes(
    size: int,
    beta: float,
    m_c: float,
    m_max: float | None = None,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Draw magnitudes from the (optionally truncated) GR distribution.

    Args:
        size: Number of magnitudes to draw.
        beta: GR ``beta`` parameter.
        m_c: Lower (completeness) magnitude.
        m_max: Optional upper truncation magnitude.
        rng: Optional NumPy random generator.

    Returns:
        Array of ``size`` magnitudes.
    """
    if rng is None:
        rng = np.random.default_rng()
    u = rng.uniform(0.0, 1.0, size=size)
    if m_max is None:
        return m_c - np.log(1.0 - u) / beta
    u_max = 1.0 - np.exp(-beta * (m_max - m_c))
    return m_c - np.log(1.0 - u * u_max) / beta
