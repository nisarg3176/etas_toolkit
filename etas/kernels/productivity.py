"""Magnitude productivity term of the ETAS model.

The productivity term gives the *expected number of direct offspring* of a
source event of magnitude ``m`` and is the multiplicative amplitude that scales
the (normalised) space-time triggering density.

.. math::

    \\kappa(m) = K \\, \\exp\\!\\big(\\alpha\\,(m - m_{\\mathrm{ref}})\\big)

Because the temporal kernel :func:`etas.kernels.temporal.omori_kernel` and the
spatial kernel :func:`etas.kernels.spatial.spatial_kernel` are each normalised
to unit integral, :math:`\\kappa(m)` *is* the branching productivity: the
expected count of first-generation aftershocks triggered by the source.

References
----------
Ogata, Y. (1988). *JASA*, 83(401), 9-27.
Veen, A., & Schoenberg, F. P. (2008). *JASA*, 103(482), 614-624.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["productivity", "productivity_grad_params"]


def productivity(
    magnitude: ArrayLike,
    k: float,
    alpha: float,
    m_ref: float,
) -> NDArray[np.float64]:
    """Expected number of direct aftershocks of a source event.

    Args:
        magnitude: Source magnitude(s) ``m_i``.
        k: Productivity scale ``K`` (expected offspring of an ``m = m_ref``
            event), strictly positive.
        alpha: Magnitude-scaling exponent ``alpha`` (``>= 0`` physically; larger
            ``alpha`` means big events dominate triggering).
        m_ref: Reference magnitude ``m_ref``; in calibration this is the
            completeness magnitude ``m_c`` of the catalogue.

    Returns:
        Array of expected direct-offspring counts, same shape as ``magnitude``.

    Notes:
        ``kappa(m) = K * exp(alpha * (m - m_ref))``. This is the Ogata (1988)
        productivity law; the exponential form is sometimes written with the
        Gutenberg-Richter ``b``-value to enforce a finite branching ratio
        (requires ``alpha < beta``).
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    return k * np.exp(alpha * (magnitude - m_ref))


def productivity_grad_params(
    magnitude: ArrayLike,
    k: float,
    alpha: float,
    m_ref: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Analytic gradient of :func:`productivity` w.r.t. ``K`` and ``alpha``.

    Args:
        magnitude: Source magnitude(s).
        k: Productivity scale ``K``.
        alpha: Magnitude-scaling exponent.
        m_ref: Reference magnitude.

    Returns:
        Tuple ``(d_kappa_dK, d_kappa_dalpha)`` of arrays shaped like
        ``magnitude``.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    dm = magnitude - m_ref
    exp_term = np.exp(alpha * dm)
    d_dk = exp_term
    d_dalpha = k * dm * exp_term
    return d_dk, d_dalpha
