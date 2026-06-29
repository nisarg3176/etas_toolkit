"""Spatial triggering kernel (isotropic and anisotropic, MATLAB-faithful).

The probability density of the *location offset* of a direct offspring relative
to its source is a normalised short-range power-law kernel. This consolidated
port adopts the functional form of the MATLAB reference
(``set_modelFunctions.m`` in ``ETASanisotropic``), whose isotropic inner term is

.. math::

    f_{\\mathrm{inn}}(r; m) = 1 + \\frac{2\\,L\\,r + \\pi r^{2}}{\\sigma(m)},
    \\qquad \\sigma(m) = D\\,\\exp\\!\\big(\\gamma\\,(m - m_{\\mathrm{ref}})\\big),

with rupture extent ``L`` (km). Setting ``L = 0`` recovers the pure isotropic
kernel used in the likelihood and simulation:

.. math::

    f(r; m) = \\frac{q-1}{\\sigma(m)}
              \\Big(1 + \\frac{\\pi r^{2}}{\\sigma(m)}\\Big)^{-q},
    \\qquad q > 1,

which integrates to one over the plane. The ``\\pi`` inside the bracket is the
MATLAB normalisation convention (it makes the plane integral exactly one without
an extra ``\\pi`` in the prefactor).

Deviation note (resolves SCOPE deviation 1): the magnitude scaling
``\\sigma(m) = D e^{\\gamma (m - m_c)}`` is present in the MATLAB reference
(Grimm et al., 2021/2022) and in Ogata (1998)/Zhuang (2002). Veen & Schoenberg
(2008) omit it; setting ``gamma = 0`` recovers their magnitude-independent
aftershock zone exactly.

References
----------
Ogata, Y. (1998). *Ann. Inst. Statist. Math.*, 50(2), 379-402.
Grimm, C., Kaeser, M., Hainzl, S., Pagani, M., & Kuechenhoff, H. (2021). *BSSA*.
Mizrahi, L., Nandan, S., & Wiemer, S. (2021). *SRL*, 92(4), 2333-2342.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "spatial_scale",
    "spatial_kernel",
    "anisotropic_spatial_kernel",
    "rupture_extent",
    "simulate_spatial_offsets",
    "simulate_anisotropic_offsets",
]


def spatial_scale(
    magnitude: ArrayLike,
    d: float,
    gamma: float,
    m_ref: float,
) -> NDArray[np.float64]:
    """Magnitude-dependent area scale ``sigma(m) = D exp(gamma (m - m_ref))``.

    Args:
        magnitude: Source magnitude(s).
        d: Base scale ``D`` (km^2, ``> 0``).
        gamma: Rupture-area magnitude scaling ``gamma`` (``>= 0``;
            ``gamma = 0`` gives a magnitude-independent kernel).
        m_ref: Reference magnitude.

    Returns:
        Array of length scales (km^2), shaped like ``magnitude``.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    return d * np.exp(gamma * (magnitude - m_ref))


def rupture_extent(magnitude: ArrayLike, minimum: float = 1e-6) -> NDArray[np.float64]:
    """Half rupture length ``L`` (km) from magnitude via a Wells-Coppersmith-type
    scaling ``L = 0.5 * 10^{0.5 m - 1.8}`` (clipped below by ``minimum``).

    Used only by the anisotropic kernel; the isotropic limit takes ``L = 0``.

    Args:
        magnitude: Source magnitude(s).
        minimum: Lower clip on the returned length.

    Returns:
        Rupture half-length (km), shaped like ``magnitude``.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    length = 0.5 * np.power(10.0, 0.5 * magnitude - 1.8)
    return np.maximum(length, minimum)


def spatial_kernel(
    distance: ArrayLike,
    magnitude: ArrayLike,
    d: float,
    gamma: float,
    q: float,
    m_ref: float,
    rupture_half_length: ArrayLike | float = 0.0,
) -> NDArray[np.float64]:
    """Normalised isotropic spatial triggering density ``f(r; m)`` (per km^2).

    Implements the MATLAB ``ETASanisotropic`` isotropic form. With
    ``rupture_half_length = 0`` (the default, used by the likelihood) this is

    ``f(r; m) = (q-1)/sigma * (1 + pi r^2 / sigma)^(-q)``,

    which integrates to one over the plane.

    Args:
        distance: Epicentral distance ``r`` (km).
        magnitude: Source magnitude(s) ``m``.
        d: Base scale ``D`` (km^2, ``> 0``).
        gamma: Rupture-area magnitude scaling.
        q: Power-law decay exponent (``> 1`` for normalisability).
        m_ref: Reference magnitude.
        rupture_half_length: Optional rupture half-length ``L`` (km) added to the
            inner term (MATLAB ``2 L r`` cross-term). Defaults to ``0``.

    Returns:
        Density values (km^-2), broadcast over ``distance`` and ``magnitude``.

    Raises:
        ValueError: If ``d <= 0`` or ``q <= 1``.
    """
    if d <= 0.0:
        raise ValueError(f"Spatial D must be > 0, got {d}.")
    if q <= 1.0:
        raise ValueError(f"Spatial q must be > 1 for normalisability, got {q}.")
    distance = np.asarray(distance, dtype=np.float64)
    sigma = spatial_scale(magnitude, d, gamma, m_ref)
    inner = 1.0 + (2.0 * np.asarray(rupture_half_length) * distance
                   + np.pi * distance**2) / sigma
    return (q - 1.0) / sigma * np.power(inner, -q)


def anisotropic_spatial_kernel(
    dx: ArrayLike,
    dy: ArrayLike,
    magnitude: ArrayLike,
    d: float,
    gamma: float,
    q: float,
    m_ref: float,
    strike_rad: ArrayLike | float = 0.0,
    aspect: float = 2.0,
) -> NDArray[np.float64]:
    """Anisotropic spatial kernel elongated along the rupture strike.

    The offset ``(dx, dy)`` is rotated into a strike-aligned frame and the
    along-strike coordinate is compressed by ``aspect`` (>= 1), producing an
    elliptical aftershock cloud (Grimm et al., 2021). The same power-law radial
    profile as :func:`spatial_kernel` is then applied to the effective distance.

    Args:
        dx: East offset target-minus-source (km).
        dy: North offset target-minus-source (km).
        magnitude: Source magnitude(s).
        d: Base scale ``D`` (km^2).
        gamma: Rupture-area magnitude scaling.
        q: Power-law exponent (``> 1``).
        m_ref: Reference magnitude.
        strike_rad: Strike azimuth (radians, clockwise from north) per source.
        aspect: Elongation ratio along strike (``>= 1``; ``1`` is isotropic).

    Returns:
        Density values (km^-2), broadcast over the inputs.
    """
    dx = np.asarray(dx, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    strike = np.asarray(strike_rad, dtype=np.float64)
    cos_s, sin_s = np.cos(strike), np.sin(strike)
    # Rotate into strike frame (along, across).
    along = dx * sin_s + dy * cos_s
    across = dx * cos_s - dy * sin_s
    eff_dist = np.sqrt((along / aspect) ** 2 + across**2)
    sigma = spatial_scale(magnitude, d, gamma, m_ref)
    inner = 1.0 + np.pi * eff_dist**2 / sigma
    return (q - 1.0) / (sigma * aspect) * np.power(inner, -q)


def simulate_spatial_offsets(
    magnitude: ArrayLike,
    d: float,
    gamma: float,
    q: float,
    m_ref: float,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample isotropic Cartesian offsets (km) from :func:`spatial_kernel`.

    The radial CDF is ``F(r) = 1 - (1 + pi r^2/sigma)^{1-q}``; inverting gives
    ``r = sqrt(sigma/pi * ((1-u)^{-1/(q-1)} - 1))`` with a uniform azimuth.

    Args:
        magnitude: Source magnitude(s); one offset per element.
        d: Base scale ``D`` (km^2).
        gamma: Rupture-area magnitude scaling.
        q: Power-law exponent (``> 1``).
        m_ref: Reference magnitude.
        rng: Optional NumPy random generator.

    Returns:
        Tuple ``(dx, dy)`` of east/north offsets in km.
    """
    if rng is None:
        rng = np.random.default_rng()
    magnitude = np.asarray(magnitude, dtype=np.float64)
    sigma = spatial_scale(magnitude, d, gamma, m_ref)
    u = rng.uniform(0.0, 1.0, size=magnitude.shape)
    radius = np.sqrt(sigma / np.pi * (np.power(1.0 - u, -1.0 / (q - 1.0)) - 1.0))
    azimuth = rng.uniform(0.0, 2.0 * np.pi, size=magnitude.shape)
    return radius * np.cos(azimuth), radius * np.sin(azimuth)


def simulate_anisotropic_offsets(
    magnitude: ArrayLike,
    d: float,
    gamma: float,
    q: float,
    m_ref: float,
    strike_rad: ArrayLike | float = 0.0,
    aspect: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample strike-elongated offsets (km) from :func:`anisotropic_spatial_kernel`.

    Draws an isotropic offset, stretches the along-strike axis by ``aspect`` and
    rotates by the strike azimuth.

    Args:
        magnitude: Source magnitude(s).
        d: Base scale ``D`` (km^2).
        gamma: Rupture-area magnitude scaling.
        q: Power-law exponent (``> 1``).
        m_ref: Reference magnitude.
        strike_rad: Strike azimuth (radians) per source.
        aspect: Elongation ratio (``>= 1``).
        rng: Optional NumPy random generator.

    Returns:
        Tuple ``(dx, dy)`` of east/north offsets in km.
    """
    if rng is None:
        rng = np.random.default_rng()
    ux, uy = simulate_spatial_offsets(magnitude, d, gamma, q, m_ref, rng)
    along = ux * aspect
    across = uy
    strike = np.asarray(strike_rad, dtype=np.float64)
    cos_s, sin_s = np.cos(strike), np.sin(strike)
    dx = along * sin_s + across * cos_s
    dy = along * cos_s - across * sin_s
    return dx, dy
