"""Numerical sanity checks and residual diagnostics for ETAS models.

This module collects validation routines that verify the internal consistency of
a fitted model rather than benchmarking it against an external reference. The
checks fall into three groups:

* **Kernel normalisation** -- each triggering kernel integrates to one over its
  domain (time, space, magnitude), a prerequisite for interpreting ``K`` as the
  expected direct-offspring count.
* **Probability conservation** -- for every event the background probability and
  its incoming triggering probabilities sum to one (Zhuang et al., 2002).
* **Goodness of fit** -- transformed-time residual analysis. Under a correct
  model the time-rescaling theorem (Ogata, 1988) maps the observed times onto a
  homogeneous Poisson process of unit rate, which is tested with the
  Kolmogorov-Smirnov statistic against the exponential inter-event distribution.

References:
    Ogata, Y. (1988). Statistical models for earthquake occurrences and residual
        analysis for point processes. *JASA* 83, 9-27.
    Zhuang, J., Ogata, Y. & Vere-Jones, D. (2002). Stochastic declustering of
        space-time earthquake occurrences. *JASA* 97, 369-380.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import integrate, stats

from ..calibration.intensity import (
    EventGeometry,
    TriggerPairs,
    intensity_at_events,
)
from ..declustering.decluster import DeclusteringResult
from ..kernels.magnitude import gutenberg_richter_pdf
from ..kernels.spatial import spatial_kernel
from ..kernels.temporal import omori_kernel
from ..model.parameters import ETASParameters
from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Outcome of a battery of model-consistency checks.

    Attributes:
        checks: Mapping from check name to a boolean pass/fail.
        details: Mapping from check name to a human-readable detail string.
        passed: ``True`` only if every check passed.
    """

    checks: dict[str, bool]
    details: dict[str, str]

    @property
    def passed(self) -> bool:
        """Whether all checks passed."""
        return all(self.checks.values())

    def __str__(self) -> str:
        lines = ["ValidationReport:"]
        for name, ok in self.checks.items():
            mark = "PASS" if ok else "FAIL"
            lines.append(f"  [{mark}] {name}: {self.details.get(name, '')}")
        return "\n".join(lines)


def check_temporal_normalisation(
    params: ETASParameters, tol: float = 1e-4
) -> tuple[bool, float]:
    """Verify that the Omori kernel integrates to one over ``[0, inf)``.

    Args:
        params: ETAS parameters supplying ``c`` and ``p``.
        tol: Absolute tolerance on the deviation from unity.

    Returns:
        Tuple ``(passed, integral_value)``.
    """
    value, _ = integrate.quad(
        lambda t: float(omori_kernel(t, params.c, params.p)),
        0.0, np.inf, limit=200,
    )
    return abs(value - 1.0) <= tol, value


def check_spatial_normalisation(
    params: ETASParameters, magnitude: float | None = None, tol: float = 1e-3
) -> tuple[bool, float]:
    """Verify that the spatial kernel integrates to one over the plane.

    Uses the radial integral ``int_0^inf f(r) 2 pi r dr = 1``.

    Args:
        params: ETAS parameters supplying ``d``, ``gamma``, ``q``.
        magnitude: Source magnitude; defaults to ``m_ref``.
        tol: Absolute tolerance on the deviation from unity.

    Returns:
        Tuple ``(passed, integral_value)``.
    """
    mag = params.m_ref if magnitude is None else magnitude
    value, _ = integrate.quad(
        lambda r: float(
            spatial_kernel(r, mag, params.d, params.gamma, params.q, params.m_ref)
        ) * 2.0 * np.pi * r,
        0.0, np.inf, limit=400,
    )
    return abs(value - 1.0) <= tol, value


def check_magnitude_normalisation(
    params: ETASParameters, m_c: float, m_max: float = 20.0, tol: float = 1e-4
) -> tuple[bool, float]:
    """Verify that the Gutenberg-Richter density integrates to one.

    Args:
        params: ETAS parameters supplying ``beta`` via the ``b``-value.
        m_c: Lower magnitude bound (completeness).
        m_max: Upper bound for the numerical integral.
        tol: Absolute tolerance on the deviation from unity.

    Returns:
        Tuple ``(passed, integral_value)``.
    """
    value, _ = integrate.quad(
        lambda m: float(gutenberg_richter_pdf(m, params.beta, m_c)),
        m_c, m_max, limit=200,
    )
    return abs(value - 1.0) <= tol, value


def check_probability_conservation(
    result: DeclusteringResult, tol: float = 1e-6
) -> tuple[bool, float]:
    """Verify that background and triggering probabilities sum to one per event.

    For every target event ``j`` the identity ``phi_j + sum_i rho_ij = 1`` must
    hold, where ``phi_j`` is the background probability.

    Args:
        result: A :class:`DeclusteringResult`.
        tol: Maximum allowed absolute deviation.

    Returns:
        Tuple ``(passed, max_abs_deviation)``.
    """
    incoming = np.asarray(result.rho_matrix.sum(axis=0)).ravel()
    total = result.background_probability + incoming
    max_dev = float(np.max(np.abs(total - 1.0))) if total.size else 0.0
    return max_dev <= tol, max_dev


def check_likelihood_monotonicity(
    ll_history: list[float], tol: float = 1e-6
) -> tuple[bool, float]:
    """Verify that the EM log-likelihood is non-decreasing.

    EM guarantees a monotone increase of the observed-data log-likelihood; a
    decrease beyond numerical noise signals an implementation error.

    Args:
        ll_history: Sequence of per-iteration log-likelihood values.
        tol: Allowed magnitude of a downward step (numerical slack).

    Returns:
        Tuple ``(passed, worst_decrease)`` where ``worst_decrease`` is the most
        negative consecutive difference (``0`` if monotone).
    """
    if len(ll_history) < 2:
        return True, 0.0
    diffs = np.diff(np.asarray(ll_history, dtype=np.float64))
    worst = float(diffs.min())
    return worst >= -tol, worst


def transformed_time_residuals(
    geom: EventGeometry,
    pairs: TriggerPairs,
    params: ETASParameters,
    mu_field: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute time-rescaling residuals (transformed times).

    The compensator ``Lambda(t) = int_0^t lambda(s) ds`` rescales the observed
    times to a unit-rate Poisson process. Here we approximate ``Lambda`` at the
    event times by the cumulative trapezoidal integral of the fitted conditional
    intensity evaluated at successive events, which is adequate for diagnostic
    KS testing on densely sampled catalogues.

    Args:
        geom: Event geometry.
        pairs: Triggering pairs.
        params: Fitted parameters.
        mu_field: Background rate ``mu * u_j`` at each event (events/day).

    Returns:
        Array of transformed inter-event times (should be ~Exp(1) if the model
        fits).
    """
    lam, _ = intensity_at_events(geom, pairs, params, mu_field)
    order = np.argsort(geom.days)
    t_sorted = geom.days[order]
    lam_sorted = lam[order]
    compensator = np.concatenate(
        [[0.0], integrate.cumulative_trapezoid(lam_sorted, t_sorted)]
    )
    return np.diff(compensator)


def ks_uniformity_test(residuals: NDArray[np.float64]) -> tuple[float, float]:
    """Kolmogorov-Smirnov test of residuals against the unit exponential.

    Args:
        residuals: Transformed inter-event times.

    Returns:
        Tuple ``(statistic, p_value)``. A large ``p_value`` is consistent with a
        well-specified model.
    """
    clean = residuals[np.isfinite(residuals) & (residuals >= 0.0)]
    if clean.size < 2:
        return float("nan"), float("nan")
    statistic, p_value = stats.kstest(clean, "expon")
    return float(statistic), float(p_value)


def check_branching_ratio(
    params: ETASParameters, m_max: float | None = None
) -> tuple[bool, float]:
    """Verify the fitted process is subcritical (branching ratio ``n < 1``).

    A supercritical fit (``n >= 1``, equivalently ``alpha >= beta`` for
    unbounded GR) has an infinite expected cluster size: it cannot be simulated
    and signals a calibration problem, most often an ``m_c`` below the
    catalogue's true completeness.

    Args:
        params: Fitted ETAS parameters.
        m_max: Optional truncation magnitude for the finite branching ratio.

    Returns:
        Tuple ``(passed, branching_ratio)``.
    """
    n = params.branching_ratio(m_max=m_max)
    return bool(np.isfinite(n) and n < 1.0), float(n)


def check_b_value(
    params: ETASParameters, low: float = 0.6, high: float = 1.5
) -> tuple[bool, float]:
    """Verify the GR ``b``-value lies in a physically plausible range.

    Args:
        params: Fitted ETAS parameters.
        low: Lower plausible bound.
        high: Upper plausible bound.

    Returns:
        Tuple ``(passed, b_value)``.
    """
    b = params.b_value
    return bool(low <= b <= high), float(b)


def validate_model(
    params: ETASParameters,
    m_c: float,
    decluster_result: DeclusteringResult | None = None,
    ll_history: list[float] | None = None,
    m_max: float | None = None,
) -> ValidationReport:
    """Run the full battery of consistency checks.

    Args:
        params: Fitted ETAS parameters.
        m_c: Completeness magnitude.
        decluster_result: Optional declustering result for the probability
            conservation check.
        ll_history: Optional EM log-likelihood history for the monotonicity
            check.
        m_max: Optional truncation magnitude for the branching-ratio check.

    Returns:
        A :class:`ValidationReport`.
    """
    checks: dict[str, bool] = {}
    details: dict[str, str] = {}

    ok, val = check_temporal_normalisation(params)
    checks["temporal_normalisation"] = ok
    details["temporal_normalisation"] = f"integral={val:.6f}"

    ok, val = check_spatial_normalisation(params)
    checks["spatial_normalisation"] = ok
    details["spatial_normalisation"] = f"integral={val:.6f}"

    ok, val = check_magnitude_normalisation(params, m_c)
    checks["magnitude_normalisation"] = ok
    details["magnitude_normalisation"] = f"integral={val:.6f}"

    ok, n = check_branching_ratio(params, m_max=m_max)
    checks["branching_ratio_subcritical"] = ok
    details["branching_ratio_subcritical"] = f"n={n:.4f} (need < 1)"

    ok, b = check_b_value(params)
    checks["b_value_plausible"] = ok
    details["b_value_plausible"] = f"b={b:.3f} (expect 0.6-1.5)"

    if decluster_result is not None:
        ok, dev = check_probability_conservation(decluster_result)
        checks["probability_conservation"] = ok
        details["probability_conservation"] = f"max_deviation={dev:.2e}"

    if ll_history is not None:
        ok, worst = check_likelihood_monotonicity(ll_history)
        checks["likelihood_monotonicity"] = ok
        details["likelihood_monotonicity"] = f"worst_step={worst:.2e}"

    report = ValidationReport(checks=checks, details=details)
    logger.info("Validation %s", "passed" if report.passed else "FAILED")
    return report
