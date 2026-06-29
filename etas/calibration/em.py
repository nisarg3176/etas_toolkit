"""The EM (Veen-Schoenberg) calibrator for ETAS parameters.

The calibrator alternates:

**E-step.** Given current parameters, compute the posterior probability that
each event is background (``phi_j``) or was triggered by each earlier event
(``rho_ij``). These are the stochastic-declustering weights of
Zhuang et al. (2002).

**M-step.** Given the responsibilities, update the parameters in closed form
where possible (background rate ``mu`` and its KDE field, productivity scale
``K``) and by bounded numerical maximisation of the expected complete-data
log-likelihood for the remaining kernel parameters ``(alpha, c, p, D, gamma,
q)``.

The observed-data log-likelihood increases monotonically across iterations
(a property the test-suite checks); multiple random restarts guard against the
non-convex likelihood surface.

References
----------
Veen, A., & Schoenberg, F. P. (2008). *JASA*, 103(482), 614-624.
Zhuang, J., Ogata, Y., & Vere-Jones, D. (2002). *JASA*, 97(458), 369-380.
Helmstetter, A., Kagan, Y. Y., & Jackson, D. D. (2007). *SRL*, 78(1), 78-86.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from etas.background.kde import (
    BackgroundField,
    estimate_background_field,
    select_bandwidth,
)
from etas.calibration.intensity import (
    EventGeometry,
    TriggerPairs,
    build_trigger_pairs,
    intensity_at_events,
    log_likelihood,
)
from etas.io.catalog import Catalog
from etas.kernels.magnitude import estimate_beta_jalilian, estimate_beta_tinti
from etas.kernels.productivity import productivity
from etas.model.completeness import estimate_mc, validate_mc
from etas.kernels.spatial import spatial_kernel
from etas.kernels.temporal import omori_integral, omori_kernel
from etas.model.parameters import ETASParameters, ParameterBounds
from etas.utils.logging import get_logger
from etas.utils.transforms import LocalProjection

__all__ = ["ETASCalibrator", "CalibrationResult"]

logger = get_logger(__name__)

# (alpha, log10 c, p, log10 D, gamma, q) optimisation bounds.
_TRIGGER_BOUNDS = [
    (0.0, 8.0),      # alpha
    (-5.0, 1.0),     # log10 c
    (1.01, 4.0),     # p
    (-4.0, 3.0),     # log10 D
    (0.0, 5.0),      # gamma
    (1.01, 4.0),     # q
]


@dataclass
class CalibrationResult:
    """Outcome of an ETAS calibration run.

    Attributes:
        parameters: The fitted :class:`~etas.model.parameters.ETASParameters`.
        background_field: The fitted KDE background field ``u(x, y)``.
        mu_total: Global background rate ``mu`` (events/day).
        log_likelihood: Final observed-data log-likelihood.
        ll_history: Log-likelihood at every iteration (monotonic).
        n_iterations: Number of EM iterations performed.
        converged: Whether the convergence tolerance was met.
        projection: The local projection used (lon/lat <-> km).
        geometry: The :class:`EventGeometry` of the fitted catalogue.
        pairs: The causal trigger pairs.
        responsibilities: Final ``rho_ij`` (one per pair).
        background_probability: Final ``phi_j`` (one per event).
    """

    parameters: ETASParameters
    background_field: BackgroundField
    mu_total: float
    log_likelihood: float
    ll_history: list[float]
    n_iterations: int
    converged: bool
    projection: LocalProjection
    geometry: EventGeometry
    pairs: TriggerPairs
    responsibilities: NDArray[np.float64]
    background_probability: NDArray[np.float64]


class ETASCalibrator:
    """Fit ETAS parameters to a catalogue by EM with multiple restarts.

    Args:
        max_iterations: Maximum EM iterations per restart.
        tolerance: Relative log-likelihood change for convergence.
        n_restarts: Number of random restarts (best kept by log-likelihood).
        m_ref: Reference magnitude; defaults to ``m_c`` if ``None``.
        kde_bandwidth_km: Fixed background bandwidth; cross-validated if ``None``.
        kde_cv_bandwidths_km: Candidate bandwidths for cross-validation.
        estimate_b: Whether to estimate the GR ``b``-value from the data.
        max_time_days: Optional temporal cutoff for trigger pairs.
        max_distance_km: Optional spatial cutoff for trigger pairs.
        seed: Random seed for restarts.
    """

    def __init__(
        self,
        max_iterations: int = 100,
        tolerance: float = 1e-4,
        n_restarts: int = 5,
        m_ref: float | None = None,
        kde_bandwidth_km: float | None = None,
        kde_cv_bandwidths_km: list[float] | None = None,
        estimate_b: bool = True,
        beta_method: str = "jalilian",
        bandwidth_method: str = "fixed",
        kde_n_p: int = 15,
        max_time_days: float | None = None,
        max_distance_km: float | None = None,
        seed: int = 42,
    ) -> None:
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.n_restarts = n_restarts
        self.m_ref = m_ref
        self.kde_bandwidth_km = kde_bandwidth_km
        self.kde_cv_bandwidths_km = kde_cv_bandwidths_km or [2.0, 5.0, 10.0, 20.0, 40.0]
        self.estimate_b = estimate_b
        self.beta_method = beta_method
        self.bandwidth_method = bandwidth_method
        self.kde_n_p = kde_n_p
        self.max_time_days = max_time_days
        self.max_distance_km = max_distance_km
        self.seed = seed

    # -- public API -------------------------------------------------------
    def fit(self, catalog: Catalog, m_c: float | str = "auto") -> CalibrationResult:
        """Calibrate ETAS parameters on ``catalog`` at completeness ``m_c``.

        Args:
            catalog: The (preprocessed) input catalogue.
            m_c: Completeness magnitude. Pass a float to use a known value, or
                ``"auto"`` (default) / a method name (``"maxc"``, ``"mbs"``,
                ``"gft"``, ``"ks"``) to estimate it from the catalogue. A
                supplied float is validated against the data and a warning is
                emitted if it is inconsistent (e.g. below the smallest recorded
                magnitude), since that silently corrupts the ``b``-value.

        Returns:
            The best :class:`CalibrationResult` across restarts.

        Raises:
            ValueError: If the catalogue has fewer than two events.
        """
        if len(catalog) < 2:
            raise ValueError("Need at least two events to calibrate ETAS.")

        # Resolve / validate the completeness magnitude.
        if isinstance(m_c, str):
            method = "maxc" if m_c == "auto" else m_c
            est = estimate_mc(catalog.magnitudes, method=method)
            m_c = est.m_c
            logger.info("Using estimated m_c=%.2f (%s).", m_c, method)
            catalog = catalog.filter_magnitude(m_c)
        else:
            ok, msg = validate_mc(catalog.magnitudes, float(m_c))
            if not ok:
                logger.warning("Completeness check: %s", msg)
            m_c = float(m_c)
        m_ref = self.m_ref if self.m_ref is not None else m_c

        projection = LocalProjection.from_points(
            catalog.longitudes, catalog.latitudes
        )
        x, y = projection.forward(catalog.longitudes, catalog.latitudes)
        geom = EventGeometry(
            days=catalog.days,
            x=x,
            y=y,
            magnitude=catalog.magnitudes,
            t_end=float(catalog.days[-1]),
            m_ref=m_ref,
        )
        pairs = build_trigger_pairs(geom, self.max_time_days, self.max_distance_km)
        logger.info(
            "Built %d causal trigger pairs for %d events.", pairs.source.size, geom.n
        )

        if self.estimate_b:
            if self.beta_method == "jalilian":
                beta = estimate_beta_jalilian(catalog.magnitudes, m_c)
            else:
                beta = estimate_beta_tinti(catalog.magnitudes, m_c)
            b_value = beta / np.log(10.0)
            if not (0.6 <= b_value <= 1.5):
                logger.warning(
                    "Estimated b=%.3f is outside the plausible range [0.6, 1.5]; "
                    "this usually signals an m_c below true completeness and can "
                    "make the fitted process supercritical (alpha>=beta).",
                    b_value,
                )
        else:
            b_value = 1.0

        area = max(
            (geom.x.max() - geom.x.min()) * (geom.y.max() - geom.y.min()), 1.0
        )
        rng = np.random.default_rng(self.seed)

        best: CalibrationResult | None = None
        for restart in range(self.n_restarts):
            init = self._initial_parameters(m_ref, b_value, rng, restart)
            result = self._run_em(geom, pairs, init, area, b_value)
            logger.info(
                "Restart %d/%d: log-likelihood = %.4f (%s).",
                restart + 1, self.n_restarts, result.log_likelihood,
                "converged" if result.converged else "max-iter",
            )
            if best is None or result.log_likelihood > best.log_likelihood:
                best = result
        assert best is not None
        result_proj = CalibrationResult(
            **{**best.__dict__, "projection": projection}
        )
        logger.info("Best fit: %s | logL=%.4f", result_proj.parameters,
                    result_proj.log_likelihood)
        n_branch = result_proj.parameters.branching_ratio()
        if not np.isfinite(n_branch) or n_branch >= 1.0:
            logger.warning(
                "Fitted process is SUPERCRITICAL: branching ratio n=%.3f "
                "(alpha=%.3f >= beta=%.3f). Forward simulation will be refused. "
                "Check that m_c matches the catalogue's completeness.",
                n_branch, result_proj.parameters.alpha, result_proj.parameters.beta,
            )
        return result_proj

    # -- internals --------------------------------------------------------
    def _initial_parameters(
        self,
        m_ref: float,
        b_value: float,
        rng: np.random.Generator,
        restart: int,
    ) -> ETASParameters:
        """Draw an initial parameter set (first restart uses literature values)."""
        if restart == 0:
            return ETASParameters(
                mu=0.1, k=0.1, alpha=1.5, c=0.01, p=1.2,
                d=1.0, gamma=1.0, q=2.0, b_value=b_value, m_ref=m_ref,
            )
        return ETASParameters(
            mu=10 ** rng.uniform(-2, 0),
            k=10 ** rng.uniform(-2, 0),
            alpha=rng.uniform(0.5, 2.5),
            c=10 ** rng.uniform(-3, -0.5),
            p=rng.uniform(1.05, 1.6),
            d=10 ** rng.uniform(-1, 1.5),
            gamma=rng.uniform(0.3, 2.0),
            q=rng.uniform(1.4, 2.5),
            b_value=b_value,
            m_ref=m_ref,
        )

    def _run_em(
        self,
        geom: EventGeometry,
        pairs: TriggerPairs,
        init: ETASParameters,
        area: float,
        b_value: float,
    ) -> CalibrationResult:
        """Run the EM loop from a single initialisation."""
        params = init
        # Initial background: uniform density, half the events assumed background.
        window = geom.t_end - geom.days[0]
        mu_total = max(0.5 * geom.n / max(window, 1e-9), 1e-9)
        u_field = np.full(geom.n, 1.0 / area, dtype=np.float64)
        mu_field = mu_total * u_field
        bandwidth = self.kde_bandwidth_km or self.kde_cv_bandwidths_km[len(
            self.kde_cv_bandwidths_km) // 2]
        bg_field = estimate_background_field(
            geom.x, geom.y, np.ones(geom.n), bandwidth
        )

        ll_history: list[float] = []
        prev_ll = -np.inf
        converged = False
        rho = np.zeros(pairs.source.size)
        phi = np.zeros(geom.n)

        for iteration in range(self.max_iterations):
            # ---- E-step ----
            lam, g_ij = intensity_at_events(geom, pairs, params, mu_field)
            lam = np.clip(lam, 1e-300, None)
            rho = g_ij / lam[pairs.target]
            phi = mu_field / lam

            # ---- M-step ----
            prev_params = params
            mu_total, mu_field, bg_field = self._update_background(
                geom, phi, window
            )
            params = self._update_trigger_params(geom, pairs, rho, params, b_value)

            ll = log_likelihood(geom, pairs, params, mu_field, mu_total)
            ll_history.append(ll)
            rel = abs(ll - prev_ll) / (abs(prev_ll) + 1e-12)

            # Magnitude of the trigger-parameter update (diagnostic only).
            prev_vec = np.array([prev_params.alpha, prev_params.c, prev_params.p,
                                 prev_params.d, prev_params.gamma, prev_params.q])
            new_vec = np.array([params.alpha, params.c, params.p, params.d,
                                params.gamma, params.q])
            param_update = float(
                np.linalg.norm(new_vec - prev_vec)
                / (np.linalg.norm(prev_vec) + 1e-12)
            )
            bw = bg_field.bandwidth
            bw_str = (f"{float(bw):.2f} km" if np.isscalar(bw) or
                      np.ndim(bw) == 0 else
                      f"adaptive (median {float(np.median(bw)):.2f} km)")

            # One concise, informative INFO line on the first/last and every 5th
            # iteration; full per-iteration detail stays at DEBUG.
            converging = iteration > 0 and rel < self.tolerance
            if iteration == 0 or converging or (iteration + 1) % 5 == 0:
                logger.info(
                    "EM iteration %d | KDE bandwidth = %s | log-likelihood = "
                    "%.5f (rel change %.2e) | parameter update = %.2e",
                    iteration + 1, bw_str, ll, rel, param_update,
                )
            logger.debug(
                "  EM iter %d: logL=%.5f (rel change %.2e, dparam %.2e)",
                iteration, ll, rel, param_update,
            )
            if converging:
                converged = True
                prev_ll = ll
                break
            prev_ll = ll

        # Final E-step for reporting responsibilities consistent with params.
        lam, g_ij = intensity_at_events(geom, pairs, params, mu_field)
        lam = np.clip(lam, 1e-300, None)
        rho = g_ij / lam[pairs.target]
        phi = mu_field / lam

        return CalibrationResult(
            parameters=params,
            background_field=bg_field,
            mu_total=mu_total,
            log_likelihood=prev_ll,
            ll_history=ll_history,
            n_iterations=len(ll_history),
            converged=converged,
            projection=LocalProjection(0.0, 0.0),  # replaced by caller
            geometry=geom,
            pairs=pairs,
            responsibilities=rho,
            background_probability=phi,
        )

    def _update_background(
        self,
        geom: EventGeometry,
        phi: NDArray[np.float64],
        window: float,
    ) -> tuple[float, NDArray[np.float64], BackgroundField]:
        """M-step background update: KDE field + global rate ``mu``."""
        n_bg = float(np.sum(phi))
        mu_total = max(n_bg / max(window, 1e-9), 1e-12)
        if self.kde_bandwidth_km is not None:
            bandwidth = self.kde_bandwidth_km
        else:
            bandwidth = select_bandwidth(
                geom.x, geom.y, phi,
                method=self.bandwidth_method,
                bandwidths_km=self.kde_cv_bandwidths_km,
                n_p=self.kde_n_p,
            )
        bg_field = estimate_background_field(geom.x, geom.y, phi, bandwidth)
        u_j = bg_field.rate_at_events(geom.x, geom.y, leave_one_out=False)
        mu_field = mu_total * u_j
        return mu_total, mu_field, bg_field

    def _update_trigger_params(
        self,
        geom: EventGeometry,
        pairs: TriggerPairs,
        rho: NDArray[np.float64],
        current: ETASParameters,
        b_value: float,
    ) -> ETASParameters:
        """M-step: maximise the expected log-likelihood over kernel parameters.

        Optimises ``(alpha, log10 c, p, log10 D, gamma, q)``; the productivity
        scale ``K`` is solved in closed form for each candidate.
        """
        m_ref = geom.m_ref
        sum_rho = float(np.sum(rho))
        dm_source = geom.magnitude - m_ref
        time_to_end = geom.t_end - geom.days
        src_mag_pair = pairs.source_mag
        dist_pair = np.sqrt(pairs.dist_sq)
        dt_pair = pairs.time_delta

        def closed_form_k(alpha: float, c: float, p: float) -> tuple[float, float]:
            g_window = omori_integral(0.0, time_to_end, c, p)
            denom = float(np.sum(np.exp(alpha * dm_source) * g_window))
            k = sum_rho / max(denom, 1e-300)
            return k, denom

        def neg_q(vec: NDArray[np.float64]) -> float:
            alpha, log10c, p, log10d, gamma, q = vec
            c = 10.0**log10c
            d = 10.0**log10d
            k, _ = closed_form_k(alpha, c, p)
            kappa_pair = k * np.exp(alpha * (src_mag_pair - m_ref))
            g_t = omori_kernel(dt_pair, c, p)
            f_s = spatial_kernel(dist_pair, src_mag_pair, d, gamma, q, m_ref)
            log_terms = (
                np.log(np.clip(kappa_pair, 1e-300, None))
                + np.log(np.clip(g_t, 1e-300, None))
                + np.log(np.clip(f_s, 1e-300, None))
            )
            # Triggering compensator equals sum_rho by construction of K.
            q_val = float(np.sum(rho * log_terms)) - sum_rho
            return -q_val

        x0 = np.array([
            current.alpha,
            np.log10(current.c),
            current.p,
            np.log10(current.d),
            current.gamma,
            current.q,
        ])
        res = minimize(
            neg_q, x0, method="L-BFGS-B", bounds=_TRIGGER_BOUNDS,
            options={"maxiter": 200, "ftol": 1e-10},
        )
        alpha, log10c, p, log10d, gamma, q = res.x
        c = 10.0**log10c
        d = 10.0**log10d
        k, _ = closed_form_k(alpha, c, p)
        return ETASParameters(
            mu=current.mu, k=k, alpha=alpha, c=c, p=p, d=d,
            gamma=gamma, q=q, b_value=b_value, m_ref=m_ref,
        )
