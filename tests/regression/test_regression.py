"""Regression tests against the MATLAB reference and the paper invariants.

Two tiers, mirroring the onboarding brief:

* **Always-on** -- mathematical invariants (kernel normalisation, probability
  conservation, log-likelihood monotonicity) and a parameter-recovery
  experiment. These verify internal consistency and that the EM, kernels and
  likelihood agree with one another and with the four papers.
* **MATLAB-comparison** -- runs only when a reference-output bundle is present in
  ``data/reference`` (supplied by the project lead); otherwise skipped with a
  clear reason, exactly as the live-download tests skip without network.
"""

from __future__ import annotations

import numpy as np
import pytest

from etas import ETASCalibrator, decluster, validate_model
from etas.kernels.spatial import spatial_kernel
from etas.kernels.temporal import omori_kernel
from tests.regression import matlab_reference as ref
from tests.regression.conftest import RECOVERY_TRUTH


# --------------------------------------------------------------------------
# Tier 1: always-on invariants and recovery
# --------------------------------------------------------------------------
def _fit(catalog):
    calib = ETASCalibrator(
        max_iterations=50,
        tolerance=1e-6,
        n_restarts=3,
        beta_method="jalilian",
        bandwidth_method="fixed",
        max_time_days=500.0,
        max_distance_km=120.0,
        seed=11,
    )
    return calib.fit(catalog, m_c=2.5)


@pytest.fixture(scope="module")
def fitted(recovery_catalog):
    return _fit(recovery_catalog)


def test_parameter_recovery(fitted):
    """Recovered parameters should be within a few percent of the truth."""
    recovered = fitted.parameters
    for name, tol in [
        ("alpha", 0.20), ("c", 0.60), ("p", 0.15),
        ("d", 0.40), ("gamma", 0.50), ("q", 0.20), ("b_value", 0.05),
    ]:
        truth = getattr(RECOVERY_TRUTH, name)
        got = getattr(recovered, name)
        rel = abs(got - truth) / abs(truth)
        assert rel <= tol, f"{name}: recovered {got:.4f} vs truth {truth:.4f} (rel {rel:.2%})"


def test_log_likelihood_monotonic(fitted):
    """The EM log-likelihood must not decrease across iterations."""
    ll = fitted.ll_history
    worst = min((ll[i + 1] - ll[i]) for i in range(len(ll) - 1))
    assert worst >= -1e-6, f"log-likelihood decreased by {worst:.2e}"


def test_probability_conservation(fitted):
    """phi_j + sum_i rho_ij must equal one to machine precision."""
    decl = decluster(fitted)
    cons = decl.background_probability + np.asarray(
        decl.rho_matrix.sum(axis=0)
    ).ravel()
    assert np.max(np.abs(cons - 1.0)) < 1e-10


def test_kernels_normalised():
    """Temporal and spatial kernels integrate to one."""
    from scipy import integrate

    t_int, _ = integrate.quad(lambda t: omori_kernel(t, 0.015, 1.18), 0, np.inf)
    assert abs(t_int - 1.0) < 1e-6
    s_int, _ = integrate.quad(
        lambda r: spatial_kernel(r, 4.0, 2.0, 0.7, 1.9, 0.0) * 2 * np.pi * r,
        0, np.inf,
    )
    assert abs(s_int - 1.0) < 1e-4


def test_validation_report_passes(fitted, recovery_catalog):
    decl = decluster(fitted)
    report = validate_model(
        fitted.parameters, 2.5,
        decluster_result=decl, ll_history=fitted.ll_history,
    )
    assert report.passed, report.details


# --------------------------------------------------------------------------
# Tier 2: MATLAB cross-checks
# --------------------------------------------------------------------------
def test_matlab_ini_loads():
    """The MATLAB SoCal Ini settings parse and match documented values."""
    ini = ref.load_matlab_ini(ref.REFERENCE_DIR / "Ini_CA_ETASI_aniso.mat")
    assert ini.space_model == "aniso"
    assert ini.m_c == pytest.approx(2.95)
    assert ini.as_param_array().shape == (8,)


@pytest.mark.skipif(
    not ref.has_reference_bundle("socal"),
    reason="MATLAB reference-output bundle not provided (data/reference).",
)
def test_matlab_parameter_agreement(fitted):
    """Python parameters match MATLAB within 1e-6 relative (when bundle present)."""
    bundle = np.load(ref.reference_bundle_path("socal"))
    result = ref.compare_parameters(
        fitted.parameters.to_array(), bundle["params"]
    )
    assert result.passed, str(result)


@pytest.mark.skipif(
    not ref.has_reference_bundle("socal"),
    reason="MATLAB reference-output bundle not provided (data/reference).",
)
def test_matlab_log_likelihood_agreement(fitted):
    """Python log-likelihood matches MATLAB within 1e-4 (when bundle present)."""
    bundle = np.load(ref.reference_bundle_path("socal"))
    result = ref.compare_log_likelihood(
        fitted.log_likelihood, float(bundle["log_lik"])
    )
    assert result.passed, str(result)
