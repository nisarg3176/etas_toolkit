"""Loader and comparison utilities for MATLAB reference outputs.

The canonical reference for this port is the ``ETASanisotropic`` MATLAB toolkit.
This module:

* reads the MATLAB ``Ini`` settings files (initial parameters, completeness
  magnitude, window) that *are* shippable in ``data/reference``;
* defines the per-quantity tolerances from the onboarding brief (Section 3.3);
* provides :func:`compare` to score a Python result against a MATLAB reference
  output bundle, when the project lead supplies one.

Reference-output bundles are plain ``.npz``/``.json`` files with the documented
schema below, so the harness runs without a MATLAB installation. When no bundle
is present the MATLAB-comparison tests skip cleanly (mirroring the live-download
tests), and verification falls back to parameter recovery and the mathematical
invariants, which run unconditionally.

Reference-output schema (``matlab_reference_socal.npz``)::

    params      : float64[8]   # mu, A(=K), alpha, c, p, D, gamma, q
    b_value     : float64
    log_lik     : float64
    rho_rows    : int64[nnz]   # source indices of rho_ij entries
    rho_cols    : int64[nnz]   # target indices
    rho_vals    : float64[nnz] # rho_ij values (> 1e-6)
    mu_grid_xy  : float64[g,2] # background-grid coordinates (km)
    mu_grid_val : float64[g]   # background rate per grid cell
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Per-quantity tolerances (onboarding brief, Section 3.3).
TOLERANCES = {
    "parameters_rel": 1e-6,      # {K, alpha, c, p, b} relative error
    "log_likelihood_abs": 1e-4,  # absolute
    "mu_field_rel": 1e-4,        # per grid cell, relative
    "rho_rel": 1e-3,             # rho_ij entries > 1e-6, relative
    "stochastic_pct": 0.10,      # 5-10% on stochastic summary statistics
}

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "data" / "reference"


@dataclass
class MatlabIni:
    """Initial parameters and settings parsed from a MATLAB ``Ini`` file."""

    model_type: str
    space_model: str
    mu: float
    k: float
    alpha: float
    c: float
    p: float
    d: float
    gamma: float
    q: float
    tb: float
    b: float
    m_c: float
    m_max: float
    max_depth: float
    restr_days: float

    def as_param_array(self) -> np.ndarray:
        """Return the eight ETAS initial parameters in canonical order."""
        return np.array(
            [self.mu, self.k, self.alpha, self.c, self.p, self.d, self.gamma, self.q]
        )


def load_matlab_ini(path: str | Path) -> MatlabIni:
    """Parse a MATLAB ``Ini_*.mat`` settings file.

    Args:
        path: Path to the ``.mat`` Ini file.

    Returns:
        A :class:`MatlabIni`.

    Raises:
        ImportError: If SciPy is unavailable.
    """
    import scipy.io as sio

    m = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    ms, ts, tt = m["ModelSettings"], m["TargetSettings"], m["TimeSettings"]
    return MatlabIni(
        model_type=str(ms.modelType),
        space_model=str(ms.spaceModel),
        mu=float(ms.mu_ini),
        k=float(ms.A_ini),
        alpha=float(ms.alpha_ini),
        c=float(ms.c_ini),
        p=float(ms.p_ini),
        d=float(ms.D_ini),
        gamma=float(ms.gamma_ini),
        q=float(ms.q_ini),
        tb=float(ms.Tb_ini),
        b=float(ms.b_ini),
        m_c=float(ts.Mc),
        m_max=float(ts.Mmax),
        max_depth=float(ts.maxDepth),
        restr_days=float(tt.restr_days),
    )


def reference_bundle_path(region: str = "socal") -> Path:
    """Return the expected path of a MATLAB reference-output bundle."""
    return REFERENCE_DIR / f"matlab_reference_{region}.npz"


def has_reference_bundle(region: str = "socal") -> bool:
    """Whether a MATLAB reference-output bundle is available for ``region``."""
    return reference_bundle_path(region).exists()


@dataclass
class ComparisonResult:
    """Outcome of comparing a Python result to a MATLAB reference bundle."""

    quantity: str
    passed: bool
    metric: float
    tolerance: float

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] {self.quantity}: metric={self.metric:.3e} "
            f"(tol={self.tolerance:.1e})"
        )


def compare_parameters(
    python_params: np.ndarray, reference_params: np.ndarray
) -> ComparisonResult:
    """Compare parameter point estimates at the documented relative tolerance."""
    rel = np.abs(python_params - reference_params) / np.maximum(
        np.abs(reference_params), 1e-12
    )
    worst = float(np.max(rel))
    tol = TOLERANCES["parameters_rel"]
    return ComparisonResult("parameters", worst <= tol, worst, tol)


def compare_log_likelihood(python_ll: float, reference_ll: float) -> ComparisonResult:
    """Compare log-likelihood at the documented absolute tolerance."""
    err = abs(python_ll - reference_ll)
    tol = TOLERANCES["log_likelihood_abs"]
    return ComparisonResult("log_likelihood", err <= tol, err, tol)
