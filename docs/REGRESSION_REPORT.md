# Regression Report

_Generated 2026-06-28 13:03 UTC_

## 1. Verification method

The MATLAB `ETASanisotropic` toolkit is the oracle. Its calibrated reference outputs are not in the supplied archive (only the catalogue table, which MATLAB stores as a class object that neither SciPy nor `pymatreader` can decode), so the runnable checkpoint is a parameter-recovery experiment plus the mathematical invariants every paper guarantees. The MATLAB-comparison tests are wired and skip cleanly until a reference-output bundle is dropped in `data/reference`.

## 2. Parameter recovery (synthetic oracle)

Catalogue: 1705 events simulated from known parameters, re-fit with 3 EM restarts.

| Parameter | Truth | Recovered | Rel. error |
|-----------|-------|-----------|-----------|
| K | 0.1000 | 0.1017 | 1.73% |
| alpha | 1.3000 | 1.1969 | 7.93% |
| c | 0.0150 | 0.0192 | 28.11% |
| p | 1.1800 | 1.2402 | 5.10% |
| D | 2.0000 | 2.1777 | 8.89% |
| gamma | 0.7000 | 0.9347 | 33.54% |
| q | 1.9000 | 2.0491 | 7.85% |
| b | 1.0000 | 0.9939 | 0.61% |

Final log-likelihood: **-18722.681** (6 iterations, converged).

## 3. Mathematical invariants

| Quantity | Result | Tolerance | Status |
|----------|--------|-----------|--------|
| temporal_normalisation | integral=1.000000 | see brief 3.3 | PASS |
| spatial_normalisation | integral=1.000000 | see brief 3.3 | PASS |
| magnitude_normalisation | integral=1.000000 | see brief 3.3 | PASS |
| probability_conservation | max_deviation=2.66e-15 | see brief 3.3 | PASS |
| likelihood_monotonicity | worst_step=1.46e-02 | see brief 3.3 | PASS |
| probability_conservation (max dev) | 2.66e-15 | 1e-10 | PASS |
| log_likelihood_monotonicity (worst step) | 1.46e-02 | >= -1e-6 | PASS |

## 4. MATLAB output comparison

_No MATLAB reference-output bundle present; comparison skipped. Drop `data/reference/matlab_reference_socal.npz` (schema in `tests/regression/matlab_reference.py`) to enable._

## 5. Documented tolerances (onboarding brief 3.3)

| Quantity | Tolerance |
|----------|-----------|
| Parameters {K, alpha, c, p, b} | 1e-6 relative |
| Log-likelihood | 1e-4 absolute |
| Background field mu(x,y) | 1e-4 relative per cell |
| rho_ij entries > 1e-6 | 1e-3 relative |
| Stochastic summary statistics | 5-10% on percentiles |
