## [0.2.0] - completeness estimation & stability safeguards

Makes the toolkit safe on arbitrary catalogues (including raw USGS pulls) by
removing every hard-coded completeness magnitude and adding guards against
supercritical fits.

- **New `etas.model.completeness`**: data-driven m_c estimators — `maxc`
  (maximum curvature), `mbs` (b-value stability), `gft` (goodness-of-fit),
  `ks` (KS distance) — plus `estimate_mc()` dispatcher and `validate_mc()`.
- **Calibrator**: `fit(cat, m_c="auto")` estimates and filters by m_c; a
  supplied float is validated against the data; warns on implausible b
  (outside 0.6-1.5) and on a supercritical fit (n>=1).
- **Simulation**: `simulate_catalog()` now refuses supercritical parameter sets
  with a clear `ValueError` instead of exhausting memory.
- **Validation**: `validate_model()` adds `branching_ratio_subcritical` and
  `b_value_plausible` checks.
- **Examples**: `00`/`03` estimate m_c from the data (MBS) instead of hard-coding.

## [0.1.0] - consolidated canonical port

Merged from three independent ports and verified against the MATLAB `ETASanisotropic` reference and the four method papers.

- Resolved the three flagged deviations (spatial gamma, numerical M-step, KDE bandwidth) against the MATLAB source; see docs/SCOPE.md.
- Added anisotropic kernel + offset sampling, tapered Omori, Jalilian beta, ParameterBounds, sparse rho_ij, fixed (Helmstetter) + adaptive (Zhuang) bandwidth.
- Restored interactive Plotly figures (optional `[viz]` extra).
- API-compat aliases: `query_usgs`, `Catalog.from_pandas`, `KDEBackground`, `parameters_from_config`, `ETASParameters.A/Mc`.
- Regression harness with MATLAB-ini loader, brief-3.3 tolerances, and parameter-recovery + invariant checkpoints.

# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
semantic versioning.

## [0.1.0] - 2026

### Added
- Initial public release.
- `io`: USGS/FDSN download with caching, `Catalog` container, preprocessing.
- `kernels`: normalised Omori, isotropic spatial, productivity, Gutenberg-Richter.
- `background`: weighted-KDE field with cross-validated bandwidth.
- `calibration`: EM (Veen-Schoenberg) estimator, intensity and exact log-likelihood.
- `declustering`: sparse `rho_ij` matrix, probabilities, stochastic thinning.
- `genealogy`: trigger graph, parent tree and statistics.
- `simulation`: exact branching-process forward simulation.
- `validation`: kernel-normalisation, probability-conservation and residual checks.
- `visualization`: static (matplotlib) and interactive (plotly) figures.
- `config`: typed, serialisable `ETASConfig`.
- Examples, CLI script, tutorial notebook, documentation and a test suite.
