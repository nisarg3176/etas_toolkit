# Handoff — Member A (Calibration core)

**Modules owned:** `etas.kernels.*`, `etas.calibration.*`, `etas.model.parameters`.

**Where the code lives:** triggering kernels in `etas/kernels/`; conditional
intensity, log-likelihood and the compensator in
`etas/calibration/intensity.py`; the EM driver in `etas/calibration/em.py`;
parameter container and optimiser bounds in `etas/model/parameters.py`.

**What is verified:**
- Temporal, spatial and magnitude kernels integrate to 1.0 (unit tests in
  `tests/test_kernels.py`, and `validate_model`).
- Observed-data log-likelihood rises monotonically across EM iterations
  (`test_log_likelihood_monotonic`).
- Parameter recovery within a few percent on a synthetic oracle
  (`test_parameter_recovery`); `K, alpha, p, q, b` tight, `c, gamma` looser by
  design (flat likelihood, V&S Fig. 4).

**Design decisions:**
- Spatial kernel uses the MATLAB `set_modelFunctions.m` form
  `(q-1)/sigma (1+pi r^2/sigma)^{-q}` so the port matches the oracle, not the
  textbook Ogata-1998 normalisation. `gamma=0` recovers V&S.
- M-step is numerical (L-BFGS-B over the Q-function, closed-form `K`/`mu`),
  matching MATLAB's DFP optimiser rather than V&S partial-information formulas
  (see `docs/SCOPE.md`, deviation 2).
- Parameters optimised in `(alpha, log10 c, p, log10 D, gamma, q)` to keep `c`
  and `D` positive and well-scaled.

**Open / uncertain:**
- Polygon edge effects in the spatial compensator are neglected (full-plane
  normalisation); add per-region integral if Italy needs it.
- ETASI short-term incompleteness not ported.
