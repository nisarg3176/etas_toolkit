# Scope & Deviations (resolved against the MATLAB reference)

This consolidated port is verified against the MATLAB `ETASanisotropic` toolkit
and the four method papers. An earlier verification memo flagged three places
where a draft port departed from a *literal* reading of the papers. Having now
read the MATLAB source, each is resolved below — two are not deviations from the
oracle at all, and the third is made explicit and configurable.

## Deviation 1 — spatial kernel carries a magnitude-scaling term `gamma`

**Status: faithful to the MATLAB reference; configurable.**
Veen & Schoenberg (2008) use a magnitude-independent aftershock zone. The MATLAB
reference does not: `set_modelFunctions.m` defines the spatial width as
`sigma(m) = D * exp(gamma*(m - Mc))`, i.e. larger quakes trigger over wider
areas (Grimm et al., 2021; Ogata, 1998; Zhuang, 2002). Our `spatial_kernel`
implements exactly the MATLAB inner form
`f_inn = 1 + (2*L*r + pi*r^2)/sigma(m)` with normalisation `(q-1)/sigma`.
Setting `gamma = 0` recovers the V&S magnitude-independent kernel exactly, and
setting the rupture half-length `L = 0` gives the pure isotropic limit used in
the likelihood. So the toolkit *is* the MATLAB model, with V&S available as a
special case.

## Deviation 2 — M-step maximises numerically rather than via V&S closed forms

**Status: faithful to the MATLAB reference.**
The single biggest item in the memo. The MATLAB reference does **not** use
Veen & Schoenberg's partial-information closed-form M-step. `fit_etasModel.m`
runs a quasi-Newton optimiser, `optimize_davidsonFletcherPowell.m`, over the
negative log-likelihood assembled by `estimate_loglikEtas.m`. Our calibrator
mirrors this: the E-step responsibilities are Zhuang eq. (9)/(11), `mu` and `K`
are closed-form, and the remaining kernel parameters `(alpha, c, p, D, gamma,
q)` are obtained by bounded numerical maximisation of the same Q-function (we use
L-BFGS-B; MATLAB uses DFP — both are quasi-Newton hill-climbers on the identical
objective). The numerical M-step is therefore the correct port, not a deviation.

## Deviation 3 — KDE bandwidth policy

**Status: resolved — both policies implemented and selectable.**
The memo noted a draft used a single cross-validated bandwidth (Helmstetter)
while a docstring claimed Zhuang's adaptive bandwidth. Both are now provided in
`etas.background.kde` and chosen per fit via `bandwidth_method`:

- `"fixed"` — one leave-one-out cross-validated bandwidth for the whole field
  (Helmstetter, Kagan & Jackson, 2007). Default.
- `"adaptive"` — a per-event bandwidth equal to the distance to the `n_p`-th
  nearest neighbour (Zhuang, Ogata & Vere-Jones, 2002), via
  `nearest_neighbour_bandwidths`.

Docstrings now state precisely which estimator is in use.

## Other modelling notes

- **Beta / b-value.** `beta_method="jalilian"` (default) reproduces the MATLAB
  `estimate_beta.m` estimator `beta = N / sum(m_i - Mc)`. `tinti` and
  `b_positive` estimators are also available for incompleteness-robust work.
- **Compensator.** The spatial integral of the triggering term is taken as one
  (full-plane normalisation); polygon edge effects, which MATLAB handles with its
  iso/aniso spatial-integral precomputation, are neglected in the core
  likelihood and can be added per region if required.
- **Residual compensator** in the diagnostics is trapezoidal, as documented in
  `validation/validate.py` — a diagnostic, not part of the fit.
- **ETASI / short-term incompleteness and full anisotropic polygon integrals**
  from the MATLAB toolkit are out of scope for the core calibration port (they
  are flagged here and in `docs/MATLAB_MAPPING.md` as not-yet-ported), but the
  anisotropic spatial *kernel and offset sampling* are implemented.

## Flat-likelihood caveat (recovery accuracy)

Per Veen & Schoenberg (2008, Fig. 4), the ETAS likelihood is very flat in `c`
and the spatial scaling. On a single modest synthetic catalogue, `c` and `gamma`
recover less tightly than `K`, `alpha`, `p`, `q`, `b` (see
`docs/REGRESSION_REPORT.md`). This is a property of the model, not a port bug;
multiple restarts and larger catalogues tighten it, and the invariants hold to
machine precision regardless.
