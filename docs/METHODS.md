# Per-Module Method Documentation

Scientific reference for each module: what it computes and the governing
equations. Notation: `m_c` completeness magnitude, `m_ref` reference magnitude
(usually `m_c`), `T` window length, `u(x,y)` normalised background density.

## etas.kernels.productivity
Expected direct offspring of a source of magnitude `m`:
`kappa(m) = K * exp(alpha*(m - m_ref))` (Ogata 1988). Because the temporal and
spatial kernels are unit-normalised, `kappa` *is* the branching productivity.
`productivity_grad_params` gives analytic `d kappa/dK`, `d kappa/d alpha`.

## etas.kernels.temporal
Normalised modified Omori-Utsu density
`g(t) = (p-1) c^{p-1} / (t+c)^p`, `t >= 0`, `p > 1`, integrating to one.
`omori_integral(t0,t1)` returns `G(t1)-G(t0)` with `G(t)=1-(c/(t+c))^{p-1}`
(temporal window correction; MATLAB `estimate_temporalIntegral.m`).
`simulate_omori_times` inverts `G`. `tapered_omori_kernel` adds an exponential
taper `exp(-t/tau)` for finite-duration sequences.

## etas.kernels.spatial
MATLAB-faithful isotropic density
`f(r;m) = (q-1)/sigma * (1 + pi r^2/sigma)^{-q}`,
`sigma(m) = D exp(gamma (m - m_ref))`, integrating to one over the plane
(`gamma=0` -> magnitude-independent V&S kernel; the optional `2 L r` cross-term
matches MATLAB's rupture-extent form). `anisotropic_spatial_kernel` elongates the
cloud along strike by an aspect ratio (Grimm 2021). `simulate_spatial_offsets`
inverts the radial CDF `F(r)=1-(1+pi r^2/sigma)^{1-q}`.

## etas.kernels.magnitude
Gutenberg-Richter marks: `P(M>=m)=exp(-beta(m-m_c))`, `beta=b ln10`.
Estimators: `estimate_beta_jalilian` (`beta=N/sum(m_i-m_c)`, the MATLAB
reference), `estimate_beta_tinti` (binned MLE), `estimate_beta_positive`
(van der Elst 2021, incompleteness-robust). `simulate_magnitudes` draws from the
(optionally truncated) GR law.

## etas.background.kde
Phi-weighted Gaussian KDE of the background field:
`u_hat(x,y) = sum_j phi_j * N((x,y);(x_j,y_j),h) / sum_j phi_j`, integrating to
one. `cross_validate_bandwidth` maximises the weighted leave-one-out
log-likelihood `sum_j phi_j log u_{-j}(x_j,y_j)` (Helmstetter 2007).
`nearest_neighbour_bandwidths` gives the Zhuang (2002) per-event adaptive
bandwidth (distance to the `n_p`-th neighbour). `select_bandwidth` dispatches.

## etas.calibration.intensity
Conditional intensity
`lambda(t_j) = mu u_j + sum_{i:t_i<t_j} kappa(m_i) g(t_j-t_i) f(r_{ij};m_i)`.
`build_trigger_pairs` enumerates causal pairs once (optional cutoffs).
`log_likelihood = sum_j log lambda_j - (mu T + sum_i kappa(m_i) G_i)`
(Ogata 1988; MATLAB `estimate_loglikEtas.m`). `expected_q` is the EM Q-function.

## etas.calibration.em
The Veen-Schoenberg (2008) EM loop. **E-step**: `rho_ij = g_ij/lambda_j`
(Zhuang eq. 9), `phi_j = mu u_j/lambda_j` (eq. 11). **M-step**: closed-form `mu`
and `K`; phi-weighted KDE for the background; bounded numerical maximisation of
the Q-function over `(alpha,c,p,D,gamma,q)` — the analogue of MATLAB's DFP
optimiser. Multiple restarts handle non-convexity; the observed-data
log-likelihood increases monotonically.

## etas.declustering.decluster
Turns a fit into a `DeclusteringResult`: background probabilities `phi_j`, the
sparse `rho_ij` matrix, per-event most-likely parent, and (via
`stochastic_decluster`) a thinned background catalogue by keeping each event with
probability `phi_j` (Zhuang 2002). Conservation `phi_j + sum_i rho_ij = 1` holds
to machine precision.

## etas.genealogy.genealogy
Builds the probabilistic trigger graph (a weighted DAG with edge weights
`rho_ij`), the most-likely-parent tree, expected productivity (row sums of
`rho`), branching generation and family sizes. `compute_genealogy` is the
one-call wrapper; `genealogy_statistics` summarises.

## etas.simulation.simulate
Branching-process forward simulation: Poisson(`mu_total*T`) immigrants placed by
the background field (or uniformly), then for each event Poisson(`kappa(m)`)
offspring with Omori waiting times, GR magnitudes and spatial offsets (iso or
aniso), recursed to `max_generations`. Returns a `SimulatedCatalog` with full
ancestry.

## etas.validation.validate
Independent invariants: kernel normalisations integrate to one
(`check_*_normalisation`), probability conservation
(`check_probability_conservation`), EM monotonicity
(`check_likelihood_monotonicity`), transformed-time residuals
`tau_i = Lambda(t_i)` with a Kolmogorov-Smirnov uniformity test
(Ogata 1988, Sec. 3.3). `validate_model` runs the battery.

## etas.utils
`transforms.LocalProjection` — azimuthal-equidistant lon/lat<->km (NumPy
fallback or pyproj). `distances` — pairwise/great-circle distances.
`timeconv` — datetime<->decimal days. `logging` — package logger.

## etas.config
Typed, serialisable run configuration (`ETASConfig` and sub-configs) with
YAML/JSON round-trip via `load_config`.
