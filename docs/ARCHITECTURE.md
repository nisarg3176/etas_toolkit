# Architecture Guide

The package follows the same workflow order as the MATLAB `ETASanisotropic`
reference, consolidating its many single-function `.m` files into a small number
of vectorised, NumPy-first Python modules.

## Data flow

```
   Catalog (io)                      raw events -> validated, time-ordered table
        |
        v
   LocalProjection (utils)           lon/lat -> planar km (AEQD, MATLAB-style)
        |
        v
   build_trigger_pairs (calibration) enumerate causal (i->j) pairs once
        |
        v
   +-------------------- EM loop (calibration.em) --------------------+
   |  E-step: rho_ij = g_ij / lambda_j   (Zhuang eq. 9)               |
   |          phi_j  = mu*u_j / lambda_j (Zhuang eq. 11)              |
   |  M-step: background  -> phi-weighted KDE + mu      (background)  |
   |          triggering  -> numerical max of Q over (alpha,c,p,     |
   |                         D,gamma,q); closed-form K  (kernels)     |
   |  monotone observed-data log-likelihood checked each iteration   |
   +-----------------------------------------------------------------+
        |
        v
   CalibrationResult ---> decluster (declustering)  -> phi_j, rho_ij, thinning
                     ---> build_genealogy (genealogy)-> trigger graph, parent tree
                     ---> simulate_catalog (simulation) -> synthetic catalogues
                     ---> validate_model (validation) -> normalisation, residuals
                     ---> static_plots (visualization) -> figures
```

## The five stages (MATLAB parity)

1. **Catalogue ingestion** normalises event metadata into `Catalog`
   (cf. `compile_catalog4etas.m`, `compute_conversionsLonLat2XY.m`).
2. **Background estimation** builds a phi-weighted Gaussian KDE rate from the
   current background probabilities (cf. `precompute_backgrSpatDistr.m`,
   `estimate_backgrProbabilities.m`).
3. **Genealogy** computes per-pair triggering rates and normalises parent/child
   probabilities (cf. `estimate_eventRates.m`, `compute_singleEventRate.m`).
4. **Calibration** alternates the E-step (genealogy + background updates) with
   an M-step that numerically maximises the log-likelihood, exactly as MATLAB's
   `fit_etasModel.m` drives `optimize_davidsonFletcherPowell.m` over
   `estimate_loglikEtas.m`.
5. **Declustering / simulation** sample or report background and triggering
   classifications and generate offspring recursively (cf. `main_declustering.m`,
   `simulate_synthCatalogs.m`, `sample_aftershock*`).

## Key data structures

- `Catalog` — a validated pandas table with a decimal-day `days` column and a
  reference epoch; lossless round-trips to CSV/Parquet/NPZ and a MATLAB-style
  table view (`as_matlab_table`).
- `EventGeometry` / `TriggerPairs` — flat NumPy arrays of event coordinates and
  of every causal pair; built once and reused across all EM iterations.
- `ETASParameters` / `ParameterBounds` — the eight free parameters plus `b` and
  `m_ref`, with array (de)serialisation, branching-ratio and optimiser bounds.
- `BackgroundField` — a phi-weighted Gaussian KDE supporting a scalar (fixed)
  or per-event (adaptive) bandwidth.
- `CalibrationResult` — parameters, background field, log-likelihood history,
  responsibilities `rho_ij`, background probabilities `phi_j`, geometry/pairs.
- `GenealogyGraph` — a `networkx` weighted DAG plus the most-likely-parent tree
  and summary statistics.

## Design choices

- **Pandas-first** at the boundaries (catalogues, edge tables), **NumPy-first**
  in the numerical core (pairs, kernels, likelihood) for speed.
- **Trigger-pair sparsification** via optional time/distance cutoffs keeps the
  O(N^2) pair enumeration tractable on regional catalogues without materially
  changing the intensity (the kernels decay quickly).
- **Numerical M-step**, matching the MATLAB reference, which optimises the
  log-likelihood with a quasi-Newton method rather than closed forms.
- **Pluggable bandwidth policy** (`fixed` Helmstetter CV vs `adaptive` Zhuang
  n_p), selectable per fit.
