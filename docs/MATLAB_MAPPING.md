# MATLAB -> Python mapping

How the `ETASanisotropic` MATLAB source maps onto this port. The MATLAB toolkit
spreads each operation across many one-function files; the Python port
consolidates them into vectorised modules. "Ported" = reproduced in the Python
core; "Not ported" = present in MATLAB but out of scope for the calibration /
simulation / declustering / genealogy deliverable (flagged in `docs/SCOPE.md`).

## Kernels & model functions

| MATLAB | Python | Status |
|--------|--------|--------|
| `set_modelFunctions.m` (spatial inner + factor) | `etas.kernels.spatial.spatial_kernel` | Ported |
| `set_modelFunctions.m` (productivity `A exp(alpha(m-Mc))`) | `etas.kernels.productivity.productivity` | Ported |
| `set_modelFunctions.m` (temporal `t+c`, Omori) | `etas.kernels.temporal.omori_kernel` | Ported |
| `extract_paramETASvalues.m` | `etas.model.parameters.ETASParameters` (`to_array`/`from_array`) | Ported |
| `estimate_beta.m` (Jalilian MLE) | `etas.kernels.magnitude.estimate_beta_jalilian` | Ported |
| `sample_magnitudesByGR.m` | `etas.kernels.magnitude.simulate_magnitudes` | Ported |
| anisotropic spatial form (Grimm 2021) | `etas.kernels.spatial.anisotropic_spatial_kernel` | Ported |

## Likelihood & optimisation

| MATLAB | Python | Status |
|--------|--------|--------|
| `estimate_eventRates.m`, `compute_singleEventRate.m` | `etas.calibration.intensity.intensity_at_events` | Ported |
| `estimate_loglikEtas.m` | `etas.calibration.intensity.log_likelihood` | Ported |
| `estimate_temporalIntegral.m` | `etas.kernels.temporal.omori_integral` | Ported |
| `estimate_loglikIntegral.m` (compensator) | `etas.calibration.intensity.expected_integral` | Ported |
| `fit_etasModel.m` (EM driver) | `etas.calibration.em.ETASCalibrator.fit` | Ported |
| `optimize_davidsonFletcherPowell.m` (quasi-Newton M-step) | L-BFGS-B in `ETASCalibrator._update_trigger_params` | Ported (equivalent optimiser) |
| `estimate_backgrProbabilities.m` (E-step) | E-step in `ETASCalibrator._run_em` (`rho`, `phi`) | Ported |
| `compute_*SpatialIntegr.m` (polygon edge integrals) | full-plane normalisation | Not ported (edge effects neglected) |
| `estimate_loglikEtasIncomplete.m` (ETASI) | — | Not ported (short-term incompleteness) |

## Background field

| MATLAB | Python | Status |
|--------|--------|--------|
| `precompute_backgrSpatDistr.m`, `compute_backgrIntegral.m` | `etas.background.kde.estimate_background_field` | Ported |
| fixed bandwidth (Helmstetter) | `cross_validate_bandwidth` / `select_bandwidth("fixed")` | Ported |
| adaptive bandwidth (Zhuang) | `nearest_neighbour_bandwidths` / `select_bandwidth("adaptive")` | Ported |

## Declustering & genealogy

| MATLAB | Python | Status |
|--------|--------|--------|
| `main_declustering.m`, `evaluate_triggRelationsETAS.m` | `etas.declustering.decluster` | Ported |
| stochastic thinning | `etas.declustering.stochastic_decluster` | Ported |
| `track_multiGenerationCluster.m`, `traceBack_branchingTree.m` | `etas.genealogy.build_genealogy` (+ parent tree) | Ported |
| `update_clusterStatistics.m` | `etas.genealogy.genealogy_statistics` | Ported |

## Simulation

| MATLAB | Python | Status |
|--------|--------|--------|
| `simulate_synthCatalogs.m`, `simulate_synthEventSets.m` | `etas.simulation.simulate_catalog` | Ported |
| `sample_numberOfAftershocks.m` | Poisson offspring draw in `simulate_catalog` | Ported |
| `sample_aftershockTimes.m` | `etas.kernels.temporal.simulate_omori_times` | Ported |
| `sample_spaceIso.m` | `etas.kernels.spatial.simulate_spatial_offsets` | Ported |
| `sample_spaceAniso.m` | `etas.kernels.spatial.simulate_anisotropic_offsets` | Ported |
| `sample_spaceBackground.m` | background sampling in `simulate_catalog` | Ported |

## Geometry & I/O

| MATLAB | Python | Status |
|--------|--------|--------|
| `compute_conversionsLonLat2XY.m`, `convert_lonlat2xy.m` | `etas.utils.transforms.LocalProjection` | Ported |
| `getDistance.m`, `get_dist2line.m` | `etas.utils.distances` | Ported |
| `compile_catalog4etas.m`, `filter_origCatalog.m` | `etas.io.catalog`, `etas.io.preprocess` | Ported |
| analysis/plot `.m` files (`plot_*`) | `etas.visualization.static_plots` | Partially ported (core figures) |
