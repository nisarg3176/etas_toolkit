# etas_toolkit

A Python implementation of the Epidemic-Type Aftershock Sequence (ETAS) model
for earthquake catalogues. It covers the full workflow: reading a catalogue,
estimating the completeness magnitude, calibrating the ETAS parameters with an
EM algorithm, separating background from triggered seismicity (declustering),
reconstructing the probabilistic triggering graph, simulating synthetic
catalogues, validating the fitted model, and producing figures and summary
files.

This is a Python port of the project lead's MATLAB `ETASanisotropic` toolkit,
which remains the scientific reference. The port exists because the downstream
machine-learning work (a neural correction on top of an ETAS baseline) runs in
Python, and keeping the calibration in MATLAB would mean maintaining a
serialization bridge between the two. The calibration, simulation, declustering
and genealogy code is the part that was ported; the regression tests check the
Python output against the MATLAB reference within fixed numerical tolerances.

The implementation follows four papers: Ogata (1988) for the model, Veen &
Schoenberg (2008) for the EM calibration, Zhuang, Ogata & Vere-Jones (2002) for
the declustering and the `rho_ij` triggering matrix, and Helmstetter, Kagan &
Jackson (2007) for the cross-validated KDE background field.

## The model

ETAS describes the rate of earthquakes at time `t` and location `(x, y)` as a
background term plus a contribution from every earlier event:

```
lambda(t, x, y) = mu * u(x, y)  +  sum over past events i of
                  kappa(m_i) * g(t - t_i) * f(distance ; m_i)
```

The three triggering factors are:

- **Productivity** `kappa(m) = K * exp(alpha * (m - m_ref))` — larger events
  trigger more aftershocks.
- **Omori time decay** `g(t) = (p - 1) * c^(p-1) / (t + c)^p` — aftershock rate
  falls off as a power law in time.
- **Spatial decay** `f` — a normalised power-law kernel whose width scales with
  magnitude, `sigma(m) = D * exp(gamma * (m - m_ref))`.

Magnitudes follow the Gutenberg-Richter law with slope `b` (so
`beta = b * ln 10`). The parameters `{mu, K, alpha, c, p, D, gamma, q, b}` are
fit by the Veen-Schoenberg EM algorithm. The background field `u(x, y)` is a
Gaussian kernel density estimate weighted by each event's background
probability, with the bandwidth chosen by leave-one-out likelihood
cross-validation.

## Installation

```bash
pip install -e .
```

Requires Python 3.10 or newer. Core dependencies: numpy, scipy, pandas,
networkx, matplotlib. Optional: pyarrow (for Parquet catalogues), pyproj
(for higher-accuracy map projection).

## Running the full pipeline

The simplest way to run everything is `run_pipeline.py`. Give it a catalogue and
it runs the whole workflow and writes the results to a folder named after the
file:

```bash
python run_pipeline.py --catalog data/nepal.csv
```

This loads the catalogue, estimates the completeness magnitude, calibrates ETAS,
declusters, builds the genealogy, validates the fit, simulates a synthetic
catalogue (only if the fit is subcritical), draws the figures, and writes the
summary files to `etas_outputs/nepal/`.

The completeness magnitude is estimated automatically by default. To pin a known
value instead, or to choose the estimator:

```bash
python run_pipeline.py --catalog data/nepal.csv --mc 4.2
python run_pipeline.py --catalog data/nepal.csv --mc auto --mc-method mbs
```

For a fully configured run (downloading the catalogue, simulation settings,
output formats, etc.), use a config file:

```bash
python run_pipeline.py --config example_config.yaml
```

`example_config.yaml` is region-neutral: the spatial bounds default to the whole
globe and `completeness_magnitude: null` means the completeness is estimated
from the data. Change the bounds and the same workflow runs for any region.

### Downloading a catalogue

`download_catalog.py` fetches catalogues from USGS (or an FDSN service) for any
region. The easiest mode is interactive — run it with no arguments and answer
the prompts:

```bash
python download_catalog.py
```

You can also name a built-in region, or give explicit bounds:

```bash
# built-in region (see --list-regions for the full list)
python download_catalog.py --region india --start 2010-01-01 --end 2020-01-01 \
    --min-mag 3.0 --output data/india.csv

# explicit latitude/longitude box
python download_catalog.py --start 2010-01-01 --end 2020-01-01 \
    --min-lat 8 --max-lat 37 --min-lon 68 --max-lon 98 \
    --min-mag 3.0 --output data/india.csv
```

Add `--dry-run` to preview the request without downloading.

## Using the library directly

If you want to drive the steps yourself rather than through `run_pipeline.py`:

```python
from etas import Catalog, ETASCalibrator, decluster, build_genealogy, validate_model

catalog = Catalog.from_csv("data/reference/california_example_catalog.csv")

calibrator = ETASCalibrator(n_restarts=3, max_time_days=500, max_distance_km=120)
result = calibrator.fit(catalog, m_c="auto")     # or pass a float, e.g. m_c=3.6
print(result.parameters)                          # mu, K, alpha, c, p, D, gamma, q, b

decl = decluster(result)                           # phi_j and the rho_ij matrix
gen = build_genealogy(decl, catalog)               # probabilistic triggering graph
report = validate_model(result.parameters, result.parameters.m_ref,
                        decluster_result=decl, ll_history=result.ll_history)
print(report.passed)
```

`m_c="auto"` estimates the completeness from the data; pass a float to use a
known value, or a method name (`"maxc"`, `"mbs"`, `"gft"`, `"ks"`) to pick the
estimator. `max_time_days` and `max_distance_km` drop negligible far-apart
trigger pairs; they default to 500 days and 120 km, which keeps calibration on
large catalogues fast without meaningfully changing the fit. Set them to `None`
to use all causal pairs.

## What the pipeline writes

`run_pipeline.py` derives the output directory from the catalogue filename, so
runs on different catalogues never overwrite each other. Each run directory
contains:

| File | Contents |
|------|----------|
| `parameters.json` | Fitted ETAS parameters and the b-value. |
| `declustering.csv` | Per-event background probability and triggering info. |
| `simulated_catalog.csv` | Synthetic catalogue (only if the fit is subcritical). |
| `catalog_statistics.json` | Event counts, magnitude range, duration, and the completeness magnitude used (with its source and estimator). |
| `validation_report.json` | The validation checks, plus the completeness magnitude and how it was set. |
| `genealogy_summary.json` | Roots, generation depth, family sizes, expected background count. |
| `simulation_summary.json` | Simulated counts and branching ratio, or the reason simulation was skipped. |
| `config_used.json` | The exact configuration the run used. |
| `figures/` | Catalogue map, frequency-magnitude plot, EM convergence, declustered map, and observed-vs-simulated comparison. |

The same completeness magnitude flows through every stage, and the figures are
rebuilt from the current catalogue and fit on each run (there is no figure or
result caching, so different catalogues always produce different figures).

## Package layout

| Module | Responsibility |
|--------|----------------|
| `etas.io` | `Catalog` container, USGS/FDSN download, preprocessing. |
| `etas.kernels` | Omori (temporal), productivity, spatial (isotropic and anisotropic), Gutenberg-Richter magnitude and b-value. |
| `etas.background` | Background-probability-weighted Gaussian KDE; fixed (cross-validated) and adaptive bandwidth. |
| `etas.calibration` | Conditional intensity, log-likelihood, the EM calibrator with restarts. |
| `etas.declustering` | Stochastic thinning and the declustered catalogue. |
| `etas.genealogy` | The `rho_ij` triggering graph, most-likely-parent tree, statistics. |
| `etas.simulation` | Branching-process forward simulation. |
| `etas.validation` | Kernel normalisation, probability conservation, transformed-time residual diagnostics. |
| `etas.visualization` | Static figures. |
| `etas.model` | Parameter container, bounds, completeness estimators. |
| `etas.config`, `etas.utils` | Run configuration; projection, distance, time and logging helpers. |

## Tests and verification

```bash
make test        # full unit and regression suite
make report      # regenerate docs/REGRESSION_REPORT.md
```

The always-on tests cover two things: parameter recovery (fit a synthetic
catalogue generated from known parameters and check they are recovered) and the
mathematical invariants the papers require — the kernels integrate to one,
the background and triggering probabilities sum to one for each event, and the
EM log-likelihood is non-decreasing.

The tests that compare directly against the MATLAB calibrated outputs are
included but skip automatically until a reference bundle
(`data/reference/matlab_reference_socal.npz`) is provided by the project lead.
Until that bundle is present, the suite verifies the model invariants and
recovery rather than MATLAB-equivalence. The numerical tolerances follow the
onboarding brief: relative error below 1e-6 for the parameters, 1e-4 absolute
for the log-likelihood, 1e-4 per cell for the background field, 1e-3 for
`rho_ij` entries, and 5-10% for stochastic summary statistics. See
`docs/REGRESSION_REPORT.md` for the agreement actually achieved.

## Documentation

- `docs/GETTING_STARTED.md` — running a calibration on a new catalogue.
- `docs/ARCHITECTURE.md` — how the modules connect and the data flow.
- `docs/METHODS.md` — per-module documentation with the equations.
- `docs/MATH_APPENDIX.md` — full equation reference and notation.
- `docs/MATLAB_MAPPING.md` — MATLAB file to Python function map.
- `docs/SCOPE.md` — modelling choices and how flagged deviations were resolved.
- `docs/COMPLETENESS.md` — completeness-magnitude estimation.
- `docs/REGRESSION_REPORT.md` — numerical agreement with the reference.
- `docs/HANDOFF.md` — design decisions, verification status, and open items.

## References

- Ogata, Y. (1988). Statistical models for earthquake occurrences and residual
  analysis for point processes. *JASA* 83(401), 9-27.
- Veen, A. and Schoenberg, F. P. (2008). Estimation of space-time branching
  process models in seismology using an EM-type algorithm. *JASA* 103(482),
  614-624.
- Zhuang, J., Ogata, Y. and Vere-Jones, D. (2002). Stochastic declustering of
  space-time earthquake occurrences. *JASA* 97(458), 369-380.
- Helmstetter, A., Kagan, Y. Y. and Jackson, D. D. (2007). High-resolution
  time-independent grid-based forecast for M >= 5 earthquakes in California.
  *SRL* 78(1), 78-86.
- Werner, M. J., Helmstetter, A., Jackson, D. D. and Kagan, Y. Y. (2011).
  High-resolution long-term and short-term earthquake forecasts for California.
  *BSSA* 101(4), 1630-1648 (context for downstream evaluation).

## Status

This repository is internal to the research group and is the working ETAS
toolkit for the project. The calibration, simulation, declustering and genealogy
are ported and tested against the model invariants; MATLAB-equivalence
verification activates once the reference bundle is supplied.
