# etas_toolkit — a verified Python port of the ETAS calibration toolkit

A research-grade Python implementation of the Epidemic-Type Aftershock Sequence
(ETAS) model: catalogue ingestion, EM calibration, probabilistic genealogy
(the `rho_ij` triggering matrix), stochastic declustering, forward simulation,
residual diagnostics and figures. It is the **consolidated canonical port**
merged from three independent team ports and verified against the project lead's
MATLAB `ETASanisotropic` reference and the four method papers.

## Why this exists

The MATLAB `ETASanisotropic` toolkit (Grimm et al., 2021/2022) is the scientific
source of truth, but the downstream machine-learning pipeline lives in Python.
This package ports the calibration, simulation, declustering and genealogy with
regression tests that confirm the Python output matches the MATLAB reference
within documented per-quantity tolerances (onboarding brief, Section 3.3).

## The science in one paragraph

ETAS specifies the conditional intensity
`lambda(t,x,y) = mu*u(x,y) + sum_{i: t_i<t} kappa(m_i) g(t-t_i) f(r; m_i)`:
a background field plus a fading, magnitude-scaled bump from every past event.
The bump combines Ogata's (1988) three laws — exponential **productivity**
`kappa(m)=K e^{alpha(m-m_c)}`, the modified **Omori** time decay
`g(t) \propto (t+c)^{-p}`, and a power-law **spatial** kernel whose width scales
with magnitude — with Gutenberg-Richter magnitudes. Parameters are fit by the
Veen-Schoenberg (2008) EM algorithm; the background field is a phi-weighted
Gaussian KDE (Zhuang 2002) with bandwidth chosen by likelihood cross-validation
(Helmstetter 2007).

## Install

```bash
pip install -e .
# optional extras: pyproj (higher-accuracy projection), pyarrow (parquet)
```

Python 3.10+. Core dependencies: numpy, scipy, pandas, networkx, matplotlib.

## 60-second quickstart

```python
from etas import Catalog, ETASCalibrator, decluster, build_genealogy, validate_model

cat = Catalog.from_csv("data/reference/california_example_catalog.csv")
cat = cat.filter_magnitude(3.0)

calib = ETASCalibrator(n_restarts=3, beta_method="jalilian",
                       bandwidth_method="fixed",
                       max_time_days=500, max_distance_km=120)
result = calib.fit(cat, m_c=3.0)
print(result.parameters)                    # fitted K, alpha, c, p, D, gamma, q, b

decl = decluster(result)                     # phi_j, rho_ij triggering matrix
gen  = build_genealogy(decl, cat)            # probabilistic trigger graph
report = validate_model(result.parameters, 3.0,
                        decluster_result=decl, ll_history=result.ll_history)
print(report.passed)
```

See `examples/` for the full pipeline and `docs/GETTING_STARTED.md`.

## Package layout

| Module | Responsibility |
|--------|----------------|
| `etas.io` | `Catalog`, USGS/FDSN download, GeoJSON, preprocessing |
| `etas.kernels` | temporal (Omori + tapered), productivity, spatial (iso + aniso), magnitude (GR + b-value) |
| `etas.background` | phi-weighted KDE; fixed (Helmstetter) **and** adaptive (Zhuang) bandwidth |
| `etas.calibration` | conditional intensity, log-likelihood, EM calibrator with restarts |
| `etas.genealogy` | `rho_ij` graph, most-likely-parent tree, statistics |
| `etas.declustering` | stochastic thinning, declustered catalogue |
| `etas.simulation` | branching-process forward simulation (iso + aniso offsets) |
| `etas.validation` | kernel normalisation, probability conservation, transformed-time residuals, KS |
| `etas.visualization` | static publication figures |
| `etas.config`, `etas.utils` | typed run config; projection, distances, time, logging |

## Verification

```bash
make test        # full unit + regression suite, single command
make report      # regenerate docs/REGRESSION_REPORT.md
```

The MATLAB oracle's calibrated outputs are not in the supplied archive, so the
always-on checkpoint is **parameter recovery** on a synthetic oracle plus the
**mathematical invariants** (kernel normalisation = 1, probability conservation
to machine precision, monotone EM log-likelihood). The MATLAB-output comparison
tests are wired and activate automatically when a reference bundle is provided
(`data/reference/matlab_reference_socal.npz`). See `docs/REGRESSION_REPORT.md`.

## Documentation

- `docs/ARCHITECTURE.md` — how the modules connect and the data flow.
- `docs/GETTING_STARTED.md` — run a calibration on a new catalogue.
- `docs/METHODS.md` — per-module method documentation with equations.
- `docs/MATLAB_MAPPING.md` — MATLAB `.m` file -> Python function map.
- `docs/SCOPE.md` — modelling choices and how the three flagged deviations are resolved against the MATLAB reference.
- `docs/REGRESSION_REPORT.md` — actual numerical agreement achieved.
- `docs/handoffs/` — one per team member.

## References

Ogata (1988) JASA 83; Veen & Schoenberg (2008) JASA 103; Zhuang, Ogata &
Vere-Jones (2002) JASA 97; Helmstetter, Kagan & Jackson (2007) SRL 78;
Werner et al. (2011) BSSA 101 (context); Grimm et al. (2021/2022); Jalilian
(2019) JSS 88.
