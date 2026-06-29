# Getting Started

Run a calibration on a new catalogue in five steps. Someone joining the project
should be able to onboard from this page alone.

## 1. Install

```bash
git clone <repo> && cd etas_toolkit
pip install -e .                 # core
pip install pyproj pyarrow       # optional: better projection, parquet I/O
make test                        # confirm the suite passes
```

## 2. Load and clean a catalogue

A catalogue needs `time`, `latitude`, `longitude`, `magnitude` columns. The
bundled California catalogue works out of the box:

```python
from etas import Catalog
cat = Catalog.from_csv("data/reference/california_example_catalog.csv")
cat = cat.filter_magnitude(3.0)          # keep m >= m_c
print(cat.head())
print(cat.bounds, cat.duration_days, "days")
```

Other sources:

```python
from etas.io.download import query_region, geojson_to_catalog
cat = query_region("socal", "1990-01-01", "2020-01-01", min_magnitude=3.0)  # USGS
```

## 3. Calibrate

```python
from etas import ETASCalibrator

calib = ETASCalibrator(
    n_restarts=5,                 # guards the non-convex likelihood
    tolerance=1e-6,
    beta_method="jalilian",       # matches the MATLAB reference b-value
    bandwidth_method="fixed",     # "fixed" (Helmstetter) or "adaptive" (Zhuang)
    max_time_days=500,            # trigger-pair cutoffs keep O(N^2) tractable
    max_distance_km=120,
)
result = calib.fit(cat, m_c=3.0)

print(result.parameters)          # K, alpha, c, p, D, gamma, q, b
print("logL =", result.log_likelihood, "converged =", result.converged)
result.parameters.save("fit_params.json")
```

Tuning tips: increase `n_restarts` if fits vary; widen the cutoffs for very
clustered catalogues; set `kde_bandwidth_km` to fix the background smoothing.

## 4. Decluster, genealogy, validate

```python
from etas import decluster, build_genealogy, validate_model
from etas.genealogy.genealogy import genealogy_statistics

decl = decluster(result)                         # phi_j, rho_ij, is_background
gen  = build_genealogy(decl, cat)                # trigger graph + parent tree
print(genealogy_statistics(gen))

report = validate_model(result.parameters, 3.0,
                        decluster_result=decl, ll_history=result.ll_history)
assert report.passed, report.details
```

The `rho_ij` triggering matrix (the key downstream feature) is
`decl.rho_matrix` — a SciPy CSR matrix where entry `(i, j)` is the probability
that event `i` triggered event `j`. Background probabilities are
`decl.background_probability`.

## 5. Simulate and plot

```python
from etas import simulate_catalog
from etas.utils.transforms import LocalProjection

proj = LocalProjection.from_points(cat.longitudes, cat.latitudes)
sim = simulate_catalog(result.parameters, duration_days=3650,
                       region_km=(-150, 150, -150, 150), projection=proj,
                       m_c=3.0, mu_total=result.mu_total, seed=0)
print(len(sim.catalog), "synthetic events")

from etas.visualization import static_plots
static_plots.plot_likelihood_convergence(result.ll_history)      # if matplotlib present
```

## Where to go next

- `docs/METHODS.md` — what each module computes and the equations behind it.
- `docs/ARCHITECTURE.md` — how the pieces connect.
- `docs/SCOPE.md` — modelling choices and resolved deviations.
- `examples/02_full_pipeline.py` — the whole flow end to end.
