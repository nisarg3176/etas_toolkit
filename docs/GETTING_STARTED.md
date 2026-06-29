# Getting Started

This page takes you from a fresh checkout to a complete ETAS run on a catalogue
of your choice. Someone joining the project should be able to onboard from here
alone.

## 1. Install

```bash
git clone <repo> && cd etas_toolkit
pip install -e .                 # core
pip install pyproj pyarrow       # optional: better projection, Parquet I/O
make test                        # confirm the suite passes
```

Requires Python 3.10 or newer.

## 2. Run the whole pipeline with one command

The fastest path is `run_pipeline.py`. Point it at a catalogue and it runs every
stage and writes the results to `etas_outputs/<catalogue-name>/`:

```bash
python run_pipeline.py --catalog data/reference/california_example_catalog.csv
```

What it does, in order: load the catalogue, estimate the completeness magnitude,
calibrate ETAS, decluster, build the genealogy, validate the fit, simulate a
synthetic catalogue if the fit is subcritical, draw the figures, and write the
JSON/CSV summaries.

The completeness magnitude is estimated automatically by default. To set it
yourself or change the estimator:

```bash
python run_pipeline.py --catalog data/reference/california_example_catalog.csv --mc 3.6
python run_pipeline.py --catalog data/reference/california_example_catalog.csv --mc auto --mc-method mbs
```

A config file controls everything else (downloading, simulation length, output
formats):

```bash
python run_pipeline.py --config example_config.yaml
```

In `example_config.yaml`, `completeness_magnitude: null` means estimate it from
the data, and the spatial bounds default to the whole globe, so the same config
works for any region once you set the bounds.

## 3. Get a catalogue for a new region

Use `download_catalog.py`. The interactive mode asks simple questions:

```bash
python download_catalog.py
```

Or name a region / give bounds directly:

```bash
python download_catalog.py --region nepal --start 2010-01-01 --end 2020-01-01 \
    --min-mag 3.0 --output data/nepal.csv

python download_catalog.py --start 2010-01-01 --end 2020-01-01 \
    --min-lat 26 --max-lat 31 --min-lon 80 --max-lon 88.5 \
    --min-mag 3.0 --output data/nepal.csv
```

`--list-regions` shows the built-in regions; `--dry-run` previews the request
without downloading. When it finishes it prints the exact `run_pipeline.py`
command to use next.

## 4. Driving the steps from Python

If you want control over individual stages rather than the one-command pipeline:

```python
from etas import Catalog, ETASCalibrator, decluster, build_genealogy, validate_model
from etas.genealogy.genealogy import genealogy_statistics

cat = Catalog.from_csv("data/reference/california_example_catalog.csv")
print(cat.bounds, cat.duration_days, "days")

calib = ETASCalibrator(
    n_restarts=5,                 # guards the non-convex likelihood
    tolerance=1e-6,
    beta_method="jalilian",       # matches the MATLAB reference b-value
    bandwidth_method="fixed",     # "fixed" (cross-validated) or "adaptive"
    max_time_days=500,            # trigger-pair cutoffs; default 500 / 120
    max_distance_km=120,
)
result = calib.fit(cat, m_c="auto")     # or a float, e.g. m_c=3.6
print(result.parameters)                # mu, K, alpha, c, p, D, gamma, q, b
print("logL =", result.log_likelihood, "converged =", result.converged)

decl = decluster(result)                # phi_j, rho_ij, is_background
gen = build_genealogy(decl, cat)
print(genealogy_statistics(gen))

report = validate_model(result.parameters, result.parameters.m_ref,
                        decluster_result=decl, ll_history=result.ll_history)
assert report.passed, report.details
```

The `rho_ij` triggering matrix — the key downstream feature — is
`decl.rho_matrix`, a SciPy sparse matrix whose entry `(i, j)` is the probability
that event `i` triggered event `j`. Per-event background probabilities are in
`decl.background_probability`.

Tuning notes: raise `n_restarts` if fits vary between runs; set
`kde_bandwidth_km` to fix the background smoothing instead of cross-validating;
set `max_time_days`/`max_distance_km` to `None` to use all causal pairs (slower,
exact).

## 5. Simulate from a fitted model

```python
from etas import simulate_from_result
sim = simulate_from_result(result, duration_days=3650, m_c=result.parameters.m_ref, seed=0)
print(len(sim.catalog), "synthetic events")
```

`simulate_from_result` reads the region, background field and completeness
straight from the calibration result, so you do not need to set up a projection
or region box by hand. Simulation is refused when the fitted process is
supercritical (branching ratio >= 1), which usually means the completeness
magnitude is too low; raise it or let it be estimated automatically.

## Where to go next

- `docs/METHODS.md` — what each module computes and the equations behind it.
- `docs/ARCHITECTURE.md` — how the pieces connect.
- `docs/SCOPE.md` — modelling choices and resolved deviations.
- `examples/03_full_pipeline.py` — the whole flow end to end, step by step.
- `examples/00_offline_pipeline.py` — a calibration on the bundled catalogue,
  no network needed.
