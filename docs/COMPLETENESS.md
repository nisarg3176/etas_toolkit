# Completeness magnitude (`m_c`) and the safe calibration workflow

`m_c` is the lowest magnitude above which a catalogue is complete. It is a
property of the recording network and the time/region, so it **must be estimated
per catalogue, never hard-coded**. An `m_c` set below the true completeness
makes the b-value estimator divide by a partly empty magnitude range, which
underestimates `b`, can push `alpha >= beta`, and yields a *supercritical*
process whose simulation never terminates.

## The workflow (built into the toolkit)

```
Input catalogue
      │
      ▼
estimate_mc(magnitudes, method=...)      # etas.model.completeness
      │   (or validate_mc(mags, user_mc) if you supply one)
      ▼
catalog.filter_magnitude(m_c)
      │
      ▼
ETASCalibrator().fit(cat, m_c=m_c)       # warns on implausible b / supercritical
      │
      ▼
decluster(result) → build_genealogy(...)
      │
      ▼
validate_model(params, m_c, ..., m_max)  # branching-ratio + b sanity checks
      │
      ▼
simulate_catalog(..., m_max=...)         # refuses supercritical fits
```

One-liner: `ETASCalibrator().fit(cat, m_c="auto")` does the estimate + filter
for you. Pass a method name (`"maxc"`, `"mbs"`, `"gft"`, `"ks"`) instead of
`"auto"` to choose the estimator; pass a float to use a known value (it is
validated, with a warning if inconsistent).

## Estimators

| Method | Idea | Strength | Weakness | Cost |
|--------|------|----------|----------|------|
| `maxc` | peak of the non-cumulative FMD (+0.2) | fast, robust, predictable | underestimates on gradual roll-off | O(N) |
| `mbs`  | lowest `m_c` where `b` stabilises | ties directly to the branching ratio; robust near criticality | needs enough events per level | O(N·K) |
| `gft`  | lowest `m_c` whose fitted GR matches to R% | principled fit criterion | **overshoots on heterogeneous catalogues** | O(N·K) |
| `ks`   | `m_c` minimising KS distance to fitted GR | distribution-aware | same heterogeneity weakness as `gft` | O(N·K) |

`maxc` is the fast default for `"auto"`. **`mbs` is recommended** for ETAS
because the thing that breaks (the branching ratio) depends on `b`, and `mbs`
selects exactly where `b` becomes stable. `gft`/`ks` can pick spuriously high
thresholds on real, multi-region catalogues whose FMD is not a single clean GR
(observed on the bundled California catalogue: `gft`/`ks` returned ~5.3 vs the
correct ~3.6 from `mbs`). For short-term aftershock incompleteness, the
b-positive estimator (`etas.kernels.magnitude.estimate_beta_positive`,
van der Elst 2021) avoids `m_c` entirely.

## Safeguards

- `validate_mc()` flags an `m_c` below the smallest recorded magnitude or well
  below the data-driven estimate.
- The calibrator warns when `b` lands outside `[0.6, 1.5]` or when the fit is
  supercritical (`n >= 1`).
- `validate_model()` includes `branching_ratio_subcritical` and
  `b_value_plausible` checks.
- `simulate_catalog()` raises a clear `ValueError` on a supercritical parameter
  set rather than allocating unbounded memory.
