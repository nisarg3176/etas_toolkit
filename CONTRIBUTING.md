# Contributing

Contributions are welcome. Please:

1. Open an issue describing the change before large work.
2. Keep the science core (kernels, intensity, EM) pure and well-tested; add a
   test that asserts the relevant invariant for any new estimator or kernel.
3. Use Google-style docstrings with equations and references, full type hints,
   and run `make lint` (ruff) and `make test` (pytest) before submitting.
4. Never introduce synthetic or fabricated catalogues outside
   `etas.simulation`; empirical paths must use authentic data sources.

By contributing you agree your work is released under the project's MIT license.
