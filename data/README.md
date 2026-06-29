# data/

Earthquake catalogues and reference files used by the toolkit.

- `reference/` — files used by the tests and examples. `california_example_catalog.csv`
  is the bundled example catalogue (used by the offline pipeline and the
  quickstart). `Ini_CA_ETASI_aniso.mat` is the MATLAB initial-settings file read
  by the regression harness. The MATLAB reference-output bundle
  (`matlab_reference_socal.npz`), supplied separately by the project lead,
  also belongs here; the MATLAB-equivalence tests activate once it is present.
- `cache/` — catalogues downloaded at runtime are cached here. This folder is
  git-ignored; its contents are regenerated on demand and are not part of the
  repository.
- Region catalogues (for example `nepal.csv`, `california_ridgecrest.csv`,
  `japan_tohoku.parquet`) may be saved here by `download_catalog.py`. Whether
  these are committed is up to the maintainer; large catalogues can be left out
  and re-downloaded with `download_catalog.py`.

Catalogue files are expected to have `time`, `latitude`, `longitude` and
`magnitude` columns (an optional `id` column is fine). CSV and Parquet are both
supported by `Catalog.from_csv` and `Catalog.from_parquet`.
