# Handoff — Member B (Background, declustering, genealogy)

**Modules owned:** `etas.background.kde`, `etas.declustering.*`,
`etas.genealogy.*`.

**Where the code lives:** phi-weighted KDE and bandwidth selection in
`etas/background/kde.py`; stochastic declustering and the `rho_ij` matrix in
`etas/declustering/decluster.py`; the trigger graph in
`etas/genealogy/genealogy.py`.

**What is verified:**
- Probability conservation `phi_j + sum_i rho_ij = 1` to ~1e-15
  (`test_probability_conservation`).
- Background density integrates to one; bandwidth CV maximises LOO likelihood.
- Genealogy builds a valid DAG and most-likely-parent forest; statistics match
  expected productivity (row sums of `rho`).

**Design decisions:**
- Two bandwidth policies (`fixed` Helmstetter CV, `adaptive` Zhuang n_p) behind
  `select_bandwidth`; default `fixed` (see `docs/SCOPE.md`, deviation 3).
- `rho_ij` stored as a SciPy CSR sparse matrix — this is the key downstream
  feature, kept memory-light for large catalogues.
- Most-likely-parent edge added only when triggering beats the background
  probability, so background events stay roots.

**Open / uncertain:**
- Adaptive-bandwidth CV (choosing `n_p` by likelihood) is not yet automated;
  `n_p` is a fit argument.
- Thinning realisations are single-draw; expose an ensemble helper if downstream
  needs uncertainty bands.
