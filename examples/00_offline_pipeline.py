"""End-to-end ETAS pipeline on the bundled California catalogue (no network).

Run: python examples/00_offline_pipeline.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from etas import (
    Catalog,
    ETASCalibrator,
    build_genealogy,
    decluster,
    validate_model,
)
from etas.genealogy.genealogy import genealogy_statistics

DATA = Path(__file__).resolve().parents[1] / "data" / "reference"


def main() -> None:
    cat = Catalog.from_csv(DATA / "california_example_catalog.csv")
    # Estimate completeness from the data (auto = maxc), then filter.
    from etas import estimate_mc
    m_c = estimate_mc(cat.magnitudes, method="mbs").m_c
    cat = cat.filter_magnitude(m_c)
    print(f"Catalogue: {len(cat)} events, {cat.duration_days:.0f} days (m_c={m_c:.2f})")

    calib = ETASCalibrator(
        n_restarts=3,
        tolerance=1e-6,
        beta_method="jalilian",
        bandwidth_method="fixed",
        max_time_days=500.0,
        max_distance_km=120.0,
        seed=0,
    )
    result = calib.fit(cat, m_c=m_c)
    print("Fitted:", result.parameters)
    print(f"log-likelihood = {result.log_likelihood:.3f} "
          f"({'converged' if result.converged else 'max-iter'})")

    decl = decluster(result)
    cons = decl.background_probability + np.asarray(
        decl.rho_matrix.sum(axis=0)
    ).ravel()
    print(f"probability conservation max dev = {np.max(np.abs(cons - 1)):.2e}")

    gen = build_genealogy(decl, cat)
    print("genealogy:", genealogy_statistics(gen))

    report = validate_model(
        result.parameters, 3.0,
        decluster_result=decl, ll_history=result.ll_history,
    )
    print("validation passed:", report.passed)


if __name__ == "__main__":
    main()
