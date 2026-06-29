"""Full ETAS pipeline with static figures on the bundled California catalogue.

Run: python examples/03_full_pipeline.py
Produces fitted parameters, declustering, genealogy, validation, a synthetic
catalogue, and saves a few diagnostic figures to ./etas_outputs/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from etas import (
    Catalog,
    ETASCalibrator,
    build_genealogy,
    decluster,
    estimate_mc,
    simulate_catalog,
    validate_model,
)
from etas.genealogy.genealogy import genealogy_statistics
from etas.utils.transforms import LocalProjection
from etas.visualization import (
    plot_declustered_map,
    plot_likelihood_convergence,
    plot_magnitude_frequency,
    save_figure,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "reference"
OUT = Path("etas_outputs")
OUT.mkdir(exist_ok=True)


def main() -> None:
    raw = Catalog.from_csv(DATA / "california_example_catalog.csv")

    # Determine completeness from the data -- never hard-code it. Different
    # catalogues (and regions/time windows) have different m_c.
    mc_est = estimate_mc(raw.magnitudes, method="mbs")
    m_c = mc_est.m_c
    cat = raw.filter_magnitude(m_c)
    print(f"Estimated m_c = {m_c:.2f} ({mc_est.method}); "
          f"{len(cat)} events over {cat.duration_days:.0f} days")

    calib = ETASCalibrator(
        n_restarts=3, tolerance=1e-6, beta_method="jalilian",
        bandwidth_method="fixed", max_time_days=500.0, max_distance_km=120.0, seed=0,
    )
    result = calib.fit(cat, m_c=m_c)
    print("Fitted:", result.parameters)
    print(f"branching ratio n = {result.parameters.branching_ratio():.3f}")

    decl = decluster(result)
    cons = decl.background_probability + np.asarray(decl.rho_matrix.sum(axis=0)).ravel()
    print(f"conservation max dev = {np.max(np.abs(cons - 1)):.2e}")

    gen = build_genealogy(decl, cat)
    print("genealogy:", genealogy_statistics(gen))

    report = validate_model(result.parameters, m_c,
                            decluster_result=decl, ll_history=result.ll_history)
    print("validation passed:", report.passed)
    if not report.passed:
        print(report)

    proj = LocalProjection.from_points(cat.longitudes, cat.latitudes)
    sim = simulate_catalog(result.parameters, duration_days=cat.duration_days,
                           region_km=(-200, 200, -200, 200), projection=proj,
                           m_c=m_c, m_max=8.5, mu_total=result.mu_total, seed=1)
    print(f"simulated {len(sim.catalog)} events")

    try:
        save_figure(plot_likelihood_convergence(result), str(OUT / "convergence"))
        save_figure(
            plot_magnitude_frequency(
                cat, m_c, b_value=result.parameters.b_value,
                branching_ratio=result.parameters.branching_ratio(),
            ),
            str(OUT / "fmd"),
        )
        save_figure(plot_declustered_map(cat, decl), str(OUT / "declustered"))
        print(f"figures written to {OUT}/")
    except Exception as exc:  # matplotlib backend issues shouldn't fail the run
        print("figure step skipped:", exc)


if __name__ == "__main__":
    main()
