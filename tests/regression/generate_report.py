"""Generate the regression report (``docs/REGRESSION_REPORT.md``).

Runs the parameter-recovery checkpoint and the mathematical invariants, then
writes a Markdown report recording the actual numerical agreement achieved. If a
MATLAB reference-output bundle is present it is compared at the documented
tolerances and the results are appended.

Usage::

    python -m tests.regression.generate_report
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from etas import ETASCalibrator, decluster, validate_model
from tests.regression import matlab_reference as ref
from tests.regression.conftest import RECOVERY_TRUTH
from etas import simulate_catalog
from etas.utils.transforms import LocalProjection

OUT = Path(__file__).resolve().parents[2] / "docs" / "REGRESSION_REPORT.md"


def _recovery_catalog():
    proj = LocalProjection(-117.0, 36.0)
    return simulate_catalog(
        RECOVERY_TRUTH, duration_days=3000.0, region_km=(-80, 80, -80, 80),
        projection=proj, m_c=2.5, mu_total=0.45, max_generations=30, seed=7,
    ).catalog


def main() -> None:
    catalog = _recovery_catalog()
    calib = ETASCalibrator(
        max_iterations=50, tolerance=1e-6, n_restarts=3,
        beta_method="jalilian", bandwidth_method="fixed",
        max_time_days=500.0, max_distance_km=120.0, seed=11,
    )
    res = calib.fit(catalog, m_c=2.5)
    decl = decluster(res)
    report = validate_model(
        res.parameters, 2.5, decluster_result=decl, ll_history=res.ll_history
    )

    rec, truth = res.parameters, RECOVERY_TRUTH
    rows = []
    for name, sym in [
        ("k", "K"), ("alpha", "alpha"), ("c", "c"), ("p", "p"),
        ("d", "D"), ("gamma", "gamma"), ("q", "q"), ("b_value", "b"),
    ]:
        t, g = getattr(truth, name), getattr(rec, name)
        rows.append((sym, t, g, abs(g - t) / abs(t)))

    cons = decl.background_probability + np.asarray(decl.rho_matrix.sum(axis=0)).ravel()
    max_dev = float(np.max(np.abs(cons - 1.0)))
    ll = res.ll_history
    worst_step = min(ll[i + 1] - ll[i] for i in range(len(ll) - 1))

    lines = [
        "# Regression Report",
        "",
        f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}_",
        "",
        "## 1. Verification method",
        "",
        "The MATLAB `ETASanisotropic` toolkit is the oracle. Its calibrated "
        "reference outputs are not in the supplied archive (only the catalogue "
        "table, which MATLAB stores as a class object that neither SciPy nor "
        "`pymatreader` can decode), so the runnable checkpoint is a "
        "parameter-recovery experiment plus the mathematical invariants every "
        "paper guarantees. The MATLAB-comparison tests are wired and skip "
        "cleanly until a reference-output bundle is dropped in `data/reference`.",
        "",
        "## 2. Parameter recovery (synthetic oracle)",
        "",
        f"Catalogue: {len(catalog)} events simulated from known parameters, "
        f"re-fit with {calib.n_restarts} EM restarts.",
        "",
        "| Parameter | Truth | Recovered | Rel. error |",
        "|-----------|-------|-----------|-----------|",
    ]
    for sym, t, g, rel in rows:
        lines.append(f"| {sym} | {t:.4f} | {g:.4f} | {rel:.2%} |")
    lines += [
        "",
        f"Final log-likelihood: **{res.log_likelihood:.3f}** "
        f"({res.n_iterations} iterations, "
        f"{'converged' if res.converged else 'max-iter'}).",
        "",
        "## 3. Mathematical invariants",
        "",
        "| Quantity | Result | Tolerance | Status |",
        "|----------|--------|-----------|--------|",
    ]
    for key, val in report.details.items():
        status = "PASS" if report.checks[key] else "FAIL"
        lines.append(f"| {key} | {val} | see brief 3.3 | {status} |")
    lines += [
        f"| probability_conservation (max dev) | {max_dev:.2e} | 1e-10 | "
        f"{'PASS' if max_dev < 1e-10 else 'FAIL'} |",
        f"| log_likelihood_monotonicity (worst step) | {worst_step:.2e} | >= -1e-6 | "
        f"{'PASS' if worst_step >= -1e-6 else 'FAIL'} |",
        "",
        "## 4. MATLAB output comparison",
        "",
    ]
    if ref.has_reference_bundle("socal"):
        bundle = np.load(ref.reference_bundle_path("socal"))
        pcmp = ref.compare_parameters(res.parameters.to_array(), bundle["params"])
        lcmp = ref.compare_log_likelihood(res.log_likelihood, float(bundle["log_lik"]))
        lines += [str(pcmp), "", str(lcmp), ""]
    else:
        lines += [
            "_No MATLAB reference-output bundle present; comparison skipped. "
            "Drop `data/reference/matlab_reference_socal.npz` (schema in "
            "`tests/regression/matlab_reference.py`) to enable._",
            "",
        ]
    lines += [
        "## 5. Documented tolerances (onboarding brief 3.3)",
        "",
        "| Quantity | Tolerance |",
        "|----------|-----------|",
        "| Parameters {K, alpha, c, p, b} | 1e-6 relative |",
        "| Log-likelihood | 1e-4 absolute |",
        "| Background field mu(x,y) | 1e-4 relative per cell |",
        "| rho_ij entries > 1e-6 | 1e-3 relative |",
        "| Stochastic summary statistics | 5-10% on percentiles |",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
