"""Unified, catalogue-agnostic ETAS pipeline.

This is the recommended entry point for the toolkit. It runs the full workflow
on *any* earthquake catalogue, with no region-specific code:

    download (optional) -> load -> estimate completeness -> calibrate ->
    decluster -> reconstruct genealogy -> validate -> simulate (if valid) ->
    visualise -> write summaries

Nothing below the :func:`Catalog.from_csv` boundary depends on where the
catalogue comes from (California, Japan, India, Turkey, Chile, ...).

Examples
--------
Run on a local catalogue (outputs go to ``etas_outputs/<name>/``)::

    python run_pipeline.py --catalog data/india.csv
    python run_pipeline.py --catalog data/japan.csv

Run a fully configured study (download + calibrate + simulate)::

    python run_pipeline.py --config example_config.yaml

Override the catalogue of a config-driven run with a local file::

    python run_pipeline.py --config example_config.yaml --catalog my_catalog.csv

Completeness handling
---------------------
* ``completeness_magnitude: null`` in the config (or ``--mc auto``) estimates
  ``m_c`` from the data with the ``--mc-method`` estimator (default ``maxc``).
* A numeric ``completeness_magnitude`` (or ``--mc 3.6``) uses that fixed value
  and validates it against the catalogue.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

import etas
from etas.config.config import ETASConfig, load_config
from etas.genealogy.genealogy import build_genealogy, genealogy_statistics
from etas.io.catalog import Catalog
from etas.io.download import download_catalog
from etas.model.completeness import estimate_mc, validate_mc
from etas.simulation.simulate import simulate_from_result
from etas.utils.logging import get_logger
from etas.validation.validate import validate_model

logger = get_logger("etas.pipeline")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load_catalog(path: str) -> Catalog:
    """Load a catalogue from a CSV or Parquet file."""
    if path.endswith(".parquet"):
        return Catalog.from_parquet(path)
    return Catalog.from_csv(path)


def _resolve_output_dir(
    cfg: ETASConfig, catalog_path: str | None, override: str | None
) -> Path:
    """Derive a per-catalogue output directory.

    Precedence: explicit ``--output-dir`` > ``etas_outputs/<catalog-stem>/``
    when a local catalogue is given > the configured ``output.output_dir``.
    Deriving from the filename keeps separate catalogues from overwriting one
    another's outputs.
    """
    if override:
        out = Path(override)
    elif catalog_path:
        out = Path("etas_outputs") / Path(catalog_path).stem
    else:
        out = Path(cfg.output.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _catalog_statistics(catalog: Catalog, m_c: float) -> dict:
    """Summary statistics of the (full) catalogue being processed."""
    mags = catalog.magnitudes
    return {
        "n_events": int(len(catalog)),
        "n_events_above_mc": int(np.sum(mags >= m_c)),
        "completeness_magnitude": float(m_c),
        "min_magnitude": float(mags.min()),
        "max_magnitude": float(mags.max()),
        "mean_magnitude": float(mags.mean()),
        "duration_days": float(catalog.duration_days),
        "bounds": catalog.bounds,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=float))
    logger.info("Wrote %s", path)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> None:
    etas.set_up_logging(args.log_level)

    cfg = load_config(args.config) if args.config else ETASConfig()

    # 1. Obtain the catalogue (local file takes priority over download). ----- #
    if args.catalog:
        catalog = _load_catalog(args.catalog)
        logger.info("Loaded %d events from %s", len(catalog), args.catalog)
    else:
        catalog = download_catalog(cfg.catalog)
        logger.info("Downloaded %d events (source=%s)",
                    len(catalog), cfg.catalog.source)

    out_dir = _resolve_output_dir(cfg, args.catalog, args.output_dir)
    logger.info("Outputs -> %s/", out_dir)

    # 2. Resolve completeness (null/auto -> estimate; else fixed). ----------- #
    cfg_mc = cfg.catalog.completeness_magnitude
    cli_mc = args.mc
    if cli_mc is not None and cli_mc != "auto":
        m_c = float(cli_mc)
        mc_source = "user-specified (CLI)"
        mc_method = None
        logger.info(
            "Using user-specified completeness magnitude: %.2f "
            "(automatic estimation disabled).", m_c)
    elif cli_mc == "auto" or cfg_mc is None:
        est = estimate_mc(catalog.magnitudes, method=args.mc_method)
        m_c = est.m_c
        mc_source = "estimated"
        mc_method = est.method
        logger.info("Estimated m_c = %.2f using %s (b=%.2f, N>=mc=%d).",
                    est.m_c, est.method.upper(), est.b_value, est.n_above)
    else:
        m_c = float(cfg_mc)
        mc_source = "user-specified (config)"
        mc_method = None
        ok, msg = validate_mc(catalog.magnitudes, m_c)
        logger.info(
            "Using user-specified completeness magnitude: %.2f "
            "(automatic estimation disabled). %s", m_c, msg)
        if not ok:
            logger.warning("Completeness check: %s", msg)

    cat = catalog.filter_magnitude(m_c)
    logger.info("%d events at M >= %.2f over %.0f days",
                len(cat), m_c, cat.duration_days)

    # 3. Calibrate. ---------------------------------------------------------- #
    calibrator = etas.ETASCalibrator(
        max_iterations=cfg.calibration.max_iterations,
        tolerance=cfg.calibration.tolerance,
        n_restarts=cfg.calibration.n_restarts,
        m_ref=cfg.calibration.m_ref if cfg.calibration.m_ref is not None else m_c,
        kde_bandwidth_km=cfg.calibration.kde_bandwidth_km,
        kde_cv_bandwidths_km=cfg.calibration.kde_cv_bandwidths_km,
        estimate_b=cfg.calibration.estimate_b_value,
        max_time_days=cfg.calibration.max_time_days,
        max_distance_km=cfg.calibration.max_distance_km,
        seed=cfg.calibration.seed,
    )
    result = calibrator.fit(cat, m_c=m_c)
    params = result.parameters
    n_branch = params.branching_ratio()
    logger.info("Fitted %s | branching ratio n=%.3f", params, n_branch)
    params.save(str(out_dir / "parameters.json"))

    # 4. Decluster + genealogy. --------------------------------------------- #
    decl = etas.decluster(result)
    decl.to_dataframe(cat).to_csv(out_dir / "declustering.csv", index=False)
    gen = build_genealogy(decl, cat)
    gen_stats = genealogy_statistics(gen)

    # 5. Validate. ----------------------------------------------------------- #
    report = validate_model(params, m_c, decluster_result=decl,
                            ll_history=result.ll_history)
    logger.info("Validation %s", "passed" if report.passed else "FAILED")

    # 6. Simulate only when the fitted process is subcritical. --------------- #
    sim_summary: dict = {"attempted": False}
    if np.isfinite(n_branch) and n_branch < 1.0:
        sim_summary["attempted"] = True
        sim = simulate_from_result(
            result, duration_days=cfg.simulation.duration_days,
            m_c=m_c, m_max=cfg.simulation.m_max, seed=cfg.simulation.seed,
        )
        sim.catalog.to_csv(out_dir / "simulated_catalog.csv")
        sim_summary.update(
            simulated=True,
            n_simulated=int(len(sim.catalog)),
            n_background=sim.n_background,
            n_triggered=sim.n_triggered,
            duration_days=float(cfg.simulation.duration_days),
            branching_ratio=float(n_branch),
        )
        logger.info("Simulated %d events (%d background, %d triggered)",
                    len(sim.catalog), sim.n_background, sim.n_triggered)
    else:
        sim = None
        reason = (
            "branching ratio is not finite (alpha >= beta)" if not
            np.isfinite(n_branch) else f"branching ratio n={n_branch:.3f} >= 1"
        )
        sim_summary.update(
            simulated=False,
            branching_ratio=(None if not np.isfinite(n_branch)
                             else float(n_branch)),
            reason=(
                f"Forward simulation was skipped because the fitted process is "
                f"supercritical ({reason}). A supercritical ETAS process has an "
                f"infinite expected cluster size, so each simulated mainshock "
                f"would trigger an unbounded cascade and the simulation would "
                f"not terminate -- this is a scientifically correct refusal, "
                f"not a software error. The usual cause is an m_c below the "
                f"catalogue's true completeness, which under-estimates the GR "
                f"b-value and inflates the branching ratio. Remedies: enable "
                f"automatic completeness estimation (set completeness_magnitude "
                f"to null, or pass --mc auto), raise m_c, or set a finite "
                f"simulation.m_max small enough that n < 1."
            ),
        )
        logger.warning("Simulation skipped: %s", sim_summary["reason"])

    # 7. Visualise (always from THIS catalogue / THIS fit). ------------------ #
    _make_figures(cat, m_c, result, decl, gen, sim, out_dir, cfg)

    # 8. Structured summaries. ---------------------------------------------- #
    _write_json(out_dir / "catalog_statistics.json",
                {**_catalog_statistics(catalog, m_c),
                 "completeness_source": mc_source,
                 "completeness_method": mc_method})
    _write_json(out_dir / "validation_report.json",
                {"passed": report.passed,
                 "completeness_magnitude": float(m_c),
                 "completeness_source": mc_source,
                 "completeness_method": mc_method,
                 "checks": report.checks,
                 "details": report.details})
    _write_json(out_dir / "genealogy_summary.json", gen_stats)
    _write_json(out_dir / "simulation_summary.json", sim_summary)
    ETASConfig.to_json(cfg, out_dir / "config_used.json")

    logger.info("Pipeline complete. All outputs in %s/", out_dir)


def _make_figures(cat, m_c, result, decl, gen, sim, out_dir, cfg) -> None:
    """Generate figures from the current catalogue and fit.

    Figures are regenerated from the in-memory objects every run, so different
    catalogues always yield different figures (no cached/stale reuse).
    """
    try:
        from etas.visualization import (
            plot_catalog_map,
            plot_declustered_map,
            plot_likelihood_convergence,
            plot_magnitude_frequency,
            plot_observed_vs_simulated,
            save_figure,
        )
    except Exception as exc:  # pragma: no cover - optional matplotlib
        logger.warning("Visualisation unavailable (%s); skipping figures.", exc)
        return

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    fmts = tuple(cfg.output.figure_formats)
    dpi = cfg.output.dpi
    n_branch = result.parameters.branching_ratio()

    jobs = {
        "catalog_map": lambda: plot_catalog_map(cat),
        "fmd": lambda: plot_magnitude_frequency(
            cat, m_c, b_value=result.parameters.b_value,
            branching_ratio=n_branch),
        "convergence": lambda: plot_likelihood_convergence(result),
        "declustered_map": lambda: plot_declustered_map(cat, decl),
    }
    if sim is not None:
        jobs["observed_vs_simulated"] = lambda: plot_observed_vs_simulated(
            cat, sim.catalog)

    for name, builder in jobs.items():
        try:
            save_figure(builder(), str(fig_dir / name), formats=fmts, dpi=dpi)
        except Exception as exc:  # pragma: no cover
            logger.warning("Figure %r skipped: %s", name, exc)
    logger.info("Figures written to %s/", fig_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the full ETAS pipeline on any earthquake catalogue.",
    )
    p.add_argument("--config", default=None,
                   help="YAML/JSON config (optional; defaults are used if omitted).")
    p.add_argument("--catalog", default=None,
                   help="Local catalogue (CSV/Parquet). Overrides any download.")
    p.add_argument("--output-dir", default=None,
                   help="Output directory (default etas_outputs/<catalog-name>/).")
    p.add_argument("--mc", default=None,
                   help="'auto' to estimate, or a number to fix m_c "
                        "(overrides the config).")
    p.add_argument("--mc-method", default="maxc",
                   choices=["maxc", "mbs", "gft", "ks"],
                   help="Estimator used when m_c is automatic (default maxc).")
    p.add_argument("--log-level", default="INFO", help="Logging level.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not args.config and not args.catalog:
        build_parser().error("provide --catalog and/or --config.")
    run(args)


if __name__ == "__main__":
    main()
