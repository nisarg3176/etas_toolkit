"""Command-line entry point for an ETAS study.

Downloads (or loads) a catalogue, calibrates, declusters and exports results
according to a YAML/JSON configuration. Designed for batch use across regions.

Usage:
    python scripts/run_etas.py --config examples/config_california.yaml
    python scripts/run_etas.py --config cfg.yaml --catalog data/local.csv
"""

from __future__ import annotations

import argparse
import os

import etas
from etas.config.config import load_config
from etas.io.catalog import Catalog
from etas.io.download import download_usgs
from etas.validation.validate import validate_model


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(description="Run an ETAS calibration study.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON config.")
    parser.add_argument(
        "--catalog", default=None,
        help="Optional local catalogue (CSV/Parquet) to use instead of download.",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    etas.set_up_logging(args.log_level)
    cfg = load_config(args.config)
    os.makedirs(cfg.output.output_dir, exist_ok=True)

    if args.catalog:
        if args.catalog.endswith(".parquet"):
            catalog = Catalog.from_parquet(args.catalog)
        else:
            catalog = Catalog.from_csv(args.catalog)
    else:
        catalog = download_usgs(
            starttime=cfg.catalog.starttime,
            endtime=cfg.catalog.endtime,
            min_latitude=cfg.catalog.min_latitude,
            max_latitude=cfg.catalog.max_latitude,
            min_longitude=cfg.catalog.min_longitude,
            max_longitude=cfg.catalog.max_longitude,
            min_magnitude=cfg.catalog.min_magnitude,
            max_magnitude=cfg.catalog.max_magnitude,
            cache_dir=cfg.output.cache_dir,
        )

    m_c = cfg.catalog.completeness_magnitude
    catalog = catalog.filter_magnitude(m_c)

    calibrator = etas.ETASCalibrator(
        max_iterations=cfg.calibration.max_iterations,
        tolerance=cfg.calibration.tolerance,
        n_restarts=cfg.calibration.n_restarts,
        m_ref=m_c,
        kde_bandwidth_km=cfg.calibration.kde_bandwidth_km,
        estimate_b=cfg.calibration.estimate_b_value,
        seed=cfg.calibration.seed,
    )
    result = calibrator.fit(catalog, m_c=m_c)
    dc = etas.decluster(result)

    result.parameters.save(f"{cfg.output.output_dir}/parameters.json")
    dc.to_dataframe(catalog).to_csv(
        f"{cfg.output.output_dir}/declustering.csv", index=False
    )
    report = validate_model(result.parameters, m_c=m_c, decluster_result=dc,
                            ll_history=result.ll_history)
    print(result.parameters)
    print(report)
    print(f"Outputs written to {cfg.output.output_dir}/")


if __name__ == "__main__":
    main()
