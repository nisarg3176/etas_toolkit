"""Example 04 -- a fully config-driven run on real data.

Loads a single YAML configuration describing the region, time window,
completeness and calibration settings, downloads the matching authentic USGS
catalogue, calibrates, declusters and exports. This mirrors how the toolkit is
intended to be used for reproducible studies across the eight target regions.

Run:
    python examples/04_config_driven.py example_config.yaml
"""

from __future__ import annotations

import os
import sys

import etas
from etas.config.config import ETASConfig, load_config
from etas.io.download import download_usgs

etas.set_up_logging("INFO")


def main(config_path: str) -> None:
    cfg: ETASConfig = load_config(config_path)
    os.makedirs(cfg.output.output_dir, exist_ok=True)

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
    print(f"Catalogue: {len(catalog)} events at M >= {m_c}")

    calibrator = etas.ETASCalibrator(
        max_iterations=cfg.calibration.max_iterations,
        tolerance=cfg.calibration.tolerance,
        n_restarts=cfg.calibration.n_restarts,
        m_ref=m_c,
        estimate_b=True,
    )
    result = calibrator.fit(catalog, m_c=m_c)
    print(f"Fitted: {result.parameters}")

    dc = etas.decluster(result)
    dc.to_dataframe(catalog).to_csv(
        f"{cfg.output.output_dir}/declustering.csv", index=False
    )
    result.parameters.save(f"{cfg.output.output_dir}/parameters.json")
    print(f"Done. Outputs in {cfg.output.output_dir}/")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "examples_config.yaml"
    main(path)
