"""Download an earthquake catalogue for any region in the world.

Three ways to use it, easiest first:

1. INTERACTIVE (just run it, answer simple questions)::

       python download_catalog.py

2. NAMED REGION (pick a built-in region, no coordinates needed)::

       python download_catalog.py --region india --start 2010-01-01 \
           --end 2020-01-01 --min-mag 3.0 --output data/india.csv

   See the list with:  python download_catalog.py --list-regions

3. EXACT BOUNDS (full control)::

       python download_catalog.py --start 2010-01-01 --end 2020-01-01 \
           --min-lat 8 --max-lat 37 --min-lon 68 --max-lon 98 \
           --min-mag 3.0 --output data/india.csv

Add ``--dry-run`` to preview the request (region, dates, bounds, magnitude,
output file) without downloading anything.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import etas
from etas.config.config import CatalogConfig, load_config
from etas.io.download import download_catalog
from etas.utils.logging import get_logger

logger = get_logger("etas.download")

# Built-in regions: name -> (min_lon, max_lon, min_lat, max_lat).
# Add your own here if you use a region often.
REGIONS: dict[str, tuple[float, float, float, float]] = {
    "california": (-125.0, -114.0, 32.0, 42.0),
    "socal": (-122.0, -114.0, 32.0, 37.0),
    "japan": (128.0, 146.0, 30.0, 46.0),
    "india": (68.0, 98.0, 8.0, 37.0),
    "nepal": (80.0, 88.5, 26.0, 31.0),
    "italy": (6.0, 19.0, 36.0, 47.0),
    "greece": (19.0, 29.0, 34.0, 42.0),
    "turkey": (25.0, 45.0, 35.0, 43.0),
    "chile": (-76.0, -66.0, -45.0, -17.0),
    "mexico": (-118.0, -86.0, 14.0, 33.0),
    "alaska": (-170.0, -130.0, 52.0, 72.0),
    "indonesia": (95.0, 141.0, -11.0, 6.0),
    "newzealand": (165.0, 179.0, -48.0, -34.0),
    "taiwan": (119.0, 123.0, 21.0, 26.0),
    "iran": (44.0, 63.0, 25.0, 40.0),
    "world": (-180.0, 180.0, -90.0, 90.0),
}


# --------------------------------------------------------------------------- #
# Interactive prompts
# --------------------------------------------------------------------------- #
def _ask(prompt: str, default: str) -> str:
    """Ask a question, showing the default; blank answer keeps the default."""
    reply = input(f"{prompt} [{default}]: ").strip()
    return reply or default


def _ask_float(prompt: str, default: float) -> float:
    while True:
        raw = _ask(prompt, str(default))
        try:
            return float(raw)
        except ValueError:
            print("  Please enter a number.")


def interactive() -> tuple[CatalogConfig, str]:
    """Collect download settings by asking the user simple questions."""
    print("\n=== Download an earthquake catalogue ===")
    print("Press Enter to accept the [default] shown in brackets.\n")

    names = ", ".join(sorted(REGIONS))
    print(f"Available regions: {names}")
    print("(or type 'custom' to enter your own latitude/longitude box)\n")
    region = _ask("Region", "india").lower()

    if region in REGIONS:
        min_lon, max_lon, min_lat, max_lat = REGIONS[region]
        print(f"  Using {region}: lon[{min_lon}, {max_lon}] lat[{min_lat}, {max_lat}]\n")
    else:
        if region != "custom":
            print(f"  '{region}' is not a known region; entering custom bounds.\n")
        min_lat = _ask_float("  Min latitude (south)", -90.0)
        max_lat = _ask_float("  Max latitude (north)", 90.0)
        min_lon = _ask_float("  Min longitude (west)", -180.0)
        max_lon = _ask_float("  Max longitude (east)", 180.0)

    start = _ask("Start date (YYYY-MM-DD)", "2010-01-01")
    end = _ask("End date (YYYY-MM-DD)", "2020-01-01")
    min_mag = _ask_float("Minimum magnitude", 3.0)

    default_out = f"data/{region if region in REGIONS else 'catalog'}.csv"
    output = _ask("Save to file", default_out)

    cfg = CatalogConfig(
        source="usgs",
        starttime=start,
        endtime=end,
        min_latitude=min_lat,
        max_latitude=max_lat,
        min_longitude=min_lon,
        max_longitude=max_lon,
        min_magnitude=min_mag,
    )
    return cfg, output


# --------------------------------------------------------------------------- #
# Config assembly from flags
# --------------------------------------------------------------------------- #
def _config_from_args(args: argparse.Namespace) -> CatalogConfig:
    """Build a CatalogConfig from flags, applying a --region preset if given."""
    min_lat, max_lat = args.min_lat, args.max_lat
    min_lon, max_lon = args.min_lon, args.max_lon
    if args.region:
        key = args.region.lower()
        if key not in REGIONS:
            raise SystemExit(
                f"Unknown region '{args.region}'. "
                f"Choose from: {', '.join(sorted(REGIONS))}, or pass explicit "
                f"--min-lat/--max-lat/--min-lon/--max-lon."
            )
        min_lon, max_lon, min_lat, max_lat = REGIONS[key]
    return CatalogConfig(
        source=args.source,
        starttime=args.start,
        endtime=args.end,
        min_latitude=min_lat,
        max_latitude=max_lat,
        min_longitude=min_lon,
        max_longitude=max_lon,
        min_magnitude=args.min_mag,
        max_magnitude=args.max_mag,
        fdsn_base_url=args.fdsn_url,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download an earthquake catalogue for any region "
                    "(run with no arguments for interactive mode).",
    )
    p.add_argument("--config", default=None,
                   help="YAML/JSON config; its catalog block supplies the bounds.")
    p.add_argument("--region", default=None,
                   help="Named region preset (e.g. india, japan, chile). "
                        "See --list-regions.")
    p.add_argument("--list-regions", action="store_true",
                   help="Print the available region presets and exit.")
    p.add_argument("--output", default=None,
                   help="Destination file (.csv or .parquet).")
    p.add_argument("--source", default="usgs", choices=["usgs", "fdsn"])
    p.add_argument("--start", default="1990-01-01", help="ISO start date.")
    p.add_argument("--end", default="2020-01-01", help="ISO end date.")
    p.add_argument("--min-lat", type=float, default=-90.0)
    p.add_argument("--max-lat", type=float, default=90.0)
    p.add_argument("--min-lon", type=float, default=-180.0)
    p.add_argument("--max-lon", type=float, default=180.0)
    p.add_argument("--min-mag", type=float, default=3.0)
    p.add_argument("--max-mag", type=float, default=None)
    p.add_argument("--fdsn-url",
                   default="http://eida.ethz.ch/fdsnws/event/1/query")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="Show what would be downloaded, then exit.")
    p.add_argument("--interactive", action="store_true",
                   help="Force interactive question-and-answer mode.")
    p.add_argument("--log-level", default="INFO")
    return p


def _summarise(cfg: CatalogConfig, output: str) -> None:
    print("\n--- Download request ---")
    print(f"  source     : {cfg.source}")
    print(f"  dates      : {cfg.starttime}  ->  {cfg.endtime}")
    print(f"  latitude   : {cfg.min_latitude}  ->  {cfg.max_latitude}")
    print(f"  longitude  : {cfg.min_longitude}  ->  {cfg.max_longitude}")
    print(f"  min mag    : {cfg.min_magnitude}")
    print(f"  output     : {output}")
    print("------------------------\n")


def main() -> None:
    args = build_parser().parse_args()
    etas.set_up_logging(args.log_level)

    if args.list_regions:
        print("Available region presets:")
        for name, (lo, hi, la, ha) in sorted(REGIONS.items()):
            print(f"  {name:12s} lon[{lo}, {hi}] lat[{la}, {ha}]")
        return

    flags_given = any([args.config, args.region, args.output])
    if args.config:
        cfg = load_config(args.config).catalog
        output = args.output or "data/catalog.csv"
    elif args.interactive or not flags_given:
        cfg, output = interactive()
    else:
        cfg = _config_from_args(args)
        output = args.output or "data/catalog.csv"

    _summarise(cfg, output)
    if args.dry_run:
        print("Dry run: nothing downloaded.")
        return

    logger.info("Downloading from %s ...", cfg.source)
    catalog = download_catalog(cfg, use_cache=not args.no_cache)

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        catalog.to_parquet(out)
    else:
        catalog.to_csv(out)
    logger.info("Wrote %d events to %s", len(catalog), out)
    print(f"\nDone: {len(catalog)} events saved to {out}")
    print(f"Next step:  python run_pipeline.py --catalog {out}")


if __name__ == "__main__":
    main()
