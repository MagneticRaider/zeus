#!/usr/bin/env python3
# The MIT License (MIT)
# Copyright © 2025 Ørpheus A.I.

"""
Download ERA5 historical data for training weather prediction models.

This script downloads ERA5 reanalysis data from Copernicus Climate Data Store (CDS).
You need a free CDS API key to use this script.

Setup:
1. Register at: https://cds.climate.copernicus.eu/
2. Get API key from: https://cds.climate.copernicus.eu/how-to-api
3. Create ~/.cdsapirc:
url: https://cds.climate.copernicus.eu/api
key: 6e1128c8-3d3c-4fb9-9e31-507eb256e8b8

Usage:
    python scripts/download_era5_data.py --year 2023 --months 1,2,3
    python scripts/download_era5_data.py --year 2023,2024 --region global
    python scripts/download_era5_data.py --variable 2m_temperature --year 2024
"""

import argparse
import cdsapi
from pathlib import Path
from typing import List
import bittensor as bt
from zeus.validator.constants import ERA5_DATA_VARS


def download_era5_data(
    variables: List[str],
    years: List[int],
    months: List[int],
    region: str = "global",
    output_dir: Path = None,
):
    """
    Download ERA5 data from Copernicus CDS.

    Args:
        variables: List of ERA5 variable names
        years: List of years to download
        months: List of months (1-12)
        region: Geographic region ('global' or 'north_america', 'europe', etc.)
        output_dir: Directory to save downloaded files
    """
    if output_dir is None:
        output_dir = Path.home() / ".cache" / "zeus" / "training_data"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize CDS client
    try:
        client = cdsapi.Client()
        bt.logging.info("✅ CDS API client initialized")
    except Exception as e:
        bt.logging.error(f"❌ Failed to initialize CDS client: {e}")
        bt.logging.error("Please check your ~/.cdsapirc file")
        return

    # Define geographic bounds
    regions = {
        "global": None,  # Download entire globe
        "north_america": [70, -170, 15, -50],  # North, West, South, East
        "europe": [72, -25, 35, 45],
        "asia": [60, 60, 0, 150],
        "sample": [60, -10, 50, 10],  # Small region for testing
    }

    if region not in regions:
        bt.logging.error(f"Unknown region: {region}. Available: {list(regions.keys())}")
        return

    # Download data for each variable and year
    total_downloads = len(variables) * len(years)
    current = 0

    for variable in variables:
        for year in years:
            current += 1
            bt.logging.info(f"\n[{current}/{total_downloads}] Downloading {variable} for {year}...")

            # Prepare request
            request = {
                "product_type": "reanalysis",
                "format": "netcdf",
                "variable": variable,
                "year": str(year),
                "month": [f"{m:02d}" for m in months],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(24)],
            }

            # Add area if not global
            if regions[region] is not None:
                request["area"] = regions[region]

            # Output filename
            output_file = output_dir / f"era5_{variable}_{year}.nc"

            if output_file.exists():
                bt.logging.info(f"⏭️  File already exists: {output_file}")
                continue

            try:
                bt.logging.info(f"📥 Downloading to: {output_file}")
                bt.logging.info("⏳ This may take 10-30 minutes per year...")

                client.retrieve(
                    "reanalysis-era5-single-levels",
                    request,
                    str(output_file)
                )

                bt.logging.success(f"✅ Downloaded: {output_file}")

            except Exception as e:
                bt.logging.error(f"❌ Failed to download {variable} for {year}: {e}")
                if output_file.exists():
                    output_file.unlink()  # Remove partial download
                continue

    bt.logging.success(f"\n🎉 Download complete! Data saved to: {output_dir}")
    bt.logging.info(f"\nTotal files: {len(list(output_dir.glob('*.nc')))}")
    bt.logging.info(f"Total size: {sum(f.stat().st_size for f in output_dir.glob('*.nc')) / 1e9:.2f} GB")


def main():
    parser = argparse.ArgumentParser(description="Download ERA5 training data")

    parser.add_argument(
        "--variable",
        type=str,
        default="all",
        help="Variable to download (or 'all' for all variables)"
    )
    parser.add_argument(
        "--year",
        type=str,
        required=True,
        help="Year(s) to download (e.g., '2023' or '2023,2024')"
    )
    parser.add_argument(
        "--months",
        type=str,
        default="1,2,3,4,5,6,7,8,9,10,11,12",
        help="Months to download (comma-separated, e.g., '1,2,3')"
    )
    parser.add_argument(
        "--region",
        type=str,
        default="global",
        choices=["global", "north_america", "europe", "asia", "sample"],
        help="Geographic region to download"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for downloaded files"
    )

    args = parser.parse_args()

    # Parse variables
    if args.variable == "all":
        variables = list(ERA5_DATA_VARS.keys())
    else:
        variables = [args.variable]

    # Parse years
    years = [int(y.strip()) for y in args.year.split(",")]

    # Parse months
    months = [int(m.strip()) for m in args.months.split(",")]

    # Parse output directory
    output_dir = Path(args.output_dir) if args.output_dir else None

    # Display download plan
    bt.logging.info("=" * 60)
    bt.logging.info("ERA5 Data Download Plan")
    bt.logging.info("=" * 60)
    bt.logging.info(f"Variables: {', '.join(variables)}")
    bt.logging.info(f"Years: {years}")
    bt.logging.info(f"Months: {months}")
    bt.logging.info(f"Region: {args.region}")
    bt.logging.info(f"Output: {output_dir or Path.home() / '.cache' / 'zeus' / 'training_data'}")
    bt.logging.info("=" * 60)

    # Estimate data size
    files_per_variable = len(years)
    total_files = len(variables) * files_per_variable

    if args.region == "global":
        size_per_file_gb = 2.0  # Approximate
    elif args.region == "sample":
        size_per_file_gb = 0.1
    else:
        size_per_file_gb = 0.5

    estimated_size_gb = total_files * size_per_file_gb * (len(months) / 12)

    bt.logging.info(f"Estimated download size: ~{estimated_size_gb:.1f} GB")
    bt.logging.info(f"Estimated time: ~{total_files * 15 / 60:.1f} hours")
    bt.logging.info("=" * 60)

    # Confirm
    response = input("\nProceed with download? (yes/no): ")
    if response.lower() not in ["yes", "y"]:
        bt.logging.info("Download cancelled.")
        return

    # Download
    download_era5_data(
        variables=variables,
        years=years,
        months=months,
        region=args.region,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
