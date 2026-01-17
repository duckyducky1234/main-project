#!/usr/bin/env python
"""
Quality Check Script.

Run data quality checks on training data.

Usage:
    python scripts/run_qc.py [--data PATH] [--output PATH]
"""

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.io import load_data, load_yaml
from src.data.quality.qc import run_quality_checks
from src.utils.logging import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Run data quality checks")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data file (default: from config)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/qc_report.json",
        help="Output report path"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dataset.yaml",
        help="Path to dataset config"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logger("run_qc", level=log_level)
    
    logger.info("Starting data quality checks...")
    
    # Load data
    if args.data:
        data_path = args.data
    else:
        paths_config = load_yaml("configs/paths.yaml")
        data_path = paths_config['data']['raw']['train']
    
    logger.info(f"Loading data from {data_path}")
    df = load_data(data_path)
    
    # Run QC
    report = run_quality_checks(df, config_path=args.config)
    
    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.save(str(output_path))
    
    # Print summary
    print("\n" + "=" * 60)
    print("DATA QUALITY CHECK SUMMARY")
    print("=" * 60)
    print(f"Status: {'✓ PASSED' if report.passed else '✗ FAILED'}")
    print(f"Rows: {report.summary['n_rows']:,}")
    print(f"Columns: {report.summary['n_columns']}")
    print(f"Missing: {report.summary['total_missing']:,}")
    print(f"Duplicates: {report.summary['n_duplicates']}")
    
    if report.recommendations:
        print("\nRecommendations:")
        for rec in report.recommendations:
            print(f"  • {rec}")
    
    print(f"\nReport saved to: {output_path}")
    print("=" * 60)
    
    # Exit with appropriate code
    return 0 if report.passed else 1


if __name__ == "__main__":
    exit(main())
