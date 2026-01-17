#!/usr/bin/env python
"""
Data Quality Check Script.

Standalone script for running data quality checks.
Can be called directly or via CLI.

Usage:
    python tools/data_qc.py
    python tools/data_qc.py --input data/raw/train.csv
    python tools/data_qc.py --output reports/qc/custom_report.json
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, setup_logger, get_logger
from src.data import load_data
from src.data.validation import (
    validate_schema,
    validate_data_quality,
    generate_qc_report
)


def run_qc(
    input_path: str = None,
    output_path: str = None,
    config_path: str = "configs/config.yaml",
    verbose: bool = True
) -> dict:
    """
    Run comprehensive data quality check.
    
    Args:
        input_path: Path to input data (uses config if None)
        output_path: Path to save report (uses default if None)
        config_path: Path to config file
        verbose: Print detailed output
        
    Returns:
        QC report dictionary
    """
    logger = setup_logger("data_qc", level="INFO" if verbose else "WARNING")
    
    logger.info("=" * 60)
    logger.info("DATA QUALITY CHECK")
    logger.info("=" * 60)
    
    # Load config
    config = load_config(config_path)
    
    # Determine input path
    if input_path is None:
        input_path = config['paths']['train_file']
    
    # Determine output path
    if output_path is None:
        output_path = "reports/qc/data_quality_report.json"
    
    # Load data
    logger.info(f"Loading data from: {input_path}")
    df = load_data(input_path)
    
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Columns: {df.columns.tolist()}")
    
    # Generate report
    report = generate_qc_report(df, output_path, config_path)
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("QC SUMMARY")
    logger.info("=" * 60)
    
    schema_ok = report['schema_validation']['passed']
    quality_ok = report['quality_validation']['passed']
    
    logger.info(f"Schema Validation: {'✅ PASSED' if schema_ok else '❌ FAILED'}")
    logger.info(f"Quality Validation: {'✅ PASSED' if quality_ok else '❌ FAILED'}")
    
    # Missing values summary
    missing = report['quality_validation']['stats'].get('missing', {})
    if missing:
        logger.info("\nMissing Values:")
        for col, stats in missing.items():
            logger.info(f"  - {col}: {stats['count']} ({stats['pct']:.1f}%)")
    
    # Outliers summary
    outliers = report['quality_validation']['stats'].get('outliers', {})
    if outliers:
        logger.info(f"\nColumns with outliers: {len(outliers)}")
        for col, stats in list(outliers.items())[:5]:
            logger.info(f"  - {col}: {stats['count']} ({stats['pct']:.1f}%)")
        if len(outliers) > 5:
            logger.info(f"  ... and {len(outliers) - 5} more")
    
    logger.info(f"\nFull report saved to: {output_path}")
    
    return report


def main():
    parser = argparse.ArgumentParser(description="Data Quality Check")
    
    parser.add_argument(
        '--input', '-i',
        help='Input data file path'
    )
    parser.add_argument(
        '--output', '-o',
        help='Output report path'
    )
    parser.add_argument(
        '--config', '-c',
        default='configs/config.yaml',
        help='Config file path'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress verbose output'
    )
    
    args = parser.parse_args()
    
    report = run_qc(
        input_path=args.input,
        output_path=args.output,
        config_path=args.config,
        verbose=not args.quiet
    )
    
    # Return exit code based on validation results
    if report['schema_validation']['passed'] and report['quality_validation']['passed']:
        return 0
    else:
        return 1


if __name__ == '__main__':
    sys.exit(main())
