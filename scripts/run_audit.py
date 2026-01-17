#!/usr/bin/env python
"""
Data Audit Script.

Create comprehensive data audit report with data quality checks.
Checks for issues A→E:
  A) Min > Max Balance violations
  B) Tenure > Age - 18 issues
  C) Zombie accounts (No_Account = 0 but Balance != 0)
  D) Staff binary normalization
  E) Outliers detection

Usage:
    python scripts/run_audit.py [--data PATH] [--output PATH]
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from src.data.io import load_data, load_yaml
from src.utils.logging import setup_logger


def check_min_max_violations(df: pd.DataFrame, config: dict) -> dict:
    """Check for Min > Max violations."""
    pairs = config.get('pairs', [])
    results = {'total': 0, 'by_column': {}}
    
    for pair in pairs:
        min_col = pair['min_col']
        max_col = pair['max_col']
        name = pair.get('name', min_col)
        
        if min_col in df.columns and max_col in df.columns:
            invalid = df[min_col] > df[max_col]
            n_invalid = invalid.sum()
            results['by_column'][name] = {
                'count': int(n_invalid),
                'pct': round(n_invalid / len(df) * 100, 2),
                'examples': df[invalid][[min_col, max_col]].head(3).to_dict('records')
            }
            results['total'] += n_invalid
    
    results['total_pct'] = round(results['total'] / len(df) * 100, 2) if len(df) > 0 else 0
    return results


def check_tenure_issues(df: pd.DataFrame, config: dict) -> dict:
    """Check for Tenure > Age - 18 issues."""
    age_col = config.get('age_col', 'Age')
    tenure_col = config.get('tenure_col', 'Tenure')
    min_age = config.get('min_banking_age', 18)
    
    results = {'total': 0, 'details': {}}
    
    if age_col in df.columns and tenure_col in df.columns:
        max_tenure = df[age_col] - min_age
        problematic = df[tenure_col] > max_tenure
        n_problematic = problematic.sum()
        
        results['total'] = int(n_problematic)
        results['pct'] = round(n_problematic / len(df) * 100, 2) if len(df) > 0 else 0
        
        if n_problematic > 0:
            diff = df.loc[problematic, tenure_col] - max_tenure[problematic]
            results['details'] = {
                'avg_excess': round(float(diff.mean()), 2),
                'max_excess': round(float(diff.max()), 2),
                'examples': df[problematic][[age_col, tenure_col]].head(3).to_dict('records')
            }
    
    return results


def check_zombie_accounts(df: pd.DataFrame, config: dict) -> dict:
    """Check for zombie accounts (No_Account = 0 but Balance != 0)."""
    pairs = config.get('pairs', [])
    results = {'total': 0, 'by_type': {}}
    
    for pair in pairs:
        no_col = pair['no_col']
        balance_col = pair['balance_col']
        name = pair.get('name', no_col)
        
        if no_col in df.columns and balance_col in df.columns:
            zombie = (df[no_col] == 0) & (df[balance_col] != 0)
            n_zombie = zombie.sum()
            results['by_type'][name] = {
                'count': int(n_zombie),
                'pct': round(n_zombie / len(df) * 100, 2)
            }
            results['total'] += n_zombie
    
    results['total_pct'] = round(results['total'] / len(df) * 100, 2) if len(df) > 0 else 0
    return results


def check_staff_binary(df: pd.DataFrame, config: dict) -> dict:
    """Check Staff column for binary consistency."""
    col = config.get('col', 'Staff')
    results = {}
    
    if col in df.columns:
        unique_vals = sorted(df[col].dropna().unique().tolist())
        results['unique_values'] = unique_vals
        results['is_binary'] = set(unique_vals) == {0, 1}
        results['value_counts'] = df[col].value_counts().to_dict()
        
        # Check for sparsity
        zero_count = (df[col] == 0).sum()
        results['zero_pct'] = round(zero_count / len(df) * 100, 2)
    
    return results


def check_outliers(df: pd.DataFrame, config: dict) -> dict:
    """Check for outliers using IQR method."""
    cols = config.get('cols', [])
    method = config.get('method', 'iqr')
    threshold = config.get('threshold', 3.0)
    
    results = {'total_outlier_rows': 0, 'by_column': {}}
    outlier_mask = pd.Series(False, index=df.index)
    
    for col in cols:
        if col not in df.columns:
            continue
        
        data = df[col].dropna()
        
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
        else:  # mad
            median = data.median()
            mad = np.median(np.abs(data - median))
            scaled_mad = 1.4826 * mad
            lower = median - threshold * scaled_mad
            upper = median + threshold * scaled_mad
        
        outliers = (df[col] < lower) | (df[col] > upper)
        n_outliers = outliers.sum()
        
        results['by_column'][col] = {
            'count': int(n_outliers),
            'pct': round(n_outliers / len(df) * 100, 2),
            'bounds': {'lower': round(float(lower), 2), 'upper': round(float(upper), 2)}
        }
        
        outlier_mask = outlier_mask | outliers
    
    results['total_outlier_rows'] = int(outlier_mask.sum())
    results['total_outlier_pct'] = round(outlier_mask.sum() / len(df) * 100, 2)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run data audit")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data file (default: from config)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/qc/audit_report.json",
        help="Output report path"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logger("run_audit", level=log_level)
    
    logger.info("=" * 70)
    logger.info("DATA QUALITY AUDIT")
    logger.info("=" * 70)
    
    # Load configs
    paths_config = load_yaml("configs/paths.yaml")
    features_config = load_yaml("configs/features.yaml")
    
    # Load data
    data_path = args.data or paths_config['data']['train']
    logger.info(f"Loading data from {data_path}")
    df = load_data(data_path)
    logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    
    # Get data_fixes config
    fixes_config = features_config.get('data_fixes', {})
    
    # Build report
    report = {
        'timestamp': datetime.now().isoformat(),
        'data_path': str(data_path),
        'n_rows': len(df),
        'n_columns': len(df.columns),
        'checks': {}
    }
    
    # A) Min > Max violations
    print("\n" + "=" * 70)
    print("A) MIN > MAX BALANCE VIOLATIONS")
    print("=" * 70)
    mm_config = fixes_config.get('min_max_imputation', {})
    mm_results = check_min_max_violations(df, mm_config)
    report['checks']['min_max_violations'] = mm_results
    
    print(f"Total violations: {mm_results['total']:,} ({mm_results['total_pct']:.2f}%)")
    for name, data in mm_results['by_column'].items():
        print(f"  {name}: {data['count']:,} ({data['pct']:.2f}%)")
    
    # B) Tenure issues
    print("\n" + "=" * 70)
    print("B) TENURE > AGE - 18 ISSUES")
    print("=" * 70)
    tenure_config = fixes_config.get('tenure_fix', {})
    tenure_results = check_tenure_issues(df, tenure_config)
    report['checks']['tenure_issues'] = tenure_results
    
    print(f"Total issues: {tenure_results['total']:,} ({tenure_results.get('pct', 0):.2f}%)")
    if 'details' in tenure_results:
        print(f"  Avg excess: {tenure_results['details']['avg_excess']:.1f} years")
        print(f"  Max excess: {tenure_results['details']['max_excess']:.1f} years")
    
    # C) Zombie accounts
    print("\n" + "=" * 70)
    print("C) ZOMBIE ACCOUNTS (No_Account=0 but Balance!=0)")
    print("=" * 70)
    zombie_config = fixes_config.get('zombie_account', {})
    zombie_results = check_zombie_accounts(df, zombie_config)
    report['checks']['zombie_accounts'] = zombie_results
    
    print(f"Total zombie rows: {zombie_results['total']:,} ({zombie_results['total_pct']:.2f}%)")
    for name, data in zombie_results['by_type'].items():
        print(f"  {name}: {data['count']:,} ({data['pct']:.2f}%)")
    
    # D) Staff binary
    print("\n" + "=" * 70)
    print("D) STAFF COLUMN ANALYSIS")
    print("=" * 70)
    staff_config = fixes_config.get('staff_fix', {})
    staff_results = check_staff_binary(df, staff_config)
    report['checks']['staff_analysis'] = staff_results
    
    print(f"Unique values: {staff_results.get('unique_values', [])}")
    print(f"Is binary: {staff_results.get('is_binary', 'N/A')}")
    print(f"Zero percentage: {staff_results.get('zero_pct', 0):.1f}%")
    
    # E) Outliers
    print("\n" + "=" * 70)
    print("E) OUTLIERS DETECTION")
    print("=" * 70)
    outlier_config = fixes_config.get('outlier_flags', {})
    outlier_results = check_outliers(df, outlier_config)
    report['checks']['outliers'] = outlier_results
    
    print(f"Total rows with outliers: {outlier_results['total_outlier_rows']:,} ({outlier_results['total_outlier_pct']:.2f}%)")
    print("\nBy column:")
    for col, data in sorted(outlier_results['by_column'].items(), key=lambda x: -x[1]['count'])[:10]:
        print(f"  {col}: {data['count']:,} ({data['pct']:.2f}%)")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total rows: {len(df):,}")
    print(f"A) Min>Max violations: {mm_results['total']:,} ({mm_results['total_pct']:.2f}%)")
    print(f"B) Tenure issues: {tenure_results['total']:,} ({tenure_results.get('pct', 0):.2f}%)")
    print(f"C) Zombie accounts: {zombie_results['total']:,} ({zombie_results['total_pct']:.2f}%)")
    print(f"D) Staff zeros: {staff_results.get('zero_pct', 0):.1f}%")
    print(f"E) Outlier rows: {outlier_results['total_outlier_rows']:,} ({outlier_results['total_outlier_pct']:.2f}%)")
    
    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # Also save markdown summary
    md_path = output_path.with_suffix('.md')
    with open(md_path, 'w') as f:
        f.write(f"# Data Quality Audit Report\n\n")
        f.write(f"**Generated:** {report['timestamp']}\n\n")
        f.write(f"**Data:** {data_path}\n\n")
        f.write(f"**Rows:** {len(df):,} | **Columns:** {len(df.columns)}\n\n")
        f.write("## Summary\n\n")
        f.write("| Check | Count | Percentage |\n")
        f.write("|-------|-------|------------|\n")
        f.write(f"| A) Min>Max violations | {mm_results['total']:,} | {mm_results['total_pct']:.2f}% |\n")
        f.write(f"| B) Tenure issues | {tenure_results['total']:,} | {tenure_results.get('pct', 0):.2f}% |\n")
        f.write(f"| C) Zombie accounts | {zombie_results['total']:,} | {zombie_results['total_pct']:.2f}% |\n")
        f.write(f"| D) Staff zeros | - | {staff_results.get('zero_pct', 0):.1f}% |\n")
        f.write(f"| E) Outlier rows | {outlier_results['total_outlier_rows']:,} | {outlier_results['total_outlier_pct']:.2f}% |\n")
    
    print(f"\nReports saved to:")
    print(f"  - {output_path}")
    print(f"  - {md_path}")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    exit(main())
