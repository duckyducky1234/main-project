"""
Quality Control module.

Performs data quality checks:
- Missing value analysis
- Outlier detection
- Cardinality checks
- Data distribution validation
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import json
from pathlib import Path

import pandas as pd
import numpy as np

from src.utils.logging import get_logger
from src.data.io import load_yaml

logger = get_logger(__name__)


@dataclass
class QualityReport:
    """Data quality report."""
    passed: bool
    checks: Dict[str, Any]
    summary: Dict[str, Any]
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'passed': self.passed,
            'checks': self.checks,
            'summary': self.summary,
            'recommendations': self.recommendations,
        }
    
    def save(self, path: str) -> None:
        """Save report to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


def check_missing_values(
    df: pd.DataFrame,
    threshold: float = 0.1,
) -> Dict[str, Any]:
    """
    Check missing values in DataFrame.
    
    Args:
        df: DataFrame to check
        threshold: Maximum acceptable missing ratio
        
    Returns:
        Check results
    """
    missing = df.isna().sum()
    missing_pct = missing / len(df)
    
    high_missing = missing_pct[missing_pct > threshold]
    
    return {
        'passed': len(high_missing) == 0,
        'total_missing': int(missing.sum()),
        'missing_by_column': missing[missing > 0].to_dict(),
        'missing_pct_by_column': (missing_pct[missing_pct > 0] * 100).round(2).to_dict(),
        'columns_above_threshold': list(high_missing.index),
        'threshold': threshold,
    }


def check_outliers(
    df: pd.DataFrame,
    method: str = 'iqr',
    iqr_multiplier: float = 3.0,
    z_threshold: float = 3.5,
) -> Dict[str, Any]:
    """
    Check for outliers in numeric columns.
    
    Args:
        df: DataFrame to check
        method: Detection method ('iqr' or 'zscore')
        iqr_multiplier: IQR multiplier for outlier detection
        z_threshold: Z-score threshold
        
    Returns:
        Check results
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers = {}
    
    for col in numeric_cols:
        data = df[col].dropna()
        
        if len(data) == 0:
            continue
        
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - iqr_multiplier * IQR
            upper = Q3 + iqr_multiplier * IQR
            n_outliers = ((data < lower) | (data > upper)).sum()
        else:  # zscore
            z_scores = np.abs((data - data.mean()) / data.std())
            n_outliers = (z_scores > z_threshold).sum()
        
        if n_outliers > 0:
            outliers[col] = {
                'count': int(n_outliers),
                'pct': round(n_outliers / len(data) * 100, 2),
            }
    
    return {
        'passed': len(outliers) == 0,
        'method': method,
        'outliers': outliers,
        'total_outlier_columns': len(outliers),
    }


def check_cardinality(
    df: pd.DataFrame,
    high_threshold: float = 0.95,
    low_threshold: int = 2,
) -> Dict[str, Any]:
    """
    Check column cardinality.
    
    Args:
        df: DataFrame to check
        high_threshold: Ratio above which is considered too high
        low_threshold: Minimum number of unique values
        
    Returns:
        Check results
    """
    cardinality = {}
    warnings = []
    
    for col in df.columns:
        n_unique = df[col].nunique()
        n_total = len(df)
        ratio = n_unique / n_total
        
        cardinality[col] = {
            'unique': int(n_unique),
            'ratio': round(ratio, 4),
        }
        
        if n_unique < low_threshold:
            warnings.append(f"Column '{col}' has very low cardinality ({n_unique})")
        elif ratio > high_threshold and df[col].dtype == 'object':
            warnings.append(f"Column '{col}' has very high cardinality ({ratio:.1%})")
    
    return {
        'passed': len(warnings) == 0,
        'cardinality': cardinality,
        'warnings': warnings,
    }


def check_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Check for duplicate rows.
    
    Args:
        df: DataFrame to check
        
    Returns:
        Check results
    """
    n_duplicates = df.duplicated().sum()
    
    return {
        'passed': n_duplicates == 0,
        'n_duplicates': int(n_duplicates),
        'duplicate_pct': round(n_duplicates / len(df) * 100, 2) if len(df) > 0 else 0,
    }


def check_target_distribution(
    df: pd.DataFrame,
    target_col: str,
) -> Dict[str, Any]:
    """
    Check target variable distribution.
    
    Args:
        df: DataFrame with target
        target_col: Target column name
        
    Returns:
        Distribution stats
    """
    if target_col not in df.columns:
        return {'passed': False, 'error': f"Target column '{target_col}' not found"}
    
    target = df[target_col].dropna()
    
    stats = {
        'passed': True,
        'count': int(len(target)),
        'mean': float(target.mean()),
        'std': float(target.std()),
        'min': float(target.min()),
        'max': float(target.max()),
        'median': float(target.median()),
        'skewness': float(target.skew()),
        'kurtosis': float(target.kurtosis()),
        'q25': float(target.quantile(0.25)),
        'q75': float(target.quantile(0.75)),
    }
    
    # Check for issues
    if abs(stats['skewness']) > 2:
        stats['warnings'] = [f"Target is highly skewed (skewness={stats['skewness']:.2f})"]
    
    return stats


def run_quality_checks(
    df: pd.DataFrame,
    config_path: str = "configs/dataset.yaml",
    target_col: Optional[str] = None,
) -> QualityReport:
    """
    Run all quality checks on DataFrame.
    
    Args:
        df: DataFrame to check
        config_path: Path to dataset config
        target_col: Target column name
        
    Returns:
        QualityReport with all check results
    """
    # Load thresholds from config
    try:
        config = load_yaml(config_path)
        qc_config = config.get('qc_thresholds', {})
        missing_threshold = qc_config.get('max_missing_pct', 0.1)
        outlier_iqr = qc_config.get('outlier_iqr_multiplier', 3.0)
        target_col = target_col or config.get('target')
    except Exception:
        missing_threshold = 0.1
        outlier_iqr = 3.0
    
    logger.info("Running data quality checks...")
    
    # Run individual checks
    checks = {
        'missing_values': check_missing_values(df, threshold=missing_threshold),
        'outliers': check_outliers(df, iqr_multiplier=outlier_iqr),
        'cardinality': check_cardinality(df),
        'duplicates': check_duplicates(df),
    }
    
    if target_col:
        checks['target_distribution'] = check_target_distribution(df, target_col)
    
    # Overall status
    all_passed = all(check.get('passed', True) for check in checks.values())
    
    # Summary
    summary = {
        'n_rows': len(df),
        'n_columns': len(df.columns),
        'n_numeric': len(df.select_dtypes(include=[np.number]).columns),
        'n_categorical': len(df.select_dtypes(include=['object', 'category']).columns),
        'total_missing': checks['missing_values']['total_missing'],
        'n_duplicates': checks['duplicates']['n_duplicates'],
    }
    
    # Generate recommendations
    recommendations = []
    
    if not checks['missing_values']['passed']:
        cols = checks['missing_values']['columns_above_threshold']
        recommendations.append(f"Handle missing values in columns: {cols}")
    
    if not checks['duplicates']['passed']:
        recommendations.append("Consider removing duplicate rows")
    
    if 'target_distribution' in checks:
        target_check = checks['target_distribution']
        if target_check.get('warnings'):
            recommendations.append("Consider log-transforming target variable due to skewness")
    
    report = QualityReport(
        passed=all_passed,
        checks=checks,
        summary=summary,
        recommendations=recommendations,
    )
    
    # Log summary
    status = "✓ PASSED" if all_passed else "✗ FAILED"
    logger.info(f"Quality check {status}: {summary['n_rows']:,} rows, {summary['n_columns']} columns")
    
    if recommendations:
        for rec in recommendations:
            logger.warning(f"Recommendation: {rec}")
    
    return report
