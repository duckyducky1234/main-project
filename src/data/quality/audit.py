"""
Data audit module.

Creates comprehensive data audit reports:
- Data profiling
- Schema documentation
- Quality summary
- Change tracking
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import json
import hashlib

import pandas as pd
import numpy as np

from src.utils.logging import get_logger
from src.data.io import load_yaml

logger = get_logger(__name__)


def profile_column(series: pd.Series) -> Dict[str, Any]:
    """
    Generate profile for a single column.
    
    Args:
        series: Pandas Series to profile
        
    Returns:
        Profile dictionary
    """
    profile = {
        'name': series.name,
        'dtype': str(series.dtype),
        'count': int(len(series)),
        'missing': int(series.isna().sum()),
        'missing_pct': round(series.isna().mean() * 100, 2),
        'unique': int(series.nunique()),
        'unique_pct': round(series.nunique() / len(series) * 100, 2) if len(series) > 0 else 0,
    }
    
    # Numeric stats
    if np.issubdtype(series.dtype, np.number):
        clean = series.dropna()
        if len(clean) > 0:
            profile.update({
                'mean': float(clean.mean()),
                'std': float(clean.std()),
                'min': float(clean.min()),
                'max': float(clean.max()),
                'median': float(clean.median()),
                'q25': float(clean.quantile(0.25)),
                'q75': float(clean.quantile(0.75)),
                'skewness': float(clean.skew()),
                'zeros': int((clean == 0).sum()),
                'zeros_pct': round((clean == 0).mean() * 100, 2),
                'negative': int((clean < 0).sum()),
            })
    else:
        # Categorical stats
        clean = series.dropna()
        if len(clean) > 0:
            top_values = clean.value_counts().head(5)
            profile.update({
                'top_values': top_values.to_dict(),
                'mode': str(clean.mode().iloc[0]) if len(clean.mode()) > 0 else None,
                'avg_length': float(clean.astype(str).str.len().mean()),
            })
    
    return profile


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate profile for entire DataFrame.
    
    Args:
        df: DataFrame to profile
        
    Returns:
        Profile dictionary
    """
    # Overall stats
    profile = {
        'n_rows': len(df),
        'n_columns': len(df.columns),
        'n_numeric': len(df.select_dtypes(include=[np.number]).columns),
        'n_categorical': len(df.select_dtypes(include=['object', 'category']).columns),
        'n_datetime': len(df.select_dtypes(include=['datetime64']).columns),
        'total_missing': int(df.isna().sum().sum()),
        'total_missing_pct': round(df.isna().sum().sum() / df.size * 100, 2) if df.size > 0 else 0,
        'memory_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        'duplicates': int(df.duplicated().sum()),
    }
    
    # Column profiles
    columns = {}
    for col in df.columns:
        columns[col] = profile_column(df[col])
    
    profile['columns'] = columns
    
    return profile


def compute_data_hash(df: pd.DataFrame) -> str:
    """
    Compute hash of DataFrame for change detection.
    
    Args:
        df: DataFrame to hash
        
    Returns:
        Hash string
    """
    content = pd.util.hash_pandas_object(df, index=True).values
    return hashlib.md5(content.tobytes()).hexdigest()


def create_audit_report(
    df: pd.DataFrame,
    name: str = "data_audit",
    output_path: Optional[str] = None,
    config_path: str = "configs/dataset.yaml",
    previous_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create comprehensive data audit report.
    
    Args:
        df: DataFrame to audit
        name: Report name
        output_path: Path to save report (None for no save)
        config_path: Path to dataset config
        previous_hash: Previous data hash for change detection
        
    Returns:
        Audit report dictionary
    """
    logger.info(f"Creating data audit report: {name}")
    
    timestamp = datetime.now().isoformat()
    data_hash = compute_data_hash(df)
    
    # Load expected schema
    try:
        config = load_yaml(config_path)
        expected_schema = {
            'target': config.get('target'),
            'id_column': config.get('id_column'),
            'required_columns': config.get('required_columns', []),
        }
    except Exception:
        expected_schema = {}
    
    # Generate profile
    profile = profile_dataframe(df)
    
    # Schema validation
    schema_issues = []
    for col in expected_schema.get('required_columns', []):
        if col not in df.columns:
            schema_issues.append(f"Missing required column: {col}")
    
    # Change detection
    data_changed = previous_hash is not None and previous_hash != data_hash
    
    # Build report
    report = {
        'name': name,
        'timestamp': timestamp,
        'data_hash': data_hash,
        'data_changed': data_changed,
        'previous_hash': previous_hash,
        'summary': {
            'n_rows': profile['n_rows'],
            'n_columns': profile['n_columns'],
            'memory_mb': profile['memory_mb'],
            'total_missing_pct': profile['total_missing_pct'],
            'duplicates': profile['duplicates'],
        },
        'schema': {
            'expected': expected_schema,
            'issues': schema_issues,
            'valid': len(schema_issues) == 0,
        },
        'profile': profile,
        'columns': list(df.columns),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    
    # Target column analysis
    target = expected_schema.get('target')
    if target and target in df.columns:
        target_profile = profile_column(df[target])
        report['target_analysis'] = target_profile
    
    # Save report
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Audit report saved to {output_path}")
    
    logger.info(f"Audit complete: {profile['n_rows']:,} rows, {profile['n_columns']} columns, "
                f"{profile['total_missing_pct']:.1f}% missing")
    
    return report


def compare_audits(
    current: Dict[str, Any],
    previous: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare two audit reports.
    
    Args:
        current: Current audit report
        previous: Previous audit report
        
    Returns:
        Comparison results
    """
    comparison = {
        'data_changed': current['data_hash'] != previous['data_hash'],
        'row_diff': current['summary']['n_rows'] - previous['summary']['n_rows'],
        'column_diff': current['summary']['n_columns'] - previous['summary']['n_columns'],
        'missing_diff': current['summary']['total_missing_pct'] - previous['summary']['total_missing_pct'],
    }
    
    # Column changes
    current_cols = set(current['columns'])
    previous_cols = set(previous['columns'])
    
    comparison['added_columns'] = list(current_cols - previous_cols)
    comparison['removed_columns'] = list(previous_cols - current_cols)
    
    return comparison
