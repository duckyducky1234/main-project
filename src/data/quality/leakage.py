"""
Data leakage detection module.

Detects potential data leakage:
- Target leakage
- Future information leakage
- Train-test contamination
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import json
from pathlib import Path

import pandas as pd
import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LeakageReport:
    """Leakage detection report."""
    has_leakage: bool
    leaky_features: List[str]
    risk_scores: Dict[str, float]
    details: Dict[str, Any]
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'has_leakage': self.has_leakage,
            'leaky_features': self.leaky_features,
            'risk_scores': self.risk_scores,
            'details': self.details,
            'recommendations': self.recommendations,
        }
    
    def save(self, path: str) -> None:
        """Save report to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


def check_target_correlation(
    df: pd.DataFrame,
    target_col: str,
    threshold: float = 0.95,
) -> Dict[str, Any]:
    """
    Check for features with suspiciously high correlation with target.
    
    Args:
        df: DataFrame with features and target
        target_col: Target column name
        threshold: Correlation threshold
        
    Returns:
        Check results
    """
    if target_col not in df.columns:
        return {'passed': True, 'error': f"Target column '{target_col}' not found"}
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if target_col not in numeric_cols:
        return {'passed': True, 'warning': 'Target is not numeric'}
    
    # Calculate correlations
    correlations = df[numeric_cols].corr()[target_col].drop(target_col, errors='ignore')
    
    high_corr = correlations[correlations.abs() > threshold]
    
    return {
        'passed': len(high_corr) == 0,
        'high_correlation_features': high_corr.to_dict(),
        'max_correlation': float(correlations.abs().max()) if len(correlations) > 0 else 0,
        'threshold': threshold,
    }


def check_id_leakage(
    df: pd.DataFrame,
    id_columns: Optional[List[str]] = None,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Check if ID-like columns are being used as features.
    
    Args:
        df: DataFrame to check
        id_columns: Known ID columns
        target_col: Target column
        
    Returns:
        Check results
    """
    if id_columns is None:
        # Auto-detect potential ID columns
        potential_ids = []
        for col in df.columns:
            # Check if column name suggests ID
            col_lower = col.lower()
            if any(x in col_lower for x in ['id', 'key', 'index', 'code']):
                potential_ids.append(col)
            # Check if column has high cardinality (> 90% unique)
            elif df[col].nunique() / len(df) > 0.9:
                if df[col].dtype == 'object' or np.issubdtype(df[col].dtype, np.integer):
                    potential_ids.append(col)
        id_columns = potential_ids
    
    # Check correlations with target
    leaky_ids = []
    if target_col and target_col in df.columns:
        for col in id_columns:
            if col in df.columns and np.issubdtype(df[col].dtype, np.number):
                corr = df[col].corr(df[target_col])
                if abs(corr) > 0.3:  # Low threshold for ID columns
                    leaky_ids.append((col, corr))
    
    return {
        'passed': len(leaky_ids) == 0,
        'potential_id_columns': id_columns,
        'leaky_ids': {col: float(corr) for col, corr in leaky_ids},
    }


def check_future_leakage(
    df: pd.DataFrame,
    time_column: Optional[str] = None,
    future_keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Check for features that might contain future information.
    
    Args:
        df: DataFrame to check
        time_column: Timestamp column for time-based analysis
        future_keywords: Column name keywords suggesting future data
        
    Returns:
        Check results
    """
    if future_keywords is None:
        future_keywords = [
            'future', 'next', 'will', 'forecast', 'predict',
            'outcome', 'result', 'after', 'subsequent'
        ]
    
    suspicious_columns = []
    
    for col in df.columns:
        col_lower = col.lower()
        for keyword in future_keywords:
            if keyword in col_lower:
                suspicious_columns.append((col, keyword))
                break
    
    return {
        'passed': len(suspicious_columns) == 0,
        'suspicious_columns': suspicious_columns,
        'keywords_checked': future_keywords,
    }


def check_train_test_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_column: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Check for overlap between train and test sets.
    
    Args:
        train_df: Training data
        test_df: Test data
        id_column: ID column to check for overlap
        
    Returns:
        Check results
    """
    if id_column and id_column in train_df.columns and id_column in test_df.columns:
        train_ids = set(train_df[id_column])
        test_ids = set(test_df[id_column])
        overlap = train_ids & test_ids
        
        return {
            'passed': len(overlap) == 0,
            'overlap_count': len(overlap),
            'overlap_pct': len(overlap) / len(test_ids) * 100 if len(test_ids) > 0 else 0,
        }
    
    # Check for exact row duplicates
    train_hashes = pd.util.hash_pandas_object(train_df, index=False)
    test_hashes = pd.util.hash_pandas_object(test_df, index=False)
    
    overlap = set(train_hashes) & set(test_hashes)
    
    return {
        'passed': len(overlap) == 0,
        'overlap_count': len(overlap),
        'method': 'hash_based' if id_column is None else 'id_based',
    }


def check_leakage(
    df: pd.DataFrame,
    target_col: str,
    id_column: Optional[str] = None,
    test_df: Optional[pd.DataFrame] = None,
    correlation_threshold: float = 0.95,
) -> LeakageReport:
    """
    Run all leakage checks on dataset.
    
    Args:
        df: Training DataFrame
        target_col: Target column name
        id_column: ID column name
        test_df: Optional test DataFrame
        correlation_threshold: Correlation threshold for target leakage
        
    Returns:
        LeakageReport with all check results
    """
    logger.info("Running leakage detection...")
    
    details = {}
    leaky_features = []
    risk_scores = {}
    recommendations = []
    
    # Target correlation check
    corr_check = check_target_correlation(df, target_col, correlation_threshold)
    details['target_correlation'] = corr_check
    
    if not corr_check.get('passed', True):
        for feat, corr in corr_check.get('high_correlation_features', {}).items():
            leaky_features.append(feat)
            risk_scores[feat] = abs(corr)
        recommendations.append("Investigate features with high target correlation - may be derived from target")
    
    # ID leakage check
    id_check = check_id_leakage(df, id_columns=[id_column] if id_column else None, target_col=target_col)
    details['id_leakage'] = id_check
    
    if not id_check.get('passed', True):
        for feat, corr in id_check.get('leaky_ids', {}).items():
            if feat not in leaky_features:
                leaky_features.append(feat)
                risk_scores[feat] = abs(corr)
        recommendations.append("Remove ID columns from features")
    
    # Future leakage check
    future_check = check_future_leakage(df)
    details['future_leakage'] = future_check
    
    if not future_check.get('passed', True):
        for col, keyword in future_check.get('suspicious_columns', []):
            if col not in leaky_features:
                leaky_features.append(col)
                risk_scores[col] = 0.5  # Medium risk
        recommendations.append("Review columns with future-indicating names")
    
    # Train-test overlap check
    if test_df is not None:
        overlap_check = check_train_test_overlap(df, test_df, id_column)
        details['train_test_overlap'] = overlap_check
        
        if not overlap_check.get('passed', True):
            recommendations.append("Remove overlapping samples from train or test set")
    
    has_leakage = len(leaky_features) > 0
    
    report = LeakageReport(
        has_leakage=has_leakage,
        leaky_features=leaky_features,
        risk_scores=risk_scores,
        details=details,
        recommendations=recommendations,
    )
    
    if has_leakage:
        logger.warning(f"Potential leakage detected in {len(leaky_features)} features: {leaky_features}")
    else:
        logger.info("No data leakage detected")
    
    return report
