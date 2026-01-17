"""
Data drift detection module.

Detects distribution shifts between datasets:
- Train vs Test drift
- Feature drift over time
- Covariate shift
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import json
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DriftReport:
    """Data drift report."""
    has_drift: bool
    features_with_drift: List[str]
    drift_scores: Dict[str, float]
    details: Dict[str, Any]
    threshold: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'has_drift': self.has_drift,
            'features_with_drift': self.features_with_drift,
            'drift_scores': self.drift_scores,
            'details': self.details,
            'threshold': self.threshold,
        }
    
    def save(self, path: str) -> None:
        """Save report to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


def ks_test(
    reference: pd.Series,
    current: pd.Series,
) -> Dict[str, float]:
    """
    Kolmogorov-Smirnov test for numeric features.
    
    Args:
        reference: Reference data
        current: Current/test data
        
    Returns:
        Dict with statistic and p-value
    """
    ref_clean = reference.dropna()
    cur_clean = current.dropna()
    
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return {'statistic': 0.0, 'p_value': 1.0}
    
    statistic, p_value = stats.ks_2samp(ref_clean, cur_clean)
    
    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
    }


def chi_square_test(
    reference: pd.Series,
    current: pd.Series,
) -> Dict[str, float]:
    """
    Chi-square test for categorical features.
    
    Args:
        reference: Reference data
        current: Current/test data
        
    Returns:
        Dict with statistic and p-value
    """
    # Get value counts
    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()
    
    # Align categories
    all_categories = set(ref_counts.index) | set(cur_counts.index)
    
    ref_aligned = pd.Series(0, index=list(all_categories))
    cur_aligned = pd.Series(0, index=list(all_categories))
    
    ref_aligned.update(ref_counts)
    cur_aligned.update(cur_counts)
    
    # Normalize to same sample size
    ref_norm = ref_aligned / ref_aligned.sum() * 1000
    cur_norm = cur_aligned / cur_aligned.sum() * 1000
    
    # Chi-square test
    try:
        statistic, p_value = stats.chisquare(cur_norm, ref_norm)
        return {
            'statistic': float(statistic),
            'p_value': float(p_value),
        }
    except Exception:
        return {'statistic': 0.0, 'p_value': 1.0}


def psi(
    reference: pd.Series,
    current: pd.Series,
    n_bins: int = 10,
) -> float:
    """
    Population Stability Index for numeric features.
    
    PSI < 0.1: No significant change
    0.1 <= PSI < 0.25: Moderate change
    PSI >= 0.25: Significant change
    
    Args:
        reference: Reference data
        current: Current data
        n_bins: Number of bins
        
    Returns:
        PSI value
    """
    ref_clean = reference.dropna()
    cur_clean = current.dropna()
    
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0
    
    # Create bins from reference data
    try:
        _, bins = pd.qcut(ref_clean, n_bins, retbins=True, duplicates='drop')
    except ValueError:
        return 0.0
    
    # Calculate proportions
    ref_bins = pd.cut(ref_clean, bins=bins, include_lowest=True)
    cur_bins = pd.cut(cur_clean, bins=bins, include_lowest=True)
    
    ref_pct = ref_bins.value_counts(normalize=True).sort_index()
    cur_pct = cur_bins.value_counts(normalize=True).sort_index()
    
    # Align indices
    all_bins = ref_pct.index.union(cur_pct.index)
    ref_pct = ref_pct.reindex(all_bins, fill_value=0.001)
    cur_pct = cur_pct.reindex(all_bins, fill_value=0.001)
    
    # Replace zeros
    ref_pct = ref_pct.replace(0, 0.001)
    cur_pct = cur_pct.replace(0, 0.001)
    
    # Calculate PSI
    psi_value = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    
    return float(psi_value)


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: Optional[List[str]] = None,
    p_value_threshold: float = 0.05,
    psi_threshold: float = 0.1,
) -> DriftReport:
    """
    Detect data drift between reference and current datasets.
    
    Args:
        reference_df: Reference/training data
        current_df: Current/test data
        features: Features to check (all if None)
        p_value_threshold: P-value threshold for statistical tests
        psi_threshold: PSI threshold for drift detection
        
    Returns:
        DriftReport with drift analysis
    """
    logger.info("Running drift detection...")
    
    if features is None:
        features = list(set(reference_df.columns) & set(current_df.columns))
    
    drift_scores = {}
    details = {}
    features_with_drift = []
    
    for feature in features:
        if feature not in reference_df.columns or feature not in current_df.columns:
            continue
        
        ref_col = reference_df[feature]
        cur_col = current_df[feature]
        
        # Determine column type
        is_numeric = np.issubdtype(ref_col.dtype, np.number)
        
        if is_numeric:
            # Use KS test and PSI
            ks_result = ks_test(ref_col, cur_col)
            psi_value = psi(ref_col, cur_col)
            
            has_drift = ks_result['p_value'] < p_value_threshold or psi_value > psi_threshold
            
            drift_scores[feature] = psi_value
            details[feature] = {
                'type': 'numeric',
                'ks_statistic': ks_result['statistic'],
                'ks_p_value': ks_result['p_value'],
                'psi': psi_value,
                'has_drift': has_drift,
                'ref_mean': float(ref_col.mean()) if len(ref_col.dropna()) > 0 else None,
                'cur_mean': float(cur_col.mean()) if len(cur_col.dropna()) > 0 else None,
            }
        else:
            # Use Chi-square test
            chi_result = chi_square_test(ref_col, cur_col)
            
            has_drift = chi_result['p_value'] < p_value_threshold
            
            drift_scores[feature] = chi_result['statistic']
            details[feature] = {
                'type': 'categorical',
                'chi_statistic': chi_result['statistic'],
                'chi_p_value': chi_result['p_value'],
                'has_drift': has_drift,
                'ref_unique': ref_col.nunique(),
                'cur_unique': cur_col.nunique(),
            }
        
        if has_drift:
            features_with_drift.append(feature)
    
    overall_drift = len(features_with_drift) > 0
    
    report = DriftReport(
        has_drift=overall_drift,
        features_with_drift=features_with_drift,
        drift_scores=drift_scores,
        details=details,
        threshold=psi_threshold,
    )
    
    if overall_drift:
        logger.warning(f"Drift detected in {len(features_with_drift)} features: {features_with_drift}")
    else:
        logger.info("No significant drift detected")
    
    return report
