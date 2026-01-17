"""
Rule-Based Imputation Layer.

Uses segment-specific quantile statistics to impute Min/Max values.
For each segment (Avg decile × optional categorical):
- min_hat = Avg * q_low(segment) where q_low is empirical quantile of min/avg ratio
- max_hat = Avg * q_high(segment) where q_high is empirical quantile of max/avg ratio

Confidence is based on segment sample size and how "central" the Avg value is.
"""

from typing import Dict, Optional, Any
import numpy as np
import pandas as pd

from src.utils.logging import get_logger
from .base import BaseLayerImputer, ImputationResult

logger = get_logger(__name__)


class RuleBasedImputer(BaseLayerImputer):
    """
    Rule-based imputation using segment-specific ratio quantiles.
    
    For each segment:
    - Compute ratio_min = Min / Avg and ratio_max = Max / Avg
    - Store quantiles (e.g., P25, P50, P75)
    - For imputation: min_hat = Avg * median_ratio_min, max_hat = Avg * median_ratio_max
    
    Confidence is based on:
    - Segment sample size (larger = more confident)
    - Whether Avg is within the common range for that segment
    """
    
    layer_name = "rule_based"
    
    def __init__(
        self,
        min_col: str,
        max_col: str,
        avg_col: str,
        segment_col: Optional[str] = None,
        n_avg_bins: int = 10,
        min_segment_size: int = 50,
        ratio_quantile: float = 0.5,  # Use median ratio by default
        random_state: int = 42,
    ):
        """
        Initialize rule-based imputer.
        
        Args:
            ratio_quantile: Quantile of ratio to use (0.5 = median)
        """
        super().__init__(
            min_col=min_col,
            max_col=max_col,
            avg_col=avg_col,
            segment_col=segment_col,
            n_avg_bins=n_avg_bins,
            min_segment_size=min_segment_size,
            random_state=random_state,
        )
        self.ratio_quantile = ratio_quantile
        
        # Fitted attributes
        self.segment_ratio_stats_: Dict[int, Dict[str, float]] = {}
        self.global_ratio_stats_: Dict[str, float] = {}
        self.segment_sample_sizes_: Dict[int, int] = {}
        self.max_segment_size_: int = 0
    
    def fit(self, X: pd.DataFrame, y=None) -> "RuleBasedImputer":
        """
        Fit rule-based imputer on clean data.
        
        Computes ratio statistics per segment.
        """
        # Get clean mask
        clean_mask = self._create_clean_mask(X)
        clean_df = X[clean_mask].copy()
        
        n_clean = len(clean_df)
        n_total = len(X)
        
        logger.info(f"[RuleBased] Fitting on {n_clean} clean rows ({100*n_clean/n_total:.1f}%)")
        
        # Compute Avg bins
        self.avg_bin_edges_ = self._compute_avg_bins(clean_df)
        
        # Compute ratios on clean data
        avg_vals = clean_df[self.avg_col].values
        min_vals = clean_df[self.min_col].values
        max_vals = clean_df[self.max_col].values
        
        # Avoid division by zero
        safe_avg = np.where(np.abs(avg_vals) < 1e-10, 1e-10, avg_vals)
        ratio_min = min_vals / safe_avg
        ratio_max = max_vals / safe_avg
        
        # Global statistics
        self.global_ratio_stats_ = {
            'ratio_min_q50': float(np.nanmedian(ratio_min)),
            'ratio_max_q50': float(np.nanmedian(ratio_max)),
            'ratio_min_q25': float(np.nanpercentile(ratio_min, 25)),
            'ratio_max_q75': float(np.nanpercentile(ratio_max, 75)),
            'ratio_min_std': float(np.nanstd(ratio_min)),
            'ratio_max_std': float(np.nanstd(ratio_max)),
            'avg_mean': float(np.nanmean(avg_vals)),
            'avg_std': float(np.nanstd(avg_vals)),
        }
        
        # Segment-specific statistics
        avg_bins = self._assign_avg_bin(avg_vals)
        segment_ids = self._compute_segment_id(clean_df, avg_bins)
        
        for seg_id in np.unique(segment_ids):
            seg_mask = segment_ids == seg_id
            n_seg = seg_mask.sum()
            
            if n_seg < self.min_segment_size:
                # Use global stats for small segments
                self.segment_ratio_stats_[int(seg_id)] = self.global_ratio_stats_.copy()
            else:
                seg_ratio_min = ratio_min[seg_mask]
                seg_ratio_max = ratio_max[seg_mask]
                seg_avg = avg_vals[seg_mask]
                
                self.segment_ratio_stats_[int(seg_id)] = {
                    'ratio_min_q50': float(np.nanpercentile(seg_ratio_min, 50)),
                    'ratio_max_q50': float(np.nanpercentile(seg_ratio_max, 50)),
                    'ratio_min_q25': float(np.nanpercentile(seg_ratio_min, 25)),
                    'ratio_max_q75': float(np.nanpercentile(seg_ratio_max, 75)),
                    'ratio_min_std': float(np.nanstd(seg_ratio_min)),
                    'ratio_max_std': float(np.nanstd(seg_ratio_max)),
                    'avg_mean': float(np.nanmean(seg_avg)),
                    'avg_std': float(np.nanstd(seg_avg) + 1e-10),
                }
            
            self.segment_sample_sizes_[int(seg_id)] = int(n_seg)
        
        self.max_segment_size_ = max(self.segment_sample_sizes_.values())
        self.is_fitted_ = True
        
        logger.info(f"[RuleBased] Fitted {len(self.segment_ratio_stats_)} segments")
        return self
    
    def predict(
        self, 
        X: pd.DataFrame, 
        invalid_mask: Optional[pd.Series] = None
    ) -> ImputationResult:
        """Generate predictions using segment ratio rules."""
        if not self.is_fitted_:
            raise ValueError("Imputer not fitted")
        
        if invalid_mask is None:
            invalid_mask = pd.Series(True, index=X.index)
        
        X_pred = X[invalid_mask].copy()
        n_pred = len(X_pred)
        
        if n_pred == 0:
            return ImputationResult(
                min_pred=np.array([]),
                max_pred=np.array([]),
                confidence=np.array([]),
                method_name=self.layer_name,
            )
        
        avg_vals = X_pred[self.avg_col].values
        avg_bins = self._assign_avg_bin(avg_vals)
        segment_ids = self._compute_segment_id(X_pred, avg_bins)
        
        min_pred = np.zeros(n_pred)
        max_pred = np.zeros(n_pred)
        confidence = np.zeros(n_pred)
        
        for i in range(n_pred):
            seg_id = int(segment_ids[i])
            avg_val = avg_vals[i]
            
            # Get segment stats (fallback to global)
            stats = self.segment_ratio_stats_.get(seg_id, self.global_ratio_stats_)
            
            # Compute predictions using median ratios
            safe_avg = avg_val if abs(avg_val) > 1e-10 else 1e-10
            min_pred[i] = safe_avg * stats['ratio_min_q50']
            max_pred[i] = safe_avg * stats['ratio_max_q50']
            
            # Compute confidence
            seg_size = self.segment_sample_sizes_.get(seg_id, 0)
            size_conf = min(1.0, seg_size / self.min_segment_size)
            
            # Check if Avg is within normal range for segment
            avg_mean = stats.get('avg_mean', 0)
            avg_std = stats.get('avg_std', 1e-10)
            z_score = abs(avg_val - avg_mean) / avg_std
            range_conf = np.exp(-0.5 * z_score)  # Gaussian penalty
            
            confidence[i] = 0.5 * size_conf + 0.5 * range_conf
        
        return ImputationResult(
            min_pred=min_pred,
            max_pred=max_pred,
            confidence=confidence,
            method_name=self.layer_name,
            segment_ids=segment_ids,
            metadata={
                'n_segments': len(self.segment_ratio_stats_),
                'global_ratio_min': self.global_ratio_stats_['ratio_min_q50'],
                'global_ratio_max': self.global_ratio_stats_['ratio_max_q50'],
            }
        )
