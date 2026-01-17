"""
Quantile Matching Imputation Layer.

Matches empirical CDF of ratio distributions per segment.
For each row to impute:
1. Identify the segment (Avg bin × optional categorical)
2. Map the row's Avg quantile within segment to corresponding ratio quantiles
3. Apply ratios to get Min/Max predictions

This preserves the statistical properties of the clean data distribution.
"""

from typing import Dict, Optional, Any, Tuple
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.utils.logging import get_logger
from .base import BaseLayerImputer, ImputationResult

logger = get_logger(__name__)


class QuantileMatchingImputer(BaseLayerImputer):
    """
    Quantile matching imputation.
    
    For each segment, builds empirical CDFs of:
    - ratio_min = Min / Avg
    - ratio_max = Max / Avg
    
    For imputation:
    - Compute the quantile of the row's Avg within the segment
    - Use that quantile to look up corresponding ratio values
    - Apply: min_hat = Avg * ratio_min_q, max_hat = Avg * ratio_max_q
    
    Confidence based on:
    - Segment sample size
    - How close Avg is to the "center" of the segment distribution (avoid extrapolation)
    """
    
    layer_name = "quantile_matching"
    
    def __init__(
        self,
        min_col: str,
        max_col: str,
        avg_col: str,
        segment_col: Optional[str] = None,
        n_avg_bins: int = 10,
        min_segment_size: int = 50,
        n_quantiles: int = 100,  # Resolution of empirical CDF
        random_state: int = 42,
    ):
        """
        Initialize quantile matching imputer.
        
        Args:
            n_quantiles: Number of quantile points for CDF approximation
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
        self.n_quantiles = n_quantiles
        
        # Fitted attributes
        self.segment_cdfs_: Dict[int, Dict[str, np.ndarray]] = {}
        self.global_cdf_: Dict[str, np.ndarray] = {}
        self.segment_avg_ranges_: Dict[int, Tuple[float, float]] = {}
    
    def _build_cdf(
        self, 
        ratio_min: np.ndarray, 
        ratio_max: np.ndarray,
        avg_vals: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Build empirical CDF tables for ratios.
        
        Returns dict with:
        - quantiles: array of quantile points [0, 0.01, ..., 1.0]
        - ratio_min_q: ratio_min values at each quantile
        - ratio_max_q: ratio_max values at each quantile
        - avg_q: Avg values at each quantile
        """
        quantiles = np.linspace(0, 1, self.n_quantiles + 1)
        
        # Remove NaN/Inf
        valid = np.isfinite(ratio_min) & np.isfinite(ratio_max) & np.isfinite(avg_vals)
        ratio_min = ratio_min[valid]
        ratio_max = ratio_max[valid]
        avg_vals = avg_vals[valid]
        
        if len(ratio_min) == 0:
            # Return defaults
            return {
                'quantiles': quantiles,
                'ratio_min_q': np.ones(len(quantiles)) * 0.5,
                'ratio_max_q': np.ones(len(quantiles)) * 1.5,
                'avg_q': np.zeros(len(quantiles)),
            }
        
        return {
            'quantiles': quantiles,
            'ratio_min_q': np.percentile(ratio_min, quantiles * 100),
            'ratio_max_q': np.percentile(ratio_max, quantiles * 100),
            'avg_q': np.percentile(avg_vals, quantiles * 100),
        }
    
    def fit(self, X: pd.DataFrame, y=None) -> "QuantileMatchingImputer":
        """
        Fit quantile matching imputer on clean data.
        
        Builds CDF tables per segment.
        """
        clean_mask = self._create_clean_mask(X)
        clean_df = X[clean_mask].copy()
        
        n_clean = len(clean_df)
        logger.info(f"[QuantileMatching] Fitting on {n_clean} clean rows")
        
        # Compute Avg bins
        self.avg_bin_edges_ = self._compute_avg_bins(clean_df)
        
        # Compute ratios
        avg_vals = clean_df[self.avg_col].values
        min_vals = clean_df[self.min_col].values
        max_vals = clean_df[self.max_col].values
        
        safe_avg = np.where(np.abs(avg_vals) < 1e-10, 1e-10, avg_vals)
        ratio_min = min_vals / safe_avg
        ratio_max = max_vals / safe_avg
        
        # Global CDF
        self.global_cdf_ = self._build_cdf(ratio_min, ratio_max, avg_vals)
        
        # Segment CDFs
        avg_bins = self._assign_avg_bin(avg_vals)
        segment_ids = self._compute_segment_id(clean_df, avg_bins)
        
        for seg_id in np.unique(segment_ids):
            seg_mask = segment_ids == seg_id
            n_seg = seg_mask.sum()
            
            if n_seg < self.min_segment_size:
                self.segment_cdfs_[int(seg_id)] = self.global_cdf_.copy()
            else:
                self.segment_cdfs_[int(seg_id)] = self._build_cdf(
                    ratio_min[seg_mask],
                    ratio_max[seg_mask],
                    avg_vals[seg_mask],
                )
            
            seg_avg = avg_vals[seg_mask]
            self.segment_avg_ranges_[int(seg_id)] = (
                float(np.min(seg_avg)) if len(seg_avg) > 0 else 0.0,
                float(np.max(seg_avg)) if len(seg_avg) > 0 else 0.0,
            )
        
        self.is_fitted_ = True
        logger.info(f"[QuantileMatching] Fitted {len(self.segment_cdfs_)} segment CDFs")
        return self
    
    def _lookup_ratios_by_avg_quantile(
        self, 
        avg_val: float, 
        cdf: Dict[str, np.ndarray]
    ) -> Tuple[float, float]:
        """
        Look up ratio values based on Avg quantile position.
        
        Args:
            avg_val: The Avg value to look up
            cdf: CDF dictionary with 'avg_q', 'ratio_min_q', 'ratio_max_q'
            
        Returns:
            (ratio_min, ratio_max) at the corresponding quantile
        """
        avg_q = cdf['avg_q']
        
        # Find quantile position of avg_val
        if avg_val <= avg_q[0]:
            q_idx = 0
        elif avg_val >= avg_q[-1]:
            q_idx = len(avg_q) - 1
        else:
            # Interpolate
            q_idx = np.searchsorted(avg_q, avg_val)
        
        # Clamp to valid range
        q_idx = min(q_idx, len(cdf['ratio_min_q']) - 1)
        
        return cdf['ratio_min_q'][q_idx], cdf['ratio_max_q'][q_idx]
    
    def predict(
        self, 
        X: pd.DataFrame, 
        invalid_mask: Optional[pd.Series] = None
    ) -> ImputationResult:
        """Generate predictions using quantile matching."""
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
            
            # Get segment CDF (fallback to global)
            cdf = self.segment_cdfs_.get(seg_id, self.global_cdf_)
            
            # Look up ratios
            ratio_min, ratio_max = self._lookup_ratios_by_avg_quantile(avg_val, cdf)
            
            # Compute predictions
            safe_avg = avg_val if abs(avg_val) > 1e-10 else 1e-10
            min_pred[i] = safe_avg * ratio_min
            max_pred[i] = safe_avg * ratio_max
            
            # Compute confidence
            # Higher if within known Avg range (no extrapolation)
            avg_range = self.segment_avg_ranges_.get(seg_id, (-np.inf, np.inf))
            if avg_range[0] <= avg_val <= avg_range[1]:
                range_conf = 1.0
            else:
                # Penalize extrapolation
                dist = min(abs(avg_val - avg_range[0]), abs(avg_val - avg_range[1]))
                range_span = max(abs(avg_range[1] - avg_range[0]), 1e-10)
                range_conf = np.exp(-dist / range_span)
            
            # CDF sample size confidence
            n_cdf_samples = len(cdf['quantiles'])
            size_conf = min(1.0, n_cdf_samples / self.n_quantiles)
            
            confidence[i] = 0.6 * range_conf + 0.4 * size_conf
        
        return ImputationResult(
            min_pred=min_pred,
            max_pred=max_pred,
            confidence=confidence,
            method_name=self.layer_name,
            segment_ids=segment_ids,
            metadata={
                'n_segments': len(self.segment_cdfs_),
                'n_quantiles': self.n_quantiles,
            }
        )
