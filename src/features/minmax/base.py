"""
Base interface for imputation layers.

Each layer must implement:
- fit(X, clean_mask): Train on clean data
- predict(X, invalid_mask): Generate predictions with confidence
- get_validation_metrics(X, y_true, mask): Evaluate predictions
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


@dataclass
class ImputationResult:
    """Container for imputation predictions with confidence scores."""
    
    min_pred: np.ndarray  # Predicted Min values
    max_pred: np.ndarray  # Predicted Max values
    confidence: np.ndarray  # Confidence scores (0-1)
    method_name: str  # Name of the method
    segment_ids: Optional[np.ndarray] = None  # Segment assignments
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate shapes."""
        n = len(self.min_pred)
        assert len(self.max_pred) == n, "min_pred and max_pred must have same length"
        assert len(self.confidence) == n, "confidence must have same length as predictions"
        if self.segment_ids is not None:
            assert len(self.segment_ids) == n, "segment_ids must have same length"
    
    @property
    def n_samples(self) -> int:
        return len(self.min_pred)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'min_pred': self.min_pred.tolist(),
            'max_pred': self.max_pred.tolist(),
            'confidence': self.confidence.tolist(),
            'method_name': self.method_name,
            'segment_ids': self.segment_ids.tolist() if self.segment_ids is not None else None,
            'metadata': self.metadata,
        }


class BaseLayerImputer(ABC, BaseEstimator):
    """
    Abstract base class for imputation layers.
    
    Each layer must be able to:
    1. Fit on clean data (where Min <= Max and values are valid)
    2. Predict Min/Max values for invalid rows with confidence scores
    3. Provide validation metrics for method selection
    """
    
    # Layer name (override in subclass)
    layer_name: str = "base"
    
    def __init__(
        self,
        min_col: str,
        max_col: str,
        avg_col: str,
        segment_col: Optional[str] = None,
        n_avg_bins: int = 10,
        min_segment_size: int = 50,
        random_state: int = 42,
    ):
        """
        Initialize base imputer.
        
        Args:
            min_col: Column name for Min value
            max_col: Column name for Max value
            avg_col: Column name for Avg value
            segment_col: Optional categorical column for segmentation
            n_avg_bins: Number of bins for Avg-based segmentation
            min_segment_size: Minimum samples per segment
            random_state: Random seed
        """
        self.min_col = min_col
        self.max_col = max_col
        self.avg_col = avg_col
        self.segment_col = segment_col
        self.n_avg_bins = n_avg_bins
        self.min_segment_size = min_segment_size
        self.random_state = random_state
        
        self.is_fitted_ = False
        self.avg_bin_edges_: Optional[np.ndarray] = None
        self.segment_stats_: Dict[int, Dict] = {}
    
    def _create_clean_mask(self, df: pd.DataFrame) -> pd.Series:
        """
        Create mask for clean rows (valid for training).
        
        Clean rows satisfy:
        - Min <= Max
        - Min, Max, Avg are finite (not NaN, not infinite)
        """
        min_vals = df[self.min_col]
        max_vals = df[self.max_col]
        avg_vals = df[self.avg_col]
        
        valid = (
            (min_vals <= max_vals) &
            np.isfinite(min_vals) &
            np.isfinite(max_vals) &
            np.isfinite(avg_vals)
        )
        return valid
    
    def _create_invalid_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for invalid rows (need imputation)."""
        min_vals = df[self.min_col]
        max_vals = df[self.max_col]
        
        invalid = (
            (min_vals > max_vals) |
            ~np.isfinite(min_vals) |
            ~np.isfinite(max_vals)
        )
        return invalid
    
    def _compute_avg_bins(self, clean_df: pd.DataFrame) -> np.ndarray:
        """
        Compute bin edges for Avg column based on clean data.
        
        Returns:
            Array of bin edges
        """
        avg_vals = clean_df[self.avg_col].values
        
        # Use percentile-based bins for robustness
        percentiles = np.linspace(0, 100, self.n_avg_bins + 1)
        bin_edges = np.percentile(avg_vals, percentiles)
        
        # Ensure unique edges
        bin_edges = np.unique(bin_edges)
        
        # Extend edges to cover full range
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        
        return bin_edges
    
    def _assign_avg_bin(self, avg_values: np.ndarray) -> np.ndarray:
        """Assign Avg values to bins."""
        if self.avg_bin_edges_ is None:
            return np.zeros(len(avg_values), dtype=int)
        return np.digitize(avg_values, self.avg_bin_edges_) - 1
    
    def _compute_segment_id(
        self, 
        df: pd.DataFrame, 
        avg_bins: np.ndarray
    ) -> np.ndarray:
        """
        Compute segment IDs combining Avg bins and optional categorical.
        
        Returns:
            Array of segment IDs
        """
        if self.segment_col is not None and self.segment_col in df.columns:
            # Combine avg_bin with categorical
            cat_vals = df[self.segment_col].astype(str).values
            unique_cats = np.unique(cat_vals)
            cat_to_int = {c: i for i, c in enumerate(unique_cats)}
            cat_ints = np.array([cat_to_int[c] for c in cat_vals])
            
            # segment_id = avg_bin * n_cats + cat_int
            n_cats = len(unique_cats)
            segment_ids = avg_bins * n_cats + cat_ints
        else:
            segment_ids = avg_bins
        
        return segment_ids
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y=None) -> "BaseLayerImputer":
        """
        Fit imputer on data (uses only clean rows).
        
        Args:
            X: Input DataFrame
            y: Ignored
            
        Returns:
            self
        """
        pass
    
    @abstractmethod
    def predict(
        self, 
        X: pd.DataFrame, 
        invalid_mask: Optional[pd.Series] = None
    ) -> ImputationResult:
        """
        Generate predictions for invalid rows.
        
        Args:
            X: Input DataFrame
            invalid_mask: Optional mask for rows to impute (if None, uses all)
            
        Returns:
            ImputationResult with predictions and confidence
        """
        pass
    
    def evaluate(
        self,
        X: pd.DataFrame,
        y_min_true: np.ndarray,
        y_max_true: np.ndarray,
        mask: Optional[pd.Series] = None,
    ) -> Dict[str, float]:
        """
        Evaluate predictions on held-out data.
        
        Args:
            X: Input DataFrame
            y_min_true: True Min values
            y_max_true: True Max values
            mask: Optional mask for subset
            
        Returns:
            Dict with metrics: mae_min, mae_max, rmse_min, rmse_max, combined_mae
        """
        result = self.predict(X, mask)
        
        min_err = y_min_true - result.min_pred
        max_err = y_max_true - result.max_pred
        
        metrics = {
            'mae_min': np.mean(np.abs(min_err)),
            'mae_max': np.mean(np.abs(max_err)),
            'rmse_min': np.sqrt(np.mean(min_err ** 2)),
            'rmse_max': np.sqrt(np.mean(max_err ** 2)),
            'combined_mae': (np.mean(np.abs(min_err)) + np.mean(np.abs(max_err))) / 2,
            'combined_rmse': np.sqrt((np.mean(min_err ** 2) + np.mean(max_err ** 2)) / 2),
        }
        
        return metrics
    
    def get_segment_metrics(
        self,
        X: pd.DataFrame,
        y_min_true: np.ndarray,
        y_max_true: np.ndarray,
        segment_ids: np.ndarray,
    ) -> Dict[int, Dict[str, float]]:
        """
        Compute metrics per segment.
        
        Returns:
            Dict mapping segment_id to metrics
        """
        result = self.predict(X)
        
        segment_metrics = {}
        for seg_id in np.unique(segment_ids):
            seg_mask = segment_ids == seg_id
            if seg_mask.sum() == 0:
                continue
            
            min_err = y_min_true[seg_mask] - result.min_pred[seg_mask]
            max_err = y_max_true[seg_mask] - result.max_pred[seg_mask]
            
            segment_metrics[int(seg_id)] = {
                'n_samples': int(seg_mask.sum()),
                'mae_min': float(np.mean(np.abs(min_err))),
                'mae_max': float(np.mean(np.abs(max_err))),
                'combined_mae': float((np.mean(np.abs(min_err)) + np.mean(np.abs(max_err))) / 2),
            }
        
        return segment_metrics
