"""
Method Selector for Multi-Layer Imputation.

Provides mechanisms to select the best imputation method:
1. best_per_segment: Choose method with lowest MAE per segment
2. weighted_ensemble: Weighted average based on method performance
3. voting: Median of predictions weighted by confidence

The selector is trained on held-out clean data to evaluate each method.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils.logging import get_logger
from .base import BaseLayerImputer, ImputationResult

logger = get_logger(__name__)


@dataclass
class MethodEvaluation:
    """Evaluation results for a single method."""
    method_name: str
    overall_mae_min: float
    overall_mae_max: float
    overall_combined_mae: float
    segment_mae: Dict[int, float]  # segment_id -> combined_mae
    avg_confidence: float


class MethodSelector:
    """
    Meta-selector for choosing the best imputation method.
    
    Supports three modes:
    1. best_per_segment: Select method with lowest MAE for each segment
    2. weighted_ensemble: Weighted average of predictions
    3. voting: Median/trimmed mean of predictions
    """
    
    def __init__(
        self,
        mode: str = "best_per_segment",
        n_avg_bins: int = 10,
        validation_fraction: float = 0.2,
        min_segment_samples: int = 30,
        ensemble_normalize: bool = True,
        random_state: int = 42,
    ):
        """
        Initialize method selector.
        
        Args:
            mode: Selection mode (best_per_segment, weighted_ensemble, voting)
            n_avg_bins: Number of Avg bins for segmentation
            validation_fraction: Fraction of clean data for validation
            min_segment_samples: Minimum samples for segment-level selection
            ensemble_normalize: Whether to normalize weights
            random_state: Random seed
        """
        self.mode = mode
        self.n_avg_bins = n_avg_bins
        self.validation_fraction = validation_fraction
        self.min_segment_samples = min_segment_samples
        self.ensemble_normalize = ensemble_normalize
        self.random_state = random_state
        
        # Fitted attributes
        self.is_fitted_ = False
        self.method_evaluations_: Dict[str, MethodEvaluation] = {}
        self.segment_best_method_: Dict[int, str] = {}
        self.method_weights_: Dict[str, float] = {}
        self.avg_bin_edges_: Optional[np.ndarray] = None
        self.fallback_method_: str = ""
    
    def _compute_avg_bins(self, avg_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute bin edges and assignments."""
        percentiles = np.linspace(0, 100, self.n_avg_bins + 1)
        bin_edges = np.percentile(avg_values, percentiles)
        bin_edges = np.unique(bin_edges)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        
        bin_assignments = np.digitize(avg_values, bin_edges) - 1
        return bin_edges, bin_assignments
    
    def fit(
        self,
        X: pd.DataFrame,
        layers: Dict[str, BaseLayerImputer],
        min_col: str,
        max_col: str,
        avg_col: str,
    ) -> "MethodSelector":
        """
        Fit selector by evaluating all methods on validation data.
        
        Args:
            X: Full DataFrame (selector uses clean rows for validation)
            layers: Dict of fitted imputation layers
            min_col, max_col, avg_col: Column names
        """
        # Get clean rows
        min_vals = X[min_col].values
        max_vals = X[max_col].values
        avg_vals = X[avg_col].values
        
        clean_mask = (
            (min_vals <= max_vals) &
            np.isfinite(min_vals) &
            np.isfinite(max_vals) &
            np.isfinite(avg_vals)
        )
        clean_df = X[clean_mask].copy()
        n_clean = len(clean_df)
        
        logger.info(f"[Selector] Evaluating {len(layers)} methods on {n_clean} clean rows")
        
        # Split clean data into train/validation
        np.random.seed(self.random_state)
        n_val = int(n_clean * self.validation_fraction)
        val_idx = np.random.choice(n_clean, n_val, replace=False)
        
        val_df = clean_df.iloc[val_idx].copy()
        y_min_val = val_df[min_col].values
        y_max_val = val_df[max_col].values
        avg_val = val_df[avg_col].values
        
        # Compute validation segments
        self.avg_bin_edges_, val_segments = self._compute_avg_bins(avg_val)
        
        # Evaluate each method
        for method_name, layer in layers.items():
            logger.info(f"[Selector] Evaluating {method_name}...")
            
            # Get predictions on validation set (pretend all rows need imputation)
            result = layer.predict(val_df, pd.Series(True, index=val_df.index))
            
            if result.n_samples == 0:
                continue
            
            # Overall metrics
            err_min = np.abs(y_min_val - result.min_pred)
            err_max = np.abs(y_max_val - result.max_pred)
            
            overall_mae_min = float(np.mean(err_min))
            overall_mae_max = float(np.mean(err_max))
            overall_combined = (overall_mae_min + overall_mae_max) / 2
            
            # Segment metrics
            segment_mae = {}
            for seg_id in np.unique(val_segments):
                seg_mask = val_segments == seg_id
                if seg_mask.sum() >= self.min_segment_samples:
                    seg_err_min = np.mean(err_min[seg_mask])
                    seg_err_max = np.mean(err_max[seg_mask])
                    segment_mae[int(seg_id)] = float((seg_err_min + seg_err_max) / 2)
            
            self.method_evaluations_[method_name] = MethodEvaluation(
                method_name=method_name,
                overall_mae_min=overall_mae_min,
                overall_mae_max=overall_mae_max,
                overall_combined_mae=overall_combined,
                segment_mae=segment_mae,
                avg_confidence=float(np.mean(result.confidence)),
            )
        
        # Determine best method per segment
        all_segments = set()
        for eval_result in self.method_evaluations_.values():
            all_segments.update(eval_result.segment_mae.keys())
        
        for seg_id in all_segments:
            best_method = None
            best_mae = float('inf')
            
            for method_name, eval_result in self.method_evaluations_.items():
                seg_mae = eval_result.segment_mae.get(seg_id, eval_result.overall_combined_mae)
                if seg_mae < best_mae:
                    best_mae = seg_mae
                    best_method = method_name
            
            if best_method:
                self.segment_best_method_[seg_id] = best_method
        
        # Compute method weights for ensemble
        eps = 1e-6
        for method_name, eval_result in self.method_evaluations_.items():
            weight = 1.0 / (eval_result.overall_combined_mae + eps)
            self.method_weights_[method_name] = weight
        
        if self.ensemble_normalize and self.method_weights_:
            total_weight = sum(self.method_weights_.values())
            self.method_weights_ = {k: v / total_weight for k, v in self.method_weights_.items()}
        
        # Fallback method (overall best)
        if self.method_evaluations_:
            self.fallback_method_ = min(
                self.method_evaluations_.keys(),
                key=lambda m: self.method_evaluations_[m].overall_combined_mae
            )
        
        self.is_fitted_ = True
        logger.info(f"[Selector] Fitted. Best overall: {self.fallback_method_}")
        logger.info(f"[Selector] Method weights: {self.method_weights_}")
        
        return self
    
    def select(
        self,
        avg_values: np.ndarray,
        predictions: Dict[str, ImputationResult],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Select best predictions for each row.
        
        Args:
            avg_values: Avg values for segment assignment
            predictions: Dict of method_name -> ImputationResult
            
        Returns:
            Tuple of (min_final, max_final, confidence_final, method_ids)
        """
        if not self.is_fitted_:
            raise ValueError("Selector not fitted")
        
        n_samples = len(avg_values)
        
        if n_samples == 0:
            return (
                np.array([]),
                np.array([]),
                np.array([]),
                np.array([]),
            )
        
        # Assign segments
        segments = np.digitize(avg_values, self.avg_bin_edges_) - 1
        
        # Initialize outputs
        min_final = np.zeros(n_samples)
        max_final = np.zeros(n_samples)
        confidence_final = np.zeros(n_samples)
        method_ids = np.zeros(n_samples, dtype=int)
        
        method_names = list(predictions.keys())
        method_to_id = {m: i for i, m in enumerate(method_names)}
        
        if self.mode == "best_per_segment":
            for i in range(n_samples):
                seg_id = int(segments[i])
                best_method = self.segment_best_method_.get(seg_id, self.fallback_method_)
                
                if best_method in predictions:
                    result = predictions[best_method]
                    min_final[i] = result.min_pred[i]
                    max_final[i] = result.max_pred[i]
                    confidence_final[i] = result.confidence[i]
                    method_ids[i] = method_to_id.get(best_method, 0)
                else:
                    # Fallback to first available
                    for method_name, result in predictions.items():
                        min_final[i] = result.min_pred[i]
                        max_final[i] = result.max_pred[i]
                        confidence_final[i] = result.confidence[i]
                        method_ids[i] = method_to_id.get(method_name, 0)
                        break
        
        elif self.mode == "weighted_ensemble":
            for i in range(n_samples):
                weighted_min = 0.0
                weighted_max = 0.0
                weighted_conf = 0.0
                total_weight = 0.0
                best_weight = 0.0
                best_method_id = 0
                
                for method_name, result in predictions.items():
                    weight = self.method_weights_.get(method_name, 0.1)
                    weighted_min += weight * result.min_pred[i]
                    weighted_max += weight * result.max_pred[i]
                    weighted_conf += weight * result.confidence[i]
                    total_weight += weight
                    
                    if weight > best_weight:
                        best_weight = weight
                        best_method_id = method_to_id.get(method_name, 0)
                
                if total_weight > 0:
                    min_final[i] = weighted_min / total_weight
                    max_final[i] = weighted_max / total_weight
                    confidence_final[i] = weighted_conf / total_weight
                    method_ids[i] = best_method_id
        
        elif self.mode == "voting":
            for i in range(n_samples):
                min_candidates = []
                max_candidates = []
                conf_candidates = []
                weights = []
                
                for method_name, result in predictions.items():
                    min_candidates.append(result.min_pred[i])
                    max_candidates.append(result.max_pred[i])
                    conf_candidates.append(result.confidence[i])
                    weights.append(result.confidence[i])
                
                # Weighted median
                if len(min_candidates) > 0:
                    min_arr = np.array(min_candidates)
                    max_arr = np.array(max_candidates)
                    weights_arr = np.array(weights)
                    weights_arr = weights_arr / (weights_arr.sum() + 1e-10)
                    
                    # Simple weighted average for voting
                    min_final[i] = np.average(min_arr, weights=weights_arr)
                    max_final[i] = np.average(max_arr, weights=weights_arr)
                    confidence_final[i] = np.mean(conf_candidates)
                    method_ids[i] = np.argmax(weights)
        
        return min_final, max_final, confidence_final, method_ids
    
    def get_evaluation_summary(self) -> Dict[str, Any]:
        """Get summary of method evaluations."""
        return {
            'mode': self.mode,
            'fallback_method': self.fallback_method_,
            'method_weights': self.method_weights_,
            'segment_best_method': {str(k): v for k, v in self.segment_best_method_.items()},
            'method_evaluations': {
                name: {
                    'overall_mae_min': eval_result.overall_mae_min,
                    'overall_mae_max': eval_result.overall_mae_max,
                    'overall_combined_mae': eval_result.overall_combined_mae,
                    'avg_confidence': eval_result.avg_confidence,
                    'n_segments_evaluated': len(eval_result.segment_mae),
                }
                for name, eval_result in self.method_evaluations_.items()
            }
        }
    
    def save(self, path: str) -> None:
        """Save selector to JSON."""
        data = {
            'mode': self.mode,
            'n_avg_bins': self.n_avg_bins,
            'min_segment_samples': self.min_segment_samples,
            'fallback_method': self.fallback_method_,
            'method_weights': self.method_weights_,
            'segment_best_method': {str(k): v for k, v in self.segment_best_method_.items()},
            'avg_bin_edges': self.avg_bin_edges_.tolist() if self.avg_bin_edges_ is not None else [],
            'evaluations': self.get_evaluation_summary(),
        }
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"[Selector] Saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> "MethodSelector":
        """Load selector from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        selector = cls(
            mode=data['mode'],
            n_avg_bins=data['n_avg_bins'],
            min_segment_samples=data['min_segment_samples'],
        )
        selector.fallback_method_ = data['fallback_method']
        selector.method_weights_ = data['method_weights']
        selector.segment_best_method_ = {int(k): v for k, v in data['segment_best_method'].items()}
        selector.avg_bin_edges_ = np.array(data['avg_bin_edges'])
        selector.is_fitted_ = True
        
        return selector
