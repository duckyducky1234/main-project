"""
Multi-Layer MinMax Imputation Pipeline.

Orchestrates the full imputation process:
1. Identify invalid rows (Min > Max or missing)
2. Fit all imputation layers on clean data
3. Generate candidate predictions from each layer
4. Use selector to choose best predictions per row/segment
5. Apply business constraints
6. Generate quality reports

This is the main entry point for Min/Max imputation.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import pickle
import json

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.utils.logging import get_logger
from .base import BaseLayerImputer, ImputationResult
from .rule_based import RuleBasedImputer
from .quantile_matching import QuantileMatchingImputer
from .clustering import ClusteringImputer
from .regression import RegressionImputer
from .selector import MethodSelector
from .constraints import ConstraintEnforcer, ConstraintResult, create_enforcer_from_config

logger = get_logger(__name__)


@dataclass
class ImputationStats:
    """Statistics from imputation run."""
    n_total: int = 0
    n_invalid: int = 0
    n_imputed: int = 0
    method_counts: Dict[str, int] = field(default_factory=dict)
    avg_confidence: float = 0.0
    constraint_fixes: Dict[str, int] = field(default_factory=dict)
    ks_stats: Dict[str, float] = field(default_factory=dict)
    runtime_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'n_total': self.n_total,
            'n_invalid': self.n_invalid,
            'n_imputed': self.n_imputed,
            'invalid_rate': self.n_invalid / max(self.n_total, 1),
            'method_counts': self.method_counts,
            'avg_confidence': self.avg_confidence,
            'constraint_fixes': self.constraint_fixes,
            'ks_stats': self.ks_stats,
            'runtime_seconds': self.runtime_seconds,
        }


class MultiLayerMinMaxImputer:
    """
    Multi-layer imputation system for Min > Max violations.
    
    Combines multiple imputation methods:
    - Rule-based: Segment-specific ratio statistics
    - Quantile Matching: Empirical CDF matching
    - Clustering: KMeans-based imputation
    - Regression: Ridge/Huber regression
    
    Uses a meta-selector to choose the best method per row/segment.
    """
    
    LAYER_CLASSES = {
        'rule_based': RuleBasedImputer,
        'quantile_matching': QuantileMatchingImputer,
        'clustering': ClusteringImputer,
        'regression': RegressionImputer,
    }
    
    def __init__(
        self,
        min_col: str,
        max_col: str,
        avg_col: str,
        name: str = "default",
        methods: Optional[List[str]] = None,
        selector_mode: str = "best_per_segment",
        n_avg_bins: int = 10,
        min_segment_size: int = 50,
        clustering_k: int = 20,
        clustering_features: Optional[List[str]] = None,
        regression_features: Optional[List[str]] = None,
        regression_model: str = "ridge",
        constraints_config: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        """
        Initialize multi-layer imputer.
        
        Args:
            min_col: Column name for Min values
            max_col: Column name for Max values
            avg_col: Column name for Avg values
            name: Name for logging/saving
            methods: List of methods to use (default: all)
            selector_mode: Selection strategy
            n_avg_bins: Number of Avg bins for segmentation
            min_segment_size: Minimum samples per segment
            clustering_k: Number of clusters
            clustering_features: Features for clustering
            regression_features: Features for regression
            regression_model: Type of regression model
            constraints_config: Constraint configuration
            random_state: Random seed
        """
        self.min_col = min_col
        self.max_col = max_col
        self.avg_col = avg_col
        self.name = name
        self.methods = methods or ['rule_based', 'quantile_matching', 'clustering', 'regression']
        self.selector_mode = selector_mode
        self.n_avg_bins = n_avg_bins
        self.min_segment_size = min_segment_size
        self.clustering_k = clustering_k
        self.clustering_features = clustering_features
        self.regression_features = regression_features
        self.regression_model = regression_model
        self.constraints_config = constraints_config or {'enforce_min_le_max': True}
        self.random_state = random_state
        
        # Fitted attributes
        self.layers_: Dict[str, BaseLayerImputer] = {}
        self.selector_: Optional[MethodSelector] = None
        self.enforcer_: Optional[ConstraintEnforcer] = None
        self.is_fitted_ = False
        self.fit_stats_: Dict[str, Any] = {}
        self.last_run_stats_: Optional[ImputationStats] = None
    
    def _create_invalid_mask(self, df: pd.DataFrame) -> pd.Series:
        """Identify rows needing imputation."""
        min_vals = df[self.min_col]
        max_vals = df[self.max_col]
        
        invalid = (
            (min_vals > max_vals) |
            pd.isna(min_vals) |
            pd.isna(max_vals) |
            ~np.isfinite(min_vals.fillna(0)) |
            ~np.isfinite(max_vals.fillna(0))
        )
        return invalid
    
    def _create_layers(self) -> Dict[str, BaseLayerImputer]:
        """Create imputation layer instances."""
        layers = {}
        
        common_kwargs = {
            'min_col': self.min_col,
            'max_col': self.max_col,
            'avg_col': self.avg_col,
            'n_avg_bins': self.n_avg_bins,
            'min_segment_size': self.min_segment_size,
            'random_state': self.random_state,
        }
        
        if 'rule_based' in self.methods:
            layers['rule_based'] = RuleBasedImputer(**common_kwargs)
        
        if 'quantile_matching' in self.methods:
            layers['quantile_matching'] = QuantileMatchingImputer(**common_kwargs)
        
        if 'clustering' in self.methods:
            feature_cols = self.clustering_features or [self.avg_col]
            layers['clustering'] = ClusteringImputer(
                **common_kwargs,
                n_clusters=self.clustering_k,
                feature_cols=feature_cols,
            )
        
        if 'regression' in self.methods:
            layers['regression'] = RegressionImputer(
                **common_kwargs,
                feature_cols=self.regression_features,
                model_type=self.regression_model,
            )
        
        return layers
    
    def fit(self, X: pd.DataFrame, y=None) -> "MultiLayerMinMaxImputer":
        """
        Fit all layers and selector on data.
        
        Args:
            X: Input DataFrame
            y: Ignored
            
        Returns:
            self
        """
        start_time = datetime.now()
        logger.info("=" * 60)
        logger.info(f"FITTING MULTI-LAYER MINMAX IMPUTER [{self.name}]")
        logger.info("=" * 60)
        
        n_total = len(X)
        invalid_mask = self._create_invalid_mask(X)
        n_invalid = invalid_mask.sum()
        
        logger.info(f"Total rows: {n_total}, Invalid: {n_invalid} ({100*n_invalid/n_total:.1f}%)")
        
        # Create and fit layers
        self.layers_ = self._create_layers()
        
        for method_name, layer in self.layers_.items():
            logger.info(f"Fitting layer: {method_name}")
            layer.fit(X)
        
        # Fit selector
        logger.info(f"Fitting selector (mode={self.selector_mode})...")
        self.selector_ = MethodSelector(
            mode=self.selector_mode,
            n_avg_bins=self.n_avg_bins,
            min_segment_samples=self.min_segment_size,
            random_state=self.random_state,
        )
        self.selector_.fit(
            X=X,
            layers=self.layers_,
            min_col=self.min_col,
            max_col=self.max_col,
            avg_col=self.avg_col,
        )
        
        # Create constraint enforcer
        self.enforcer_ = create_enforcer_from_config(self.constraints_config)
        
        # Store fit statistics
        elapsed = (datetime.now() - start_time).total_seconds()
        self.fit_stats_ = {
            'n_total': n_total,
            'n_invalid': int(n_invalid),
            'methods_fitted': list(self.layers_.keys()),
            'selector_mode': self.selector_mode,
            'fit_time_seconds': elapsed,
            'selector_summary': self.selector_.get_evaluation_summary(),
        }
        
        self.is_fitted_ = True
        logger.info(f"Multi-layer imputer fitted in {elapsed:.2f}s")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply imputation to invalid rows.
        
        Args:
            X: Input DataFrame
            
        Returns:
            DataFrame with imputed values
        """
        if not self.is_fitted_:
            raise ValueError("Imputer not fitted. Call fit() first.")
        
        start_time = datetime.now()
        X = X.copy()
        
        # Identify invalid rows
        invalid_mask = self._create_invalid_mask(X)
        n_invalid = invalid_mask.sum()
        n_total = len(X)
        
        if n_invalid == 0:
            logger.info(f"[{self.name}] No invalid rows to impute")
            return X
        
        logger.info(f"[{self.name}] Imputing {n_invalid} invalid rows...")
        
        # Get predictions from all layers
        predictions: Dict[str, ImputationResult] = {}
        for method_name, layer in self.layers_.items():
            predictions[method_name] = layer.predict(X, invalid_mask)
        
        # Select best predictions
        avg_values = X.loc[invalid_mask, self.avg_col].values
        min_final, max_final, conf_final, method_ids = self.selector_.select(
            avg_values=avg_values,
            predictions=predictions,
        )
        
        # Apply constraints
        constraint_result = self.enforcer_.enforce(
            min_values=min_final,
            max_values=max_final,
            avg_values=avg_values,
        )
        
        # Apply imputed values
        X.loc[invalid_mask, self.min_col] = constraint_result.min_values
        X.loc[invalid_mask, self.max_col] = constraint_result.max_values
        
        # Compute distribution shift statistics
        ks_stats = self._compute_distribution_shift(X, invalid_mask)
        
        # Count methods used
        method_names = list(predictions.keys())
        method_counts = {}
        for method_id, method_name in enumerate(method_names):
            count = int((method_ids == method_id).sum())
            if count > 0:
                method_counts[method_name] = count
        
        # Store run statistics
        elapsed = (datetime.now() - start_time).total_seconds()
        self.last_run_stats_ = ImputationStats(
            n_total=n_total,
            n_invalid=n_invalid,
            n_imputed=n_invalid,
            method_counts=method_counts,
            avg_confidence=float(np.mean(conf_final)),
            constraint_fixes=constraint_result.to_dict(),
            ks_stats=ks_stats,
            runtime_seconds=elapsed,
        )
        
        logger.info(f"[{self.name}] Imputation complete in {elapsed:.2f}s")
        logger.info(f"[{self.name}] Method breakdown: {method_counts}")
        logger.info(f"[{self.name}] Avg confidence: {self.last_run_stats_.avg_confidence:.3f}")
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)
    
    def _compute_distribution_shift(
        self,
        X: pd.DataFrame,
        imputed_mask: pd.Series,
    ) -> Dict[str, float]:
        """
        Compute KS statistics for distribution shift.
        
        Compares ratio distributions between clean and imputed rows.
        """
        ks_stats = {}
        
        # Get clean and imputed data
        clean_mask = ~imputed_mask & self._create_clean_mask_simple(X)
        
        if clean_mask.sum() < 10 or imputed_mask.sum() < 10:
            return ks_stats
        
        avg_clean = X.loc[clean_mask, self.avg_col].values
        min_clean = X.loc[clean_mask, self.min_col].values
        max_clean = X.loc[clean_mask, self.max_col].values
        
        avg_imputed = X.loc[imputed_mask, self.avg_col].values
        min_imputed = X.loc[imputed_mask, self.min_col].values
        max_imputed = X.loc[imputed_mask, self.max_col].values
        
        # Compute ratios
        safe_avg_clean = np.where(np.abs(avg_clean) < 1e-10, 1e-10, avg_clean)
        safe_avg_imputed = np.where(np.abs(avg_imputed) < 1e-10, 1e-10, avg_imputed)
        
        ratio_min_clean = min_clean / safe_avg_clean
        ratio_max_clean = max_clean / safe_avg_clean
        ratio_min_imputed = min_imputed / safe_avg_imputed
        ratio_max_imputed = max_imputed / safe_avg_imputed
        
        # Filter valid values
        valid_clean_min = np.isfinite(ratio_min_clean)
        valid_clean_max = np.isfinite(ratio_max_clean)
        valid_imputed_min = np.isfinite(ratio_min_imputed)
        valid_imputed_max = np.isfinite(ratio_max_imputed)
        
        # KS tests
        try:
            if valid_clean_min.sum() > 0 and valid_imputed_min.sum() > 0:
                ks_stat, p_val = scipy_stats.ks_2samp(
                    ratio_min_clean[valid_clean_min],
                    ratio_min_imputed[valid_imputed_min]
                )
                ks_stats['ratio_min_ks'] = float(ks_stat)
                ks_stats['ratio_min_p'] = float(p_val)
            
            if valid_clean_max.sum() > 0 and valid_imputed_max.sum() > 0:
                ks_stat, p_val = scipy_stats.ks_2samp(
                    ratio_max_clean[valid_clean_max],
                    ratio_max_imputed[valid_imputed_max]
                )
                ks_stats['ratio_max_ks'] = float(ks_stat)
                ks_stats['ratio_max_p'] = float(p_val)
        except Exception as e:
            logger.warning(f"KS test failed: {e}")
        
        return ks_stats
    
    def _create_clean_mask_simple(self, df: pd.DataFrame) -> pd.Series:
        """Simple clean mask for post-imputation validation."""
        min_vals = df[self.min_col]
        max_vals = df[self.max_col]
        return (min_vals <= max_vals) & np.isfinite(min_vals) & np.isfinite(max_vals)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics from last run."""
        if self.last_run_stats_:
            return self.last_run_stats_.to_dict()
        return {}
    
    def validate_result(self, X: pd.DataFrame) -> Dict[str, int]:
        """
        Validate that all constraints are satisfied.
        
        Returns dict of violation counts (should all be 0 after transform).
        """
        min_vals = X[self.min_col].values
        max_vals = X[self.max_col].values
        avg_vals = X[self.avg_col].values
        
        violations = {
            'min_gt_max': int((min_vals > max_vals).sum()),
            'nan_min': int(pd.isna(X[self.min_col]).sum()),
            'nan_max': int(pd.isna(X[self.max_col]).sum()),
            'inf_min': int((~np.isfinite(min_vals)).sum()),
            'inf_max': int((~np.isfinite(max_vals)).sum()),
        }
        
        if self.enforcer_ and self.enforcer_.enforce_min_le_avg_le_max:
            violations['min_gt_avg'] = int((min_vals > avg_vals).sum())
            violations['avg_gt_max'] = int((avg_vals > max_vals).sum())
        
        violations['total'] = sum(violations.values())
        return violations
    
    def save(self, directory: str) -> None:
        """
        Save imputer to directory.
        
        Saves:
        - minmax_imputer.pkl: Full imputer object
        - minmax_selector.json: Selector configuration
        - minmax_metadata.json: Fit statistics and config
        """
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Save full imputer
        with open(dir_path / 'minmax_imputer.pkl', 'wb') as f:
            pickle.dump(self, f)
        
        # Save selector
        if self.selector_:
            self.selector_.save(str(dir_path / 'minmax_selector.json'))
        
        # Save metadata
        metadata = {
            'name': self.name,
            'min_col': self.min_col,
            'max_col': self.max_col,
            'avg_col': self.avg_col,
            'methods': self.methods,
            'selector_mode': self.selector_mode,
            'constraints_config': self.constraints_config,
            'fit_stats': self.fit_stats_,
            'saved_at': datetime.now().isoformat(),
        }
        with open(dir_path / 'minmax_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Saved multi-layer imputer to {directory}")
    
    @classmethod
    def load(cls, directory: str) -> "MultiLayerMinMaxImputer":
        """Load imputer from directory."""
        dir_path = Path(directory)
        
        with open(dir_path / 'minmax_imputer.pkl', 'rb') as f:
            imputer = pickle.load(f)
        
        logger.info(f"Loaded multi-layer imputer from {directory}")
        return imputer


def create_imputer_from_config(
    config: Dict[str, Any],
    pair_config: Dict[str, str],
) -> MultiLayerMinMaxImputer:
    """
    Create MultiLayerMinMaxImputer from config dict.
    
    Args:
        config: Main minmax_imputation config section
        pair_config: Dict with min_col, max_col, avg_col, name
        
    Returns:
        Configured imputer instance
    """
    clustering_config = config.get('clustering', {})
    regression_config = config.get('regression', {})
    segment_config = config.get('segment', {})
    
    return MultiLayerMinMaxImputer(
        min_col=pair_config['min_col'],
        max_col=pair_config['max_col'],
        avg_col=pair_config['avg_col'],
        name=pair_config.get('name', 'default'),
        methods=config.get('methods', ['rule_based', 'quantile_matching', 'clustering', 'regression']),
        selector_mode=config.get('selector_mode', 'best_per_segment'),
        n_avg_bins=segment_config.get('avg_bins', 10),
        min_segment_size=segment_config.get('min_segment_size', 50),
        clustering_k=clustering_config.get('k', 20),
        clustering_features=clustering_config.get('features'),
        regression_features=regression_config.get('features'),
        regression_model=regression_config.get('model', 'ridge'),
        constraints_config=config.get('constraints', {}),
        random_state=config.get('random_state', 42),
    )
