"""
Regression-Based Imputation Layer.

Uses Ridge/Huber/GBR regression to predict Min and Max from Avg and other features.
This is the refactored version of the original MinMaxImputer.

Confidence based on:
- Expected error from validation (per segment)
- Whether input features are within training distribution
"""

from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.base import BaseEstimator, clone

from src.utils.logging import get_logger
from .base import BaseLayerImputer, ImputationResult

logger = get_logger(__name__)


def get_regressor(model_type: str, random_state: int = 42) -> BaseEstimator:
    """Get regression model instance."""
    if model_type == "ridge":
        return Ridge(alpha=1.0)
    elif model_type == "huber":
        return HuberRegressor(max_iter=200)
    elif model_type == "gbr":
        return GradientBoostingRegressor(
            n_estimators=50, max_depth=3, random_state=random_state
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


class RegressionImputer(BaseLayerImputer):
    """
    Regression-based imputation.
    
    Trains two regression models:
    - Min ~ f(Avg, features)
    - Max ~ f(Avg, features)
    
    Confidence based on:
    - Validation RMSE (lower = more confident)
    - Feature distance from training distribution
    """
    
    layer_name = "regression"
    
    def __init__(
        self,
        min_col: str,
        max_col: str,
        avg_col: str,
        feature_cols: Optional[List[str]] = None,
        model_type: str = "ridge",
        validation_fraction: float = 0.2,
        random_state: int = 42,
        **kwargs,
    ):
        """
        Initialize regression imputer.
        
        Args:
            feature_cols: Additional feature columns for regression
            model_type: Type of regressor (ridge, huber, gbr)
            validation_fraction: Fraction of clean data for validation
        """
        super().__init__(
            min_col=min_col,
            max_col=max_col,
            avg_col=avg_col,
            random_state=random_state,
            **kwargs,
        )
        self.feature_cols = feature_cols
        self.model_type = model_type
        self.validation_fraction = validation_fraction
        
        # Fitted attributes
        self.min_model_: Optional[BaseEstimator] = None
        self.max_model_: Optional[BaseEstimator] = None
        self.feature_cols_used_: List[str] = []
        self.feature_means_: np.ndarray = np.array([])
        self.feature_stds_: np.ndarray = np.array([])
        self.validation_rmse_min_: float = 1.0
        self.validation_rmse_max_: float = 1.0
        self.segment_errors_: Dict[int, Dict[str, float]] = {}
    
    def _get_feature_cols(self, df: pd.DataFrame) -> List[str]:
        """Get available feature columns."""
        base_cols = [self.avg_col]
        
        if self.feature_cols:
            extra_cols = [c for c in self.feature_cols if c in df.columns and c != self.avg_col]
            base_cols.extend(extra_cols)
        else:
            # Default additional features
            default_extra = [
                'Age', 'Tenure', 'Avg_Trans_no_month',
                'No_CurrentAccount', 'No_TermDeposit', 'No_Loan',
            ]
            extra_cols = [c for c in default_extra if c in df.columns]
            base_cols.extend(extra_cols)
        
        return base_cols
    
    def fit(self, X: pd.DataFrame, y=None) -> "RegressionImputer":
        """
        Fit regression models on clean data.
        """
        clean_mask = self._create_clean_mask(X)
        clean_df = X[clean_mask].copy()
        
        n_clean = len(clean_df)
        logger.info(f"[Regression] Fitting on {n_clean} clean rows with {self.model_type}")
        
        # Get feature columns
        self.feature_cols_used_ = self._get_feature_cols(clean_df)
        
        # Prepare data
        X_features = clean_df[self.feature_cols_used_].fillna(0).values
        y_min = clean_df[self.min_col].values
        y_max = clean_df[self.max_col].values
        
        # Store feature statistics for confidence
        self.feature_means_ = np.mean(X_features, axis=0)
        self.feature_stds_ = np.std(X_features, axis=0) + 1e-10
        
        # Split for validation
        np.random.seed(self.random_state)
        n_val = int(n_clean * self.validation_fraction)
        val_idx = np.random.choice(n_clean, n_val, replace=False)
        train_mask = np.ones(n_clean, dtype=bool)
        train_mask[val_idx] = False
        
        X_train, X_val = X_features[train_mask], X_features[~train_mask]
        y_min_train, y_min_val = y_min[train_mask], y_min[~train_mask]
        y_max_train, y_max_val = y_max[train_mask], y_max[~train_mask]
        
        # Train models
        self.min_model_ = get_regressor(self.model_type, self.random_state)
        self.max_model_ = get_regressor(self.model_type, self.random_state)
        
        self.min_model_.fit(X_train, y_min_train)
        self.max_model_.fit(X_train, y_max_train)
        
        # Validation metrics
        if len(X_val) > 0:
            pred_min_val = self.min_model_.predict(X_val)
            pred_max_val = self.max_model_.predict(X_val)
            
            self.validation_rmse_min_ = np.sqrt(np.mean((pred_min_val - y_min_val) ** 2))
            self.validation_rmse_max_ = np.sqrt(np.mean((pred_max_val - y_max_val) ** 2))
            
            logger.info(f"[Regression] Validation RMSE - Min: {self.validation_rmse_min_:.2f}, Max: {self.validation_rmse_max_:.2f}")
            
            # Segment-level errors (using avg bins)
            self.avg_bin_edges_ = self._compute_avg_bins(clean_df)
            val_avg = clean_df.iloc[val_idx][self.avg_col].values
            val_bins = self._assign_avg_bin(val_avg)
            
            for seg_id in np.unique(val_bins):
                seg_mask = val_bins == seg_id
                if seg_mask.sum() > 0:
                    self.segment_errors_[int(seg_id)] = {
                        'rmse_min': float(np.sqrt(np.mean((pred_min_val[seg_mask] - y_min_val[seg_mask]) ** 2))),
                        'rmse_max': float(np.sqrt(np.mean((pred_max_val[seg_mask] - y_max_val[seg_mask]) ** 2))),
                    }
        
        self.is_fitted_ = True
        logger.info(f"[Regression] Fitted with {len(self.feature_cols_used_)} features")
        return self
    
    def predict(
        self, 
        X: pd.DataFrame, 
        invalid_mask: Optional[pd.Series] = None
    ) -> ImputationResult:
        """Generate predictions using regression models."""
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
        
        # Prepare features
        X_features = X_pred[self.feature_cols_used_].fillna(0).values
        
        # Predict
        min_pred = self.min_model_.predict(X_features)
        max_pred = self.max_model_.predict(X_features)
        
        # Compute confidence
        # Based on feature distance from training distribution
        z_scores = np.abs(X_features - self.feature_means_) / self.feature_stds_
        max_z = np.max(z_scores, axis=1)
        feature_conf = np.exp(-0.5 * max_z)  # Penalize out-of-distribution
        
        # Scale by validation error (lower error = higher confidence)
        avg_rmse = (self.validation_rmse_min_ + self.validation_rmse_max_) / 2
        error_conf = 1.0 / (1.0 + avg_rmse / 1000)  # Normalize
        
        confidence = 0.7 * feature_conf + 0.3 * error_conf
        
        # Get segment IDs for metadata
        avg_vals = X_pred[self.avg_col].values
        avg_bins = self._assign_avg_bin(avg_vals)
        
        return ImputationResult(
            min_pred=min_pred,
            max_pred=max_pred,
            confidence=confidence,
            method_name=self.layer_name,
            segment_ids=avg_bins,
            metadata={
                'model_type': self.model_type,
                'n_features': len(self.feature_cols_used_),
                'validation_rmse_min': self.validation_rmse_min_,
                'validation_rmse_max': self.validation_rmse_max_,
            }
        )
