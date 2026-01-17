"""
Imputation module for data quality fixes.

Handles regression-based imputation for Min > Max violations.
"""

from typing import Dict, List, Optional, Tuple, Any
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import GradientBoostingRegressor

from src.utils.logging import get_logger

logger = get_logger(__name__)


def get_imputer_model(model_type: str = "ridge", seed: int = 42) -> BaseEstimator:
    """
    Get imputer model instance.
    
    Args:
        model_type: Type of model (ridge, huber, gbr)
        seed: Random seed
        
    Returns:
        Sklearn regressor instance
    """
    if model_type == "ridge":
        return Ridge(alpha=1.0)
    elif model_type == "huber":
        return HuberRegressor(max_iter=200)
    elif model_type == "gbr":
        return GradientBoostingRegressor(
            n_estimators=50, max_depth=3, random_state=seed
        )
    else:
        raise ValueError(f"Unknown imputer model: {model_type}")


class MinMaxImputer(BaseEstimator, TransformerMixin):
    """
    Imputer for Min > Max violations using regression.
    
    Strategy:
    1. Identify rows where Min > Max (invalid)
    2. Train models on clean rows to predict Min and Max from Avg
    3. Apply predictions to invalid rows
    4. Enforce Min <= Max constraint post-imputation
    """
    
    def __init__(
        self,
        min_col: str,
        max_col: str,
        avg_col: str,
        model_type: str = "ridge",
        seed: int = 42,
        name: str = "Unknown",
    ):
        """
        Initialize MinMaxImputer.
        
        Args:
            min_col: Column name for Min value
            max_col: Column name for Max value
            avg_col: Column name for Avg value
            model_type: Type of regression model
            seed: Random seed
            name: Name for logging
        """
        self.min_col = min_col
        self.max_col = max_col
        self.avg_col = avg_col
        self.model_type = model_type
        self.seed = seed
        self.name = name
        
        self.min_model_ = None
        self.max_model_ = None
        self.is_fitted_ = False
        self.n_invalid_train_ = 0
        self.n_valid_train_ = 0
    
    def _get_invalid_mask(self, df: pd.DataFrame) -> pd.Series:
        """Get mask for rows with Min > Max."""
        return df[self.min_col] > df[self.max_col]
    
    def fit(self, X: pd.DataFrame, y=None) -> "MinMaxImputer":
        """
        Fit imputer on clean data.
        
        Args:
            X: Input DataFrame
            y: Ignored
            
        Returns:
            self
        """
        # Check required columns exist
        for col in [self.min_col, self.max_col, self.avg_col]:
            if col not in X.columns:
                raise ValueError(f"Column {col} not found in data")
        
        # Get clean rows (where Min <= Max)
        invalid_mask = self._get_invalid_mask(X)
        clean_data = X[~invalid_mask].copy()
        
        self.n_invalid_train_ = invalid_mask.sum()
        self.n_valid_train_ = (~invalid_mask).sum()
        
        logger.info(
            f"[{self.name}] Fitting imputer: {self.n_valid_train_} clean rows, "
            f"{self.n_invalid_train_} invalid rows"
        )
        
        if self.n_valid_train_ < 100:
            logger.warning(
                f"[{self.name}] Only {self.n_valid_train_} clean rows for training!"
            )
        
        # Prepare features for imputation (using Avg as primary predictor)
        # Also include other numeric features if available
        feature_cols = [self.avg_col]
        
        # Add more features if available
        additional_features = [
            'Age', 'Tenure', 'Avg_Trans_no_month', 
            'No_CurrentAccount', 'No_TermDeposit', 'No_Loan'
        ]
        for col in additional_features:
            if col in X.columns and col not in feature_cols:
                feature_cols.append(col)
        
        X_train = clean_data[feature_cols].fillna(0)
        
        # Train model for Min
        y_min = clean_data[self.min_col]
        self.min_model_ = get_imputer_model(self.model_type, self.seed)
        self.min_model_.fit(X_train, y_min)
        
        # Train model for Max
        y_max = clean_data[self.max_col]
        self.max_model_ = get_imputer_model(self.model_type, self.seed)
        self.max_model_.fit(X_train, y_max)
        
        self.feature_cols_ = feature_cols
        self.is_fitted_ = True
        
        logger.info(f"[{self.name}] Imputer fitted successfully")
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
        
        X = X.copy()
        
        # Get invalid rows
        invalid_mask = self._get_invalid_mask(X)
        n_invalid = invalid_mask.sum()
        
        if n_invalid == 0:
            logger.info(f"[{self.name}] No invalid rows to impute")
            return X
        
        logger.info(f"[{self.name}] Imputing {n_invalid} invalid rows")
        
        # Prepare features
        X_impute = X.loc[invalid_mask, self.feature_cols_].fillna(0)
        
        # Predict Min and Max
        pred_min = self.min_model_.predict(X_impute)
        pred_max = self.max_model_.predict(X_impute)
        
        # Enforce Min <= Max constraint
        # If predicted Min > predicted Max, swap them
        swap_mask = pred_min > pred_max
        if swap_mask.any():
            pred_min_new = np.where(swap_mask, pred_max, pred_min)
            pred_max_new = np.where(swap_mask, pred_min, pred_max)
            pred_min, pred_max = pred_min_new, pred_max_new
            logger.info(f"[{self.name}] Swapped {swap_mask.sum()} predictions to ensure Min <= Max")
        
        # Apply imputed values
        X.loc[invalid_mask, self.min_col] = pred_min
        X.loc[invalid_mask, self.max_col] = pred_max
        
        # Also ensure Avg is within [Min, Max] after imputation
        # If Avg < Min, set Min = Avg
        # If Avg > Max, set Max = Avg
        avg_vals = X.loc[invalid_mask, self.avg_col].values
        final_min = X.loc[invalid_mask, self.min_col].values
        final_max = X.loc[invalid_mask, self.max_col].values
        
        # Adjust if needed
        adjusted_min = np.minimum(final_min, avg_vals)
        adjusted_max = np.maximum(final_max, avg_vals)
        
        X.loc[invalid_mask, self.min_col] = adjusted_min
        X.loc[invalid_mask, self.max_col] = adjusted_max
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit and transform."""
        return self.fit(X, y).transform(X)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get imputation statistics."""
        return {
            'name': self.name,
            'min_col': self.min_col,
            'max_col': self.max_col,
            'avg_col': self.avg_col,
            'n_invalid_train': self.n_invalid_train_,
            'n_valid_train': self.n_valid_train_,
            'is_fitted': self.is_fitted_,
        }


class MultiMinMaxImputer(BaseEstimator, TransformerMixin):
    """
    Imputer for multiple Min/Max column pairs.
    """
    
    def __init__(
        self,
        pairs: List[Dict[str, str]],
        model_type: str = "ridge",
        seed: int = 42,
    ):
        """
        Initialize MultiMinMaxImputer.
        
        Args:
            pairs: List of dicts with keys: min_col, max_col, avg_col, name
            model_type: Type of regression model
            seed: Random seed
        """
        self.pairs = pairs
        self.model_type = model_type
        self.seed = seed
        
        self.imputers_: Dict[str, MinMaxImputer] = {}
        self.stats_: Dict[str, Any] = {}
    
    def fit(self, X: pd.DataFrame, y=None) -> "MultiMinMaxImputer":
        """Fit all imputers."""
        logger.info(f"Fitting {len(self.pairs)} MinMax imputers...")
        
        for pair in self.pairs:
            name = pair.get('name', f"{pair['min_col']}_{pair['max_col']}")
            
            imputer = MinMaxImputer(
                min_col=pair['min_col'],
                max_col=pair['max_col'],
                avg_col=pair['avg_col'],
                model_type=self.model_type,
                seed=self.seed,
                name=name,
            )
            
            imputer.fit(X)
            self.imputers_[name] = imputer
            self.stats_[name] = imputer.get_stats()
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all imputers."""
        X = X.copy()
        
        for name, imputer in self.imputers_.items():
            X = imputer.transform(X)
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit and transform."""
        return self.fit(X, y).transform(X)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get all imputation statistics."""
        total_invalid = sum(s['n_invalid_train'] for s in self.stats_.values())
        return {
            'total_invalid': total_invalid,
            'by_column': self.stats_,
        }
    
    def save(self, path: str) -> None:
        """Save imputer to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"Saved imputer to {path}")
    
    @classmethod
    def load(cls, path: str) -> "MultiMinMaxImputer":
        """Load imputer from disk."""
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        logger.info(f"Loaded imputer from {path}")
        return obj
