"""
Feature transformations module.

Custom transformations for feature engineering:
- signed_log1p for balance columns
- Scaling transformations
- Encoding transformations
"""

from typing import List, Optional, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

from src.utils.logging import get_logger

logger = get_logger(__name__)


def signed_log1p(x: Union[np.ndarray, pd.Series, float]) -> Union[np.ndarray, pd.Series, float]:
    """
    Signed log1p transformation.
    
    Preserves sign while applying log1p to absolute value.
    Useful for balance columns that can be positive or negative.
    
    Formula: sign(x) * log1p(|x|)
    
    Args:
        x: Input values
        
    Returns:
        Transformed values
    """
    return np.sign(x) * np.log1p(np.abs(x))


def inverse_signed_log1p(x: Union[np.ndarray, pd.Series, float]) -> Union[np.ndarray, pd.Series, float]:
    """
    Inverse of signed_log1p transformation.
    
    Formula: sign(x) * (exp(|x|) - 1)
    
    Args:
        x: Transformed values
        
    Returns:
        Original scale values
    """
    return np.sign(x) * (np.expm1(np.abs(x)))


class SignedLog1pTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible signed log1p transformer.
    """
    
    def __init__(self, columns: Optional[List[str]] = None):
        """
        Initialize transformer.
        
        Args:
            columns: Columns to transform (all numeric if None)
        """
        self.columns = columns
        self._columns = None
    
    def fit(self, X: pd.DataFrame, y=None):
        """Fit transformer."""
        if self.columns is None:
            self._columns = X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            self._columns = [c for c in self.columns if c in X.columns]
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply transformation."""
        X = X.copy()
        for col in self._columns:
            if col in X.columns:
                X[col] = signed_log1p(X[col])
        return X
    
    def inverse_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Inverse transformation."""
        X = X.copy()
        for col in self._columns:
            if col in X.columns:
                X[col] = inverse_signed_log1p(X[col])
        return X


class TargetTransformer(BaseEstimator, TransformerMixin):
    """
    Target variable transformer with log1p.
    """
    
    def __init__(self, use_log: bool = True):
        self.use_log = use_log
    
    def fit(self, y, X=None):
        return self
    
    def transform(self, y):
        if self.use_log:
            return np.log1p(y)
        return y
    
    def inverse_transform(self, y):
        if self.use_log:
            return np.expm1(y)
        return y


def get_scaler(method: str = "standard") -> BaseEstimator:
    """
    Get scaler by method name.
    
    Args:
        method: 'standard', 'robust', or 'minmax'
        
    Returns:
        Scaler instance
    """
    scalers = {
        'standard': StandardScaler,
        'robust': RobustScaler,
        'minmax': MinMaxScaler,
    }
    
    scaler_class = scalers.get(method.lower(), StandardScaler)
    return scaler_class()


class WinsorizeTransformer(BaseEstimator, TransformerMixin):
    """
    Winsorize outliers to specified percentiles.
    """
    
    def __init__(
        self,
        columns: Optional[List[str]] = None,
        lower: float = 0.01,
        upper: float = 0.99,
    ):
        self.columns = columns
        self.lower = lower
        self.upper = upper
        self._bounds = {}
    
    def fit(self, X: pd.DataFrame, y=None):
        if self.columns is None:
            cols = X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            cols = [c for c in self.columns if c in X.columns]
        
        for col in cols:
            self._bounds[col] = (
                X[col].quantile(self.lower),
                X[col].quantile(self.upper),
            )
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, (lower_bound, upper_bound) in self._bounds.items():
            if col in X.columns:
                X[col] = X[col].clip(lower=lower_bound, upper=upper_bound)
        return X


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Encode categorical variables by frequency.
    """
    
    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns
        self._freq_maps = {}
    
    def fit(self, X: pd.DataFrame, y=None):
        if self.columns is None:
            cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        else:
            cols = [c for c in self.columns if c in X.columns]
        
        for col in cols:
            self._freq_maps[col] = X[col].value_counts(normalize=True).to_dict()
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, freq_map in self._freq_maps.items():
            if col in X.columns:
                X[col] = X[col].map(freq_map).fillna(0)
        return X


class TargetEncoder(BaseEstimator, TransformerMixin):
    """
    Target encoding for categorical variables.
    Uses smoothing to prevent overfitting.
    """
    
    def __init__(
        self,
        columns: Optional[List[str]] = None,
        smoothing: float = 10.0,
    ):
        self.columns = columns
        self.smoothing = smoothing
        self._target_maps = {}
        self._global_mean = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._global_mean = y.mean()
        
        if self.columns is None:
            cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        else:
            cols = [c for c in self.columns if c in X.columns]
        
        for col in cols:
            agg = pd.DataFrame({'target': y, 'feature': X[col]})
            agg = agg.groupby('feature')['target'].agg(['mean', 'count'])
            
            # Apply smoothing
            smoothed = (agg['mean'] * agg['count'] + self._global_mean * self.smoothing) / \
                       (agg['count'] + self.smoothing)
            
            self._target_maps[col] = smoothed.to_dict()
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, target_map in self._target_maps.items():
            if col in X.columns:
                X[col] = X[col].map(target_map).fillna(self._global_mean)
        return X
