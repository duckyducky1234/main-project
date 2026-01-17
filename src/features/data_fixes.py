"""
Data Fixes Module.

Implements data quality fixes:
A) Min > Max Balance - Regression Imputation (see impute.py)
B) Tenure > Age - 18 Fix (unit error + clip)
C) Zombie Account Detection (No_Account = 0 but Balance != 0)
D) Staff Binary Normalization
E) Outlier Flags (Is_High_Value)
"""

from typing import Dict, List, Optional, Tuple, Any
import pickle
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.utils.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# B) TENURE FIX
# =============================================================================
@dataclass
class TenureFixStats:
    """Statistics for tenure fix."""
    total_rows: int = 0
    n_unit_fixed: int = 0
    n_clipped: int = 0
    n_unchanged: int = 0
    
    @property
    def pct_unit_fixed(self) -> float:
        return self.n_unit_fixed / self.total_rows * 100 if self.total_rows > 0 else 0
    
    @property
    def pct_clipped(self) -> float:
        return self.n_clipped / self.total_rows * 100 if self.total_rows > 0 else 0


class TenureFixer(BaseEstimator, TransformerMixin):
    """
    Fix Tenure > Age - min_banking_age issues.
    
    Strategy:
    1. If Tenure > Age - 18, try dividing by 12 (assume months instead of years)
    2. If still > Age - 18, clip to Age - 18
    3. Add flag columns for tracking
    """
    
    def __init__(
        self,
        age_col: str = "Age",
        tenure_col: str = "Tenure",
        min_banking_age: int = 18,
    ):
        self.age_col = age_col
        self.tenure_col = tenure_col
        self.min_banking_age = min_banking_age
        
        self.stats_ = TenureFixStats()
    
    def fit(self, X: pd.DataFrame, y=None) -> "TenureFixer":
        """Fit (no-op, just validate columns)."""
        for col in [self.age_col, self.tenure_col]:
            if col not in X.columns:
                raise ValueError(f"Column {col} not found in data")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply tenure fix.
        
        Adds columns:
        - Tenure_UnitFixed: bool, True if divided by 12
        - Tenure_Clipped: bool, True if clipped
        - Tenure_FixType: str, 'none', 'div12', 'clip'
        - Tenure_Original: original value before fix
        """
        X = X.copy()
        
        # Calculate max allowed tenure
        max_tenure = X[self.age_col] - self.min_banking_age
        original_tenure = X[self.tenure_col].copy()
        
        # Initialize tracking columns
        X['Tenure_UnitFixed'] = False
        X['Tenure_Clipped'] = False
        X['Tenure_FixType'] = 'none'
        X['Tenure_Original'] = original_tenure
        
        # Find problematic rows
        problematic = X[self.tenure_col] > max_tenure
        n_problematic = problematic.sum()
        
        logger.info(f"Found {n_problematic} rows with Tenure > Age - {self.min_banking_age}")
        
        if n_problematic == 0:
            self.stats_.total_rows = len(X)
            self.stats_.n_unchanged = len(X)
            return X
        
        # Step 1: Try dividing by 12 for problematic rows
        tenure_div12 = X.loc[problematic, self.tenure_col] / 12
        
        # Check if div12 fixes the issue
        still_problematic_after_div12 = tenure_div12 > max_tenure[problematic]
        fixed_by_div12 = ~still_problematic_after_div12
        
        # Apply div12 fix
        rows_fixed_by_div12 = X.index[problematic][fixed_by_div12]
        X.loc[rows_fixed_by_div12, self.tenure_col] = tenure_div12[fixed_by_div12].astype(X[self.tenure_col].dtype)
        X.loc[rows_fixed_by_div12, 'Tenure_UnitFixed'] = True
        X.loc[rows_fixed_by_div12, 'Tenure_FixType'] = 'div12'
        
        n_fixed_by_div12 = len(rows_fixed_by_div12)
        logger.info(f"Fixed {n_fixed_by_div12} rows by dividing by 12")
        
        # Step 2: Clip remaining problematic rows
        rows_to_clip = X.index[problematic][still_problematic_after_div12]
        
        # First apply div12, then clip - cast to float first to avoid dtype warnings
        div12_values = tenure_div12[still_problematic_after_div12]
        X.loc[rows_to_clip, self.tenure_col] = div12_values.values
        
        # Now clip to max_tenure
        clipped_values = np.minimum(
            X.loc[rows_to_clip, self.tenure_col].values,
            max_tenure[rows_to_clip].values
        )
        X.loc[rows_to_clip, self.tenure_col] = clipped_values
        X.loc[rows_to_clip, 'Tenure_Clipped'] = True
        X.loc[rows_to_clip, 'Tenure_FixType'] = 'clip'
        
        n_clipped = len(rows_to_clip)
        logger.info(f"Clipped {n_clipped} rows after div12 still didn't fix")
        
        # Also handle negative tenure (shouldn't happen but just in case)
        negative_tenure = X[self.tenure_col] < 0
        if negative_tenure.any():
            X.loc[negative_tenure, self.tenure_col] = 0
            X.loc[negative_tenure, 'Tenure_Clipped'] = True
            X.loc[negative_tenure, 'Tenure_FixType'] = 'clip_negative'
            logger.warning(f"Found {negative_tenure.sum()} rows with negative tenure, set to 0")
        
        # Update stats
        self.stats_.total_rows = len(X)
        self.stats_.n_unit_fixed = n_fixed_by_div12
        self.stats_.n_clipped = n_clipped
        self.stats_.n_unchanged = len(X) - n_fixed_by_div12 - n_clipped
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get fix statistics."""
        return {
            'total_rows': self.stats_.total_rows,
            'n_unit_fixed': self.stats_.n_unit_fixed,
            'pct_unit_fixed': round(self.stats_.pct_unit_fixed, 2),
            'n_clipped': self.stats_.n_clipped,
            'pct_clipped': round(self.stats_.pct_clipped, 2),
            'n_unchanged': self.stats_.n_unchanged,
        }


# =============================================================================
# C) ZOMBIE ACCOUNT DETECTOR
# =============================================================================
class ZombieAccountDetector(BaseEstimator, TransformerMixin):
    """
    Detect "zombie accounts" where No_Account = 0 but Balance != 0.
    
    Creates feature columns:
    - Is_Zombie_{name}: bool, True if zombie account
    - Zombie_Balance_Abs_{name}: abs(balance) for zombie accounts, 0 otherwise
    """
    
    def __init__(
        self,
        pairs: List[Dict[str, str]],
    ):
        """
        Args:
            pairs: List of dicts with keys: no_col, balance_col, name
        """
        self.pairs = pairs
        self.stats_: Dict[str, int] = {}
    
    def fit(self, X: pd.DataFrame, y=None) -> "ZombieAccountDetector":
        """Fit (validate columns)."""
        for pair in self.pairs:
            for key in ['no_col', 'balance_col']:
                if pair[key] not in X.columns:
                    raise ValueError(f"Column {pair[key]} not found in data")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply zombie detection."""
        X = X.copy()
        
        for pair in self.pairs:
            no_col = pair['no_col']
            balance_col = pair['balance_col']
            name = pair.get('name', no_col.replace('No_', ''))
            
            # Detect zombie: No_Account = 0 AND Balance != 0
            is_zombie = (X[no_col] == 0) & (X[balance_col] != 0)
            
            # Create features
            X[f'Is_Zombie_{name}'] = is_zombie.astype(int)
            X[f'Zombie_Balance_Abs_{name}'] = np.where(
                is_zombie,
                np.abs(X[balance_col]),
                0
            )
            
            n_zombie = is_zombie.sum()
            self.stats_[name] = n_zombie
            
            logger.info(
                f"[{name}] Found {n_zombie} zombie accounts "
                f"({n_zombie/len(X)*100:.1f}%)"
            )
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get zombie detection statistics."""
        return {
            'by_type': self.stats_,
            'total': sum(self.stats_.values()),
        }


# =============================================================================
# D) STAFF BINARY NORMALIZER
# =============================================================================
class StaffNormalizer(BaseEstimator, TransformerMixin):
    """
    Normalize Staff column to binary 0/1.
    
    Strategy:
    - If values are already 0/1, keep as is
    - If other values exist, map to 0 (not staff) or 1 (staff)
    """
    
    def __init__(self, col: str = "Staff"):
        self.col = col
        self.unique_values_: List[Any] = []
        self.has_anomaly_: bool = False
    
    def fit(self, X: pd.DataFrame, y=None) -> "StaffNormalizer":
        """Fit (check unique values)."""
        if self.col not in X.columns:
            raise ValueError(f"Column {self.col} not found in data")
        
        self.unique_values_ = sorted(X[self.col].dropna().unique().tolist())
        
        # Check if values are not 0/1
        expected = {0, 1}
        actual = set(self.unique_values_)
        
        if actual != expected and actual - expected:
            self.has_anomaly_ = True
            logger.warning(
                f"Staff column has unexpected values: {actual - expected}"
            )
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply normalization."""
        X = X.copy()
        
        if self.has_anomaly_:
            # Map to binary: 0 for 0, 1 for anything else
            X[self.col] = (X[self.col] != 0).astype(int)
            logger.info(f"Normalized Staff column to binary 0/1")
        
        # Add flag for staff (for clarity)
        X['Is_Staff'] = X[self.col].astype(int)
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get normalization statistics."""
        return {
            'col': self.col,
            'unique_values': self.unique_values_,
            'has_anomaly': self.has_anomaly_,
        }


# =============================================================================
# E) OUTLIER FLAGGER
# =============================================================================
class OutlierFlagger(BaseEstimator, TransformerMixin):
    """
    Create Is_High_Value flags for outliers.
    
    Methods:
    - IQR: Q3 + threshold * IQR
    - MAD: median + threshold * MAD
    """
    
    def __init__(
        self,
        cols: List[str],
        method: str = "iqr",
        threshold: float = 3.0,
    ):
        """
        Args:
            cols: Columns to check for outliers
            method: Detection method ('iqr' or 'mad')
            threshold: Multiplier for outlier detection
        """
        self.cols = cols
        self.method = method
        self.threshold = threshold
        
        self.bounds_: Dict[str, Tuple[float, float]] = {}
        self.stats_: Dict[str, int] = {}
    
    def fit(self, X: pd.DataFrame, y=None) -> "OutlierFlagger":
        """Fit (calculate bounds)."""
        for col in self.cols:
            if col not in X.columns:
                logger.warning(f"Column {col} not found, skipping")
                continue
            
            data = X[col].dropna()
            
            if self.method == "iqr":
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - self.threshold * IQR
                upper = Q3 + self.threshold * IQR
            elif self.method == "mad":
                median = data.median()
                mad = np.median(np.abs(data - median))
                # Use 1.4826 factor to make MAD comparable to std
                scaled_mad = 1.4826 * mad
                lower = median - self.threshold * scaled_mad
                upper = median + self.threshold * scaled_mad
            else:
                raise ValueError(f"Unknown method: {self.method}")
            
            self.bounds_[col] = (lower, upper)
        
        logger.info(f"Fitted outlier bounds for {len(self.bounds_)} columns")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply outlier flagging."""
        X = X.copy()
        
        # Create overall high value flag
        X['Is_High_Value'] = False
        
        for col, (lower, upper) in self.bounds_.items():
            if col not in X.columns:
                continue
            
            # Flag outliers (focus on high values for "Is_High_Value")
            is_high = X[col] > upper
            is_low = X[col] < lower
            is_outlier = is_high | is_low
            
            # Create column-specific flag
            col_short = col.replace('_Balance', '').replace('Avg_', '').replace('Max_', '').replace('Min_', '')
            X[f'Is_Outlier_{col_short}'] = is_outlier.astype(int)
            
            # Update overall flag
            X['Is_High_Value'] = X['Is_High_Value'] | is_high
            
            n_outliers = is_outlier.sum()
            self.stats_[col] = n_outliers
            
            if n_outliers > 0:
                logger.debug(
                    f"[{col}] Found {n_outliers} outliers "
                    f"({n_outliers/len(X)*100:.2f}%)"
                )
        
        X['Is_High_Value'] = X['Is_High_Value'].astype(int)
        
        total_high = X['Is_High_Value'].sum()
        logger.info(f"Total high-value flags: {total_high} ({total_high/len(X)*100:.2f}%)")
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get outlier statistics."""
        return {
            'method': self.method,
            'threshold': self.threshold,
            'bounds': {k: (round(v[0], 2), round(v[1], 2)) for k, v in self.bounds_.items()},
            'outlier_counts': self.stats_,
        }


# =============================================================================
# COMBINED DATA FIXER
# =============================================================================
class DataFixer(BaseEstimator, TransformerMixin):
    """
    Combined data fixer applying all fixes A→E.
    
    This is the main entry point for data quality fixes.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Configuration dictionary from features.yaml
        """
        self.config = config
        self.enabled = config.get('enabled', True)
        
        # Individual fixers (initialized during fit)
        self.min_max_imputer_: Optional[Any] = None
        self.min_max_imputers_: Optional[Dict[str, Any]] = None  # Multi-layer imputers
        self.tenure_fixer_: Optional[TenureFixer] = None
        self.zombie_detector_: Optional[ZombieAccountDetector] = None
        self.staff_normalizer_: Optional[StaffNormalizer] = None
        self.outlier_flagger_: Optional[OutlierFlagger] = None
        
        self.is_fitted_ = False
    
    def fit(self, X: pd.DataFrame, y=None) -> "DataFixer":
        """Fit all fixers."""
        if not self.enabled:
            logger.info("DataFixer disabled, skipping fit")
            self.is_fitted_ = True
            return self
        
        logger.info("=" * 60)
        logger.info("FITTING DATA FIXER")
        logger.info("=" * 60)
        
        # A) Min > Max Imputation
        mm_config = self.config.get('min_max_imputation', {})
        if mm_config.get('enabled', False):
            use_multi_layer = mm_config.get('use_multi_layer', False)
            
            if use_multi_layer:
                # Use new multi-layer imputation system
                from src.features.minmax.pipeline import create_imputer_from_config
                
                self.min_max_imputers_ = {}
                for pair in mm_config['pairs']:
                    name = pair.get('name', pair['min_col'])
                    imputer = create_imputer_from_config(mm_config, pair)
                    imputer.fit(X)
                    self.min_max_imputers_[name] = imputer
                    logger.info(f"[{name}] Multi-layer imputer fitted")
                self.min_max_imputer_ = None  # Not using old imputer
            else:
                # Use legacy single-method imputer
                from src.features.impute import MultiMinMaxImputer
                
                self.min_max_imputer_ = MultiMinMaxImputer(
                    pairs=mm_config['pairs'],
                    model_type=mm_config.get('imputer_model', 'ridge'),
                    seed=42,
                )
                self.min_max_imputer_.fit(X)
                self.min_max_imputers_ = None
        
        # B) Tenure Fix
        tenure_config = self.config.get('tenure_fix', {})
        if tenure_config.get('enabled', False):
            self.tenure_fixer_ = TenureFixer(
                age_col=tenure_config.get('age_col', 'Age'),
                tenure_col=tenure_config.get('tenure_col', 'Tenure'),
                min_banking_age=tenure_config.get('min_banking_age', 18),
            )
            self.tenure_fixer_.fit(X)
        
        # C) Zombie Account
        zombie_config = self.config.get('zombie_account', {})
        if zombie_config.get('enabled', False):
            self.zombie_detector_ = ZombieAccountDetector(
                pairs=zombie_config['pairs'],
            )
            self.zombie_detector_.fit(X)
        
        # D) Staff Binary
        staff_config = self.config.get('staff_fix', {})
        if staff_config.get('enabled', False):
            self.staff_normalizer_ = StaffNormalizer(
                col=staff_config.get('col', 'Staff'),
            )
            self.staff_normalizer_.fit(X)
        
        # E) Outlier Flags
        outlier_config = self.config.get('outlier_flags', {})
        if outlier_config.get('enabled', False):
            self.outlier_flagger_ = OutlierFlagger(
                cols=outlier_config.get('cols', []),
                method=outlier_config.get('method', 'iqr'),
                threshold=outlier_config.get('threshold', 3.0),
            )
            self.outlier_flagger_.fit(X)
        
        self.is_fitted_ = True
        logger.info("DataFixer fitted successfully")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all fixes."""
        if not self.is_fitted_:
            raise ValueError("DataFixer not fitted. Call fit() first.")
        
        if not self.enabled:
            return X
        
        logger.info("=" * 60)
        logger.info("APPLYING DATA FIXES")
        logger.info("=" * 60)
        
        # A) Min > Max Imputation (multi-layer or legacy)
        if self.min_max_imputers_ is not None:
            # Use multi-layer imputers
            for name, imputer in self.min_max_imputers_.items():
                X = imputer.transform(X)
                logger.info(f"[{name}] Multi-layer imputation applied")
        elif self.min_max_imputer_ is not None:
            # Use legacy imputer
            X = self.min_max_imputer_.transform(X)
        
        # B) Tenure Fix
        if self.tenure_fixer_ is not None:
            X = self.tenure_fixer_.transform(X)
        
        # C) Zombie Account
        if self.zombie_detector_ is not None:
            X = self.zombie_detector_.transform(X)
        
        # D) Staff Binary
        if self.staff_normalizer_ is not None:
            X = self.staff_normalizer_.transform(X)
        
        # E) Outlier Flags
        if self.outlier_flagger_ is not None:
            X = self.outlier_flagger_.transform(X)
        
        logger.info("All data fixes applied")
        return X
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get all fix statistics."""
        stats = {'enabled': self.enabled}
        
        if self.min_max_imputers_ is not None:
            # Multi-layer stats
            stats['min_max_imputation'] = {
                name: imputer.get_stats()
                for name, imputer in self.min_max_imputers_.items()
            }
            stats['min_max_mode'] = 'multi_layer'
        elif self.min_max_imputer_ is not None:
            stats['min_max_imputation'] = self.min_max_imputer_.get_stats()
            stats['min_max_mode'] = 'legacy'
        
        if self.tenure_fixer_ is not None:
            stats['tenure_fix'] = self.tenure_fixer_.get_stats()
        
        if self.zombie_detector_ is not None:
            stats['zombie_account'] = self.zombie_detector_.get_stats()
        
        if self.staff_normalizer_ is not None:
            stats['staff_fix'] = self.staff_normalizer_.get_stats()
        
        if self.outlier_flagger_ is not None:
            stats['outlier_flags'] = self.outlier_flagger_.get_stats()
        
        return stats
    
    def save(self, path: str) -> None:
        """Save fixer to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"Saved DataFixer to {path}")
    
    @classmethod
    def load(cls, path: str) -> "DataFixer":
        """Load fixer from disk."""
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        logger.info(f"Loaded DataFixer from {path}")
        return obj
