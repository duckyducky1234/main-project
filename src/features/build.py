"""
Feature building module.

Builds engineered features from raw data with data quality fixes.
"""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import pickle

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, LabelEncoder

from src.data.io import load_yaml
from src.features.transforms import (
    signed_log1p,
    SignedLog1pTransformer,
    get_scaler,
)
from src.features.data_fixes import DataFixer
from src.utils.logging import get_logger

logger = get_logger(__name__)


class FeatureBuilder:
    """
    Feature engineering pipeline builder with data quality fixes.
    
    Pipeline order:
    1. Data fixes (A→E) via DataFixer
    2. Engineered features
    3. Signed log transform for balance columns
    4. Encoding for categoricals
    5. Scaling (RobustScaler by default)
    """
    
    def __init__(
        self,
        config_path: str = "configs/features.yaml",
        dataset_config_path: str = "configs/dataset.yaml",
        target_col: Optional[str] = None,
    ):
        """
        Initialize feature builder.
        
        Args:
            config_path: Path to features config
            dataset_config_path: Path to dataset config
            target_col: Target column name
        """
        self.config_path = config_path
        self.dataset_config_path = dataset_config_path
        self.config = load_yaml(config_path)
        self.dataset_config = load_yaml(dataset_config_path)
        self.target_col = target_col or self.dataset_config.get('target', 'Avg_Trans_Amount')
        
        self._data_fixer = None
        self._scaler = None
        self._scaled_cols = []
        self._feature_names = None
        self._label_encoders = {}
        self._is_fitted = False
        
        # Get column configurations
        self.id_col = self.dataset_config.get('id_column', 'Customer_number')
        self.categorical_cols = self.dataset_config.get('schema', {}).get('categorical', [])
        self.signed_numeric_cols = self.dataset_config.get('schema', {}).get('signed_numeric', [])
    
    def _apply_data_fixes(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Apply data quality fixes (A→E).
        
        Args:
            df: Input DataFrame
            fit: Whether to fit fixers
            
        Returns:
            DataFrame with fixes applied
        """
        fixes_config = self.config.get('data_fixes', {})
        
        if not fixes_config.get('enabled', False):
            logger.info("Data fixes disabled")
            return df
        
        if fit:
            self._data_fixer = DataFixer(fixes_config)
            df = self._data_fixer.fit_transform(df)
        else:
            if self._data_fixer is None:
                raise ValueError("DataFixer not fitted. Call fit() first.")
            df = self._data_fixer.transform(df)
        
        return df
    
    def _create_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features from config.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new features
        """
        df = df.copy()
        
        engineered = self.config.get('engineered', {})
        
        # Deposit features
        for feat in engineered.get('deposit', []):
            name = feat['name']
            if name == 'Total_Deposit':
                if 'Avg_CurrentAccount_Balance' in df.columns and 'Avg_TermDeposit_Balance' in df.columns:
                    df[name] = df['Avg_CurrentAccount_Balance'] + df['Avg_TermDeposit_Balance']
            elif name == 'Net_Position':
                if 'Total_Deposit' in df.columns and 'Avg_Loan_Balance' in df.columns:
                    df[name] = df['Total_Deposit'] - df['Avg_Loan_Balance']
            elif name == 'Debt_Ratio':
                if 'Avg_Loan_Balance' in df.columns and 'Total_Deposit' in df.columns:
                    df[name] = df['Avg_Loan_Balance'] / (df['Total_Deposit'].abs() + 1)
        
        # Range features
        for feat in engineered.get('range', []):
            name = feat['name']
            if name == 'Range_CurrentAccount':
                if 'Max_CurrentAccount_Balance' in df.columns and 'Min_CurrentAccount_Balance' in df.columns:
                    df[name] = df['Max_CurrentAccount_Balance'] - df['Min_CurrentAccount_Balance']
            elif name == 'Range_TermDeposit':
                if 'Max_TermDeposit_Balance' in df.columns and 'Min_TermDeposit_Balance' in df.columns:
                    df[name] = df['Max_TermDeposit_Balance'] - df['Min_TermDeposit_Balance']
            elif name == 'Range_Loan':
                if 'Max_Loan_Balance' in df.columns and 'Min_Loan_Balance' in df.columns:
                    df[name] = df['Max_Loan_Balance'] - df['Min_Loan_Balance']
        
        # Stability features
        for feat in engineered.get('stability', []):
            name = feat['name']
            if name == 'Stability_CurrentAccount':
                if 'Min_CurrentAccount_Balance' in df.columns and 'Max_CurrentAccount_Balance' in df.columns:
                    df[name] = df['Min_CurrentAccount_Balance'] / (df['Max_CurrentAccount_Balance'].abs() + 1)
            elif name == 'Stability_TermDeposit':
                if 'Min_TermDeposit_Balance' in df.columns and 'Max_TermDeposit_Balance' in df.columns:
                    df[name] = df['Min_TermDeposit_Balance'] / (df['Max_TermDeposit_Balance'].abs() + 1)
        
        # Ratio features
        for feat in engineered.get('ratio', []):
            name = feat['name']
            if name == 'Avg_Deposit_per_Account':
                if 'Avg_CurrentAccount_Balance' in df.columns and 'No_CurrentAccount' in df.columns:
                    df[name] = df['Avg_CurrentAccount_Balance'] / (df['No_CurrentAccount'] + 1)
            elif name == 'Loan_per_LoanAccount':
                if 'Avg_Loan_Balance' in df.columns and 'No_Loan' in df.columns:
                    df[name] = df['Avg_Loan_Balance'] / (df['No_Loan'] + 1)
            elif name == 'Cards_Total':
                if 'No_CC' in df.columns and 'No_DC' in df.columns:
                    df[name] = df['No_CC'] + df['No_DC']
        
        # Activity features
        for feat in engineered.get('activity', []):
            name = feat['name']
            if name == 'Activity_per_Tenure':
                if 'No_Activity_Name' in df.columns and 'Tenure' in df.columns:
                    df[name] = df['No_Activity_Name'] / (df['Tenure'] + 1)
            elif name == 'TxnTypes_per_Activity':
                if 'Type_Transactions' in df.columns and 'No_Activity_Name' in df.columns:
                    df[name] = df['Type_Transactions'] / (df['No_Activity_Name'] + 1)
        
        logger.debug(f"Created engineered features, total columns: {len(df.columns)}")
        return df
    
    def _apply_signed_log(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply signed log1p transform to balance columns."""
        df = df.copy()
        
        if self.config.get('signed_transform') == 'signed_log1p':
            for col in self.signed_numeric_cols:
                if col in df.columns:
                    df[col] = signed_log1p(df[col])
            
            # Also transform engineered balance columns
            for col in ['Total_Deposit', 'Net_Position', 'Range_CurrentAccount', 
                       'Range_TermDeposit', 'Range_Loan']:
                if col in df.columns:
                    df[col] = signed_log1p(df[col])
        
        return df
    
    def _encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical columns."""
        df = df.copy()
        
        encoding_config = self.config.get('encoding', {})
        strategy = encoding_config.get('categorical_strategy', 'label')
        
        # Include auto-generated categorical columns from data fixes
        all_categorical_cols = list(self.categorical_cols)
        if 'Tenure_FixType' in df.columns:
            all_categorical_cols.append('Tenure_FixType')
        
        for col in all_categorical_cols:
            if col not in df.columns:
                continue
            
            if strategy == 'label':
                if fit:
                    le = LabelEncoder()
                    # Handle unknown values
                    df[col] = df[col].fillna(-1).astype(str)
                    df[col] = le.fit_transform(df[col])
                    self._label_encoders[col] = le
                else:
                    if col in self._label_encoders:
                        le = self._label_encoders[col]
                        df[col] = df[col].fillna(-1).astype(str)
                        # Handle unseen labels
                        known_classes = set(le.classes_)
                        df[col] = df[col].apply(
                            lambda x: x if x in known_classes else le.classes_[0]
                        )
                        df[col] = le.transform(df[col])
        
        return df
    
    def fit(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureBuilder":
        """
        Fit the feature builder.
        
        Args:
            df: Training DataFrame
            y: Target values (optional)
            
        Returns:
            self
        """
        logger.info("=" * 60)
        logger.info("FITTING FEATURE BUILDER")
        logger.info("=" * 60)
        
        # Step 1: Apply data fixes
        df = self._apply_data_fixes(df, fit=True)
        
        # Step 2: Create engineered features
        df = self._create_engineered_features(df)
        
        # Step 3: Apply signed log transform
        df = self._apply_signed_log(df)
        
        # Step 4: Encode categoricals
        df = self._encode_categoricals(df, fit=True)
        
        # Step 5: Get numeric columns for scaling
        exclude_cols = [self.id_col, self.target_col]
        # Also exclude flag columns from scaling
        flag_cols = [c for c in df.columns if c.startswith('Is_') or c.startswith('Tenure_') or c.startswith('Zombie_')]
        exclude_cols.extend(flag_cols)
        
        numeric_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in exclude_cols
        ]
        
        # Step 6: Build scaler
        scaling_config = self.config.get('scaling', {})
        scaler_type = scaling_config.get('strategy', 'robust')
        
        if scaler_type and numeric_cols:
            self._scaler = get_scaler(scaler_type)
            # Fit on numeric columns only
            self._scaler.fit(df[numeric_cols].fillna(0))
            self._scaled_cols = numeric_cols
        else:
            self._scaler = None
            self._scaled_cols = []
        
        # Store feature names
        self._feature_names = [c for c in df.columns if c not in [self.id_col, self.target_col]]
        self._is_fitted = True
        
        logger.info(f"Feature builder fitted: {len(self._feature_names)} features")
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform DataFrame using fitted builder.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureBuilder must be fitted before transform")
        
        # Step 1: Apply data fixes
        df = self._apply_data_fixes(df, fit=False)
        
        # Step 2: Create engineered features
        df = self._create_engineered_features(df)
        
        # Step 3: Apply signed log transform
        df = self._apply_signed_log(df)
        
        # Step 4: Encode categoricals
        df = self._encode_categoricals(df, fit=False)
        
        # Step 5: Apply scaling
        if self._scaler is not None and self._scaled_cols:
            existing_cols = [c for c in self._scaled_cols if c in df.columns]
            if existing_cols:
                df[existing_cols] = self._scaler.transform(df[existing_cols].fillna(0))
        
        logger.debug(f"Transformed: {len(df.columns)} columns")
        return df
    
    def fit_transform(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df, y).transform(df)
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        return self._feature_names or []
    
    def get_data_fix_stats(self) -> Dict[str, Any]:
        """Get data fix statistics."""
        if self._data_fixer is not None:
            return self._data_fixer.get_stats()
        return {}
    
    def save(self, path: str) -> None:
        """Save fitted builder to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'data_fixer': self._data_fixer,
                'scaler': self._scaler,
                'scaled_cols': self._scaled_cols,
                'label_encoders': self._label_encoders,
                'feature_names': self._feature_names,
                'config': self.config,
                'dataset_config': self.dataset_config,
                'target_col': self.target_col,
                'id_col': self.id_col,
                'categorical_cols': self.categorical_cols,
                'signed_numeric_cols': self.signed_numeric_cols,
            }, f)
        
        logger.info(f"Feature builder saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> "FeatureBuilder":
        """Load fitted builder from file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        builder = cls.__new__(cls)
        builder._data_fixer = data['data_fixer']
        builder._scaler = data.get('scaler')
        builder._scaled_cols = data.get('scaled_cols', [])
        builder._label_encoders = data['label_encoders']
        builder._feature_names = data['feature_names']
        builder.config = data['config']
        builder.dataset_config = data.get('dataset_config', {})
        builder.target_col = data['target_col']
        builder.id_col = data.get('id_col', 'Customer_number')
        builder.categorical_cols = data.get('categorical_cols', [])
        builder.signed_numeric_cols = data.get('signed_numeric_cols', [])
        builder._is_fitted = True
        
        logger.info(f"Feature builder loaded from {path}")
        return builder


def build_features(
    df: pd.DataFrame,
    config_path: str = "configs/features.yaml",
    dataset_config_path: str = "configs/dataset.yaml",
    fit: bool = True,
    builder: Optional[FeatureBuilder] = None,
) -> Tuple[pd.DataFrame, FeatureBuilder]:
    """
    Build features from raw data.
    
    Args:
        df: Input DataFrame
        config_path: Path to features config
        dataset_config_path: Path to dataset config
        fit: Whether to fit builder
        builder: Existing builder (for transform only)
        
    Returns:
        Tuple of (transformed DataFrame, fitted builder)
    """
    if builder is None:
        builder = FeatureBuilder(config_path, dataset_config_path)
    
    if fit:
        df_features = builder.fit_transform(df)
    else:
        df_features = builder.transform(df)
    
    return df_features, builder
