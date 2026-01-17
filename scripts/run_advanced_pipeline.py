#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced ML Pipeline for Bank Transaction Amount Prediction.

This production-ready script implements:
1. Preprocessing: Winsorization (1st-99th percentile), Log Transform, RobustScaler
2. Feature Engineering: Interactions, Binning, Polynomial Features, K-Means Clustering
3. Model Training: LightGBM, XGBoost, CatBoost with K-Fold Cross-Validation
4. Ensemble: Weighted Average (0.4*LGBM + 0.4*XGB + 0.2*Cat)
5. Evaluation: RMSE with inverse transform, Feature Importance Plot

Target: Avg_Trans_Amount (RMSE goal < 1,000,000)
Train/Test Split: 80/20

Author: Bank Predict Team
Date: 2025
"""

import os
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error

# Suppress warnings
warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    'random_seed': 42,
    'test_size': 0.2,
    'n_folds': 3,
    'early_stopping_rounds': 50,
    
    # Target configuration
    'target_col': 'Avg_Trans_Amount',
    'id_col': 'Customer_number',
    
    # Categorical columns
    'categorical_cols': [
        'Client_gender', 'Staff', 'SMS', 
        'Verify_method', 'EB_register_channel', 'Churn'
    ],
    
    # Balance columns (for special handling)
    'balance_cols': [
        'Avg_CurrentAccount_Balance', 'Max_CurrentAccount_Balance', 'Min_CurrentAccount_Balance',
        'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance', 'Min_TermDeposit_Balance',
        'Avg_Loan_Balance', 'Max_Loan_Balance', 'Min_Loan_Balance',
    ],
    
    # Winsorization percentiles
    'winsor_lower': 0.01,
    'winsor_upper': 0.99,
    
    # Feature engineering
    'n_clusters': 5,
    'n_bins': 10,
    
    # Ensemble weights
    'ensemble_weights': {'lgbm': 0.4, 'xgb': 0.4, 'cat': 0.2},
    
    # Output paths
    'output_dir': PROJECT_ROOT / 'outputs' / 'advanced_pipeline',
}


# =============================================================================
# 1. DATA LOADING
# =============================================================================
def load_data(data_path: str = None) -> pd.DataFrame:
    """
    Load raw training data.
    
    Args:
        data_path: Path to data file
        
    Returns:
        Raw DataFrame
    """
    if data_path is None:
        data_path = PROJECT_ROOT / 'data' / 'raw' / 'train.csv'
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    
    return df


# =============================================================================
# 2. PREPROCESSING
# =============================================================================
class AdvancedPreprocessor:
    """
    Advanced preprocessing pipeline.
    
    Steps:
    1. Winsorization (1st-99th percentile)
    2. Log transformation for target
    3. RobustScaler for numerical features
    4. Label encoding for categoricals
    """
    
    def __init__(
        self,
        target_col: str = 'Avg_Trans_Amount',
        categorical_cols: List[str] = None,
        winsor_lower: float = 0.01,
        winsor_upper: float = 0.99,
    ):
        self.target_col = target_col
        self.categorical_cols = categorical_cols or []
        self.winsor_lower = winsor_lower
        self.winsor_upper = winsor_upper
        
        self._winsor_bounds: Dict[str, Tuple[float, float]] = {}
        self._scaler = RobustScaler()
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._numeric_cols: List[str] = []
        self._target_shift: float = 0.0
        self._is_fitted: bool = False
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'AdvancedPreprocessor':
        """
        Fit preprocessor on training data.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Self
        """
        logger.info("Fitting preprocessor...")
        
        # Identify numeric columns (excluding categoricals)
        self._numeric_cols = [
            col for col in X.select_dtypes(include=[np.number]).columns
            if col not in self.categorical_cols
        ]
        
        # 1. Compute Winsorization bounds for numeric features
        for col in self._numeric_cols:
            lower = X[col].quantile(self.winsor_lower)
            upper = X[col].quantile(self.winsor_upper)
            self._winsor_bounds[col] = (lower, upper)
        
        # Also compute for target
        self._target_shift = abs(y.min()) + 1 if y.min() <= 0 else 0
        y_shifted = y + self._target_shift
        self._winsor_bounds[self.target_col] = (
            y_shifted.quantile(self.winsor_lower),
            y_shifted.quantile(self.winsor_upper),
        )
        
        # 2. Fit scaler on winsorized data
        X_winsor = self._apply_winsorization(X.copy())
        self._scaler.fit(X_winsor[self._numeric_cols])
        
        # 3. Fit label encoders for categoricals
        for col in self.categorical_cols:
            if col in X.columns:
                le = LabelEncoder()
                le.fit(X[col].astype(str).fillna('MISSING'))
                self._label_encoders[col] = le
        
        self._is_fitted = True
        logger.info(f"  - Fitted {len(self._winsor_bounds)} winsorization bounds")
        logger.info(f"  - Fitted scaler on {len(self._numeric_cols)} numeric columns")
        logger.info(f"  - Fitted {len(self._label_encoders)} label encoders")
        
        return self
    
    def _apply_winsorization(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply winsorization to numeric columns."""
        X = X.copy()
        for col in self._numeric_cols:
            if col in self._winsor_bounds:
                lower, upper = self._winsor_bounds[col]
                X[col] = X[col].clip(lower=lower, upper=upper)
        return X
    
    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features (without target).
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        X = X.copy()
        
        # 1. Winsorization
        X = self._apply_winsorization(X)
        
        # 2. Scale numeric columns
        X[self._numeric_cols] = self._scaler.transform(X[self._numeric_cols])
        
        # 3. Encode categoricals
        for col, le in self._label_encoders.items():
            if col in X.columns:
                X[col] = le.transform(X[col].astype(str).fillna('MISSING'))
        
        return X
    
    def transform_target(self, y: pd.Series, inverse: bool = False) -> np.ndarray:
        """
        Transform or inverse-transform target.
        
        Args:
            y: Target values
            inverse: If True, apply inverse transformation
            
        Returns:
            Transformed target
        """
        y = np.array(y)
        
        if inverse:
            # Inverse: expm1 then subtract shift
            y = np.expm1(y) - self._target_shift
        else:
            # Forward: shift, winsorize, log1p
            y_shifted = y + self._target_shift
            
            # Winsorize
            lower, upper = self._winsor_bounds[self.target_col]
            y_shifted = np.clip(y_shifted, lower, upper)
            
            # Log transform
            y = np.log1p(y_shifted)
        
        return y
    
    def fit_transform(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Fit and transform both features and target."""
        self.fit(X, y)
        X_transformed = self.transform_features(X)
        y_transformed = self.transform_target(y)
        return X_transformed, y_transformed


# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================
class AdvancedFeatureEngineer:
    """
    Advanced feature engineering pipeline.
    
    Creates:
    1. Interaction features
    2. Binned features
    3. Polynomial features
    4. Cluster features (K-Means)
    """
    
    def __init__(
        self,
        n_clusters: int = 5,
        n_bins: int = 10,
        balance_cols: List[str] = None,
    ):
        self.n_clusters = n_clusters
        self.n_bins = n_bins
        self.balance_cols = balance_cols or []
        
        self._kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self._bin_edges: Dict[str, np.ndarray] = {}
        self._cluster_features: List[str] = []
        self._is_fitted: bool = False
    
    def fit(self, X: pd.DataFrame) -> 'AdvancedFeatureEngineer':
        """
        Fit feature engineer on training data.
        
        Args:
            X: Feature DataFrame (already preprocessed)
            
        Returns:
            Self
        """
        logger.info("Fitting feature engineer...")
        
        # Identify numeric columns for binning
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # 1. Compute bin edges for key columns
        bin_candidates = [
            'Age', 'Tenure', 'Avg_Trans_no_month', 'Type_Transactions',
            'No_Activity_Name'
        ]
        for col in bin_candidates:
            if col in X.columns:
                try:
                    _, edges = pd.qcut(X[col].dropna(), q=self.n_bins, 
                                       retbins=True, duplicates='drop')
                    self._bin_edges[col] = edges
                except ValueError:
                    pass
        
        # 2. Fit KMeans on balance columns
        cluster_cols = [c for c in self.balance_cols if c in X.columns]
        if len(cluster_cols) >= 2:
            self._cluster_features = cluster_cols
            X_cluster = X[cluster_cols].fillna(0)
            self._kmeans.fit(X_cluster)
        
        self._is_fitted = True
        logger.info(f"  - Created {len(self._bin_edges)} binning features")
        logger.info(f"  - Fitted K-Means with {self.n_clusters} clusters on {len(self._cluster_features)} features")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with new features
        """
        if not self._is_fitted:
            raise ValueError("FeatureEngineer not fitted. Call fit() first.")
        
        X = X.copy()
        
        # 1. INTERACTION FEATURES
        # Age × Tenure interaction
        if 'Age' in X.columns and 'Tenure' in X.columns:
            X['Age_x_Tenure'] = X['Age'] * X['Tenure']
            X['Tenure_per_Age'] = X['Tenure'] / (X['Age'] + 1)
            X['Tenure_Squared'] = X['Tenure'] ** 2
            X['Banking_Lifetime_Ratio'] = X['Tenure'] / (X['Age'] - 18 + 1)
        
        # Transaction activity interactions
        if 'Avg_Trans_no_month' in X.columns and 'Type_Transactions' in X.columns:
            X['Trans_x_Types'] = X['Avg_Trans_no_month'] * X['Type_Transactions']
            X['Trans_per_Type'] = X['Avg_Trans_no_month'] / (X['Type_Transactions'] + 1)
        
        if 'No_Activity_Name' in X.columns and 'Type_Transactions' in X.columns:
            X['Activity_x_Types'] = X['No_Activity_Name'] * X['Type_Transactions']
            X['Activity_per_Type'] = X['No_Activity_Name'] / (X['Type_Transactions'] + 1)
        
        if 'No_Activity_Name' in X.columns and 'Avg_Trans_no_month' in X.columns:
            X['Activity_x_Trans'] = X['No_Activity_Name'] * X['Avg_Trans_no_month']
            X['Trans_per_Activity'] = X['Avg_Trans_no_month'] / (X['No_Activity_Name'] + 1)
        
        # Balance interactions
        if 'Avg_CurrentAccount_Balance' in X.columns and 'Avg_TermDeposit_Balance' in X.columns:
            X['Total_Deposit'] = X['Avg_CurrentAccount_Balance'] + X['Avg_TermDeposit_Balance']
        
        if 'Total_Deposit' in X.columns and 'Avg_Loan_Balance' in X.columns:
            X['Net_Position'] = X['Total_Deposit'] - X['Avg_Loan_Balance']
            X['Loan_to_Deposit_Ratio'] = X['Avg_Loan_Balance'] / (X['Total_Deposit'].abs() + 1)
            X['Net_Position_Squared'] = X['Net_Position'] ** 2
        
        # Card features
        if 'No_CC' in X.columns and 'No_DC' in X.columns:
            X['Total_Cards'] = X['No_CC'] + X['No_DC']
            X['CC_to_DC_Ratio'] = X['No_CC'] / (X['No_DC'] + 1)
            X['Has_Both_Cards'] = ((X['No_CC'] > 0) & (X['No_DC'] > 0)).astype(int)
        
        # Account diversity
        if all(c in X.columns for c in ['No_CurrentAccount', 'No_TermDeposit', 'No_Loan']):
            X['Total_Accounts'] = X['No_CurrentAccount'] + X['No_TermDeposit'] + X['No_Loan']
            X['Has_All_Products'] = (
                (X['No_CurrentAccount'] > 0) & 
                (X['No_TermDeposit'] > 0) & 
                (X['No_Loan'] > 0)
            ).astype(int)
            X['Product_Diversity'] = (
                (X['No_CurrentAccount'] > 0).astype(int) +
                (X['No_TermDeposit'] > 0).astype(int) +
                (X['No_Loan'] > 0).astype(int)
            )
        
        # Cross-product interactions with transaction amounts
        if 'Avg_Trans_no_month' in X.columns:
            if 'Total_Accounts' in X.columns:
                X['Trans_per_Account'] = X['Avg_Trans_no_month'] / (X['Total_Accounts'] + 1)
            if 'Total_Cards' in X.columns:
                X['Trans_per_Card'] = X['Avg_Trans_no_month'] / (X['Total_Cards'] + 1)
            if 'Tenure' in X.columns:
                X['Trans_per_Tenure'] = X['Avg_Trans_no_month'] / (X['Tenure'] + 1)
                X['Trans_x_Tenure'] = X['Avg_Trans_no_month'] * X['Tenure']
        
        # 2. BINNED FEATURES
        for col, edges in self._bin_edges.items():
            if col in X.columns:
                X[f'{col}_Bin'] = pd.cut(
                    X[col], bins=edges, labels=False, include_lowest=True
                ).fillna(-1).astype(int)
        
        # 3. POLYNOMIAL FEATURES (squared terms for key columns)
        poly_cols = ['Age', 'Tenure', 'Avg_Trans_no_month']
        for col in poly_cols:
            if col in X.columns:
                X[f'{col}_Squared'] = X[col] ** 2
                X[f'{col}_Cubed'] = X[col] ** 3
        
        # 4. CLUSTER FEATURES
        if len(self._cluster_features) >= 2:
            X_cluster = X[self._cluster_features].fillna(0)
            X['Balance_Cluster'] = self._kmeans.predict(X_cluster)
            
            # Distance to cluster centers
            distances = self._kmeans.transform(X_cluster)
            X['Cluster_Distance_Min'] = distances.min(axis=1)
            X['Cluster_Distance_Mean'] = distances.mean(axis=1)
            X['Cluster_Distance_Max'] = distances.max(axis=1)
        
        # 5. BALANCE RANGE FEATURES
        for prefix in ['CurrentAccount', 'TermDeposit', 'Loan']:
            max_col = f'Max_{prefix}_Balance'
            min_col = f'Min_{prefix}_Balance'
            avg_col = f'Avg_{prefix}_Balance'
            
            if max_col in X.columns and min_col in X.columns:
                X[f'Range_{prefix}'] = X[max_col] - X[min_col]
                X[f'Stability_{prefix}'] = X[min_col] / (X[max_col].abs() + 1)
                X[f'Volatility_{prefix}'] = X[f'Range_{prefix}'] / (X[avg_col].abs() + 1) if avg_col in X.columns else 0
            
            if avg_col in X.columns and max_col in X.columns:
                X[f'Avg_to_Max_{prefix}'] = X[avg_col] / (X[max_col].abs() + 1)
                X[f'Avg_to_Min_{prefix}'] = X[avg_col] / (X[min_col].abs() + 1) if min_col in X.columns else 0
        
        # 6. AGGREGATE BALANCE FEATURES
        if all(f'Avg_{p}_Balance' in X.columns for p in ['CurrentAccount', 'TermDeposit', 'Loan']):
            X['Total_Avg_Balance'] = (
                X['Avg_CurrentAccount_Balance'] + 
                X['Avg_TermDeposit_Balance'] + 
                X['Avg_Loan_Balance']
            )
            X['Max_Avg_Balance'] = X[['Avg_CurrentAccount_Balance', 'Avg_TermDeposit_Balance', 'Avg_Loan_Balance']].max(axis=1)
            X['Balance_Concentration'] = X['Max_Avg_Balance'] / (X['Total_Avg_Balance'].abs() + 1)
        
        return X
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform."""
        self.fit(X)
        return self.transform(X)


# =============================================================================
# 4. MODEL TRAINING
# =============================================================================
def get_models(seed: int = 42) -> Dict[str, Any]:
    """
    Initialize models with tuned hyperparameters.
    
    Args:
        seed: Random seed
        
    Returns:
        Dictionary of model instances
    """
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    from catboost import CatBoostRegressor
    
    models = {
        'lgbm': LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=8,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ),
        'xgb': XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=8,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
            early_stopping_rounds=50,
        ),
        'cat': CatBoostRegressor(
            iterations=1000,
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=3,
            min_data_in_leaf=20,
            random_seed=seed,
            verbose=False,
            early_stopping_rounds=50,
        ),
    }
    
    return models


def train_with_kfold(
    X: pd.DataFrame,
    y: np.ndarray,
    models: Dict[str, Any],
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, List[Any]], np.ndarray]:
    """
    Train models with K-Fold Cross Validation.
    
    Args:
        X: Feature DataFrame
        y: Target array
        models: Dictionary of model instances
        n_folds: Number of folds
        seed: Random seed
        
    Returns:
        Tuple of (trained models by fold, OOF predictions)
    """
    logger.info(f"Training with {n_folds}-fold CV...")
    
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    oof_preds = {name: np.zeros(len(X)) for name in models}
    trained_models = {name: [] for name in models}
    fold_scores = {name: [] for name in models}
    
    X_array = X.values if isinstance(X, pd.DataFrame) else X
    feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else None
    
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_array)):
        logger.info(f"  Fold {fold_idx + 1}/{n_folds}")
        
        X_train_fold, X_val_fold = X_array[train_idx], X_array[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        for name, model in models.items():
            # Clone model for this fold
            model_clone = model.__class__(**model.get_params())
            
            # Fit with early stopping
            import lightgbm as lgb
            
            if name == 'lgbm':
                model_clone.fit(
                    X_train_fold, y_train_fold,
                    eval_set=[(X_val_fold, y_val_fold)],
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
            elif name == 'xgb':
                model_clone.fit(
                    X_train_fold, y_train_fold,
                    eval_set=[(X_val_fold, y_val_fold)],
                    verbose=False,
                )
            elif name == 'cat':
                model_clone.fit(
                    X_train_fold, y_train_fold,
                    eval_set=(X_val_fold, y_val_fold),
                    verbose=False,
                )
            else:
                model_clone.fit(X_train_fold, y_train_fold)
            
            # Predict OOF
            pred = model_clone.predict(X_val_fold)
            oof_preds[name][val_idx] = pred
            
            # Store model
            trained_models[name].append(model_clone)
            
            # Calculate fold RMSE (on log scale)
            fold_rmse = np.sqrt(mean_squared_error(y_val_fold, pred))
            fold_scores[name].append(fold_rmse)
    
    # Print CV scores
    logger.info("=" * 50)
    logger.info("Cross-Validation Results (Log Scale RMSE):")
    for name, scores in fold_scores.items():
        logger.info(f"  {name}: {np.mean(scores):.6f} ± {np.std(scores):.6f}")
    
    return trained_models, oof_preds


def ensemble_predict(
    trained_models: Dict[str, List[Any]],
    X: np.ndarray,
    weights: Dict[str, float] = None,
) -> np.ndarray:
    """
    Make ensemble predictions with weighted average.
    
    Args:
        trained_models: Trained models by fold
        X: Features to predict
        weights: Model weights (default: equal)
        
    Returns:
        Ensemble predictions
    """
    if weights is None:
        weights = {name: 1.0 / len(trained_models) for name in trained_models}
    
    # Normalize weights
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    
    predictions = np.zeros(len(X))
    
    for name, fold_models in trained_models.items():
        model_preds = np.zeros(len(X))
        for model in fold_models:
            model_preds += model.predict(X)
        model_preds /= len(fold_models)
        
        predictions += weights.get(name, 0) * model_preds
    
    return predictions


# =============================================================================
# 5. EVALUATION
# =============================================================================
def evaluate_predictions(
    y_true: np.ndarray,
    y_pred_log: np.ndarray,
    preprocessor: AdvancedPreprocessor,
) -> Dict[str, float]:
    """
    Evaluate predictions with inverse transform.
    
    Args:
        y_true: True values (original scale)
        y_pred_log: Predictions (log scale)
        preprocessor: Preprocessor for inverse transform
        
    Returns:
        Dictionary of metrics
    """
    # Inverse transform predictions
    y_pred = preprocessor.transform_target(y_pred_log, inverse=True)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1))) * 100
    
    # R-squared
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2,
    }
    
    return metrics


def plot_feature_importance(
    trained_models: Dict[str, List[Any]],
    feature_names: List[str],
    output_dir: Path,
    top_n: int = 30,
):
    """
    Plot feature importance from trained models.
    
    Args:
        trained_models: Trained models by fold
        feature_names: List of feature names
        output_dir: Output directory
        top_n: Number of top features to show
    """
    logger.info("Plotting feature importance...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    
    for idx, (name, fold_models) in enumerate(trained_models.items()):
        # Average importance across folds
        importances = np.zeros(len(feature_names))
        
        for model in fold_models:
            if hasattr(model, 'feature_importances_'):
                importances += model.feature_importances_
        
        importances /= len(fold_models)
        
        # Sort by importance
        indices = np.argsort(importances)[-top_n:]
        
        ax = axes[idx]
        ax.barh(range(len(indices)), importances[indices])
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Importance')
        ax.set_title(f'{name.upper()} Feature Importance')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"  Saved to {output_dir / 'feature_importance.png'}")


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
):
    """
    Plot actual vs predicted values.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        output_dir: Output directory
    """
    output_dir = Path(output_dir)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Scatter plot
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.3, s=10)
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([0, max_val], [0, max_val], 'r--', label='Perfect')
    ax1.set_xlabel('Actual')
    ax1.set_ylabel('Predicted')
    ax1.set_title('Actual vs Predicted')
    ax1.legend()
    
    # Residual distribution
    ax2 = axes[1]
    residuals = y_true - y_pred
    ax2.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    ax2.axvline(x=0, color='r', linestyle='--')
    ax2.set_xlabel('Residual')
    ax2.set_ylabel('Frequency')
    ax2.set_title(f'Residual Distribution (Mean: {np.mean(residuals):,.0f})')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'predictions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"  Saved to {output_dir / 'predictions.png'}")


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def run_pipeline(data_path: str = None) -> Dict[str, Any]:
    """
    Run the complete ML pipeline.
    
    Args:
        data_path: Path to training data
        
    Returns:
        Dictionary with results
    """
    print("=" * 70)
    print("ADVANCED ML PIPELINE - BANK TRANSACTION PREDICTION")
    print("=" * 70)
    
    # Set seed
    set_seed(CONFIG['random_seed'])
    
    # Create output directory
    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ==========================================================================
    # 1. LOAD DATA
    # ==========================================================================
    print("\n[1/6] Loading Data...")
    df = load_data(data_path)
    
    # Separate features and target
    target_col = CONFIG['target_col']
    id_col = CONFIG['id_col']
    
    y = df[target_col].copy()
    X = df.drop(columns=[target_col, id_col], errors='ignore')
    
    print(f"  Features: {X.shape[1]}, Samples: {X.shape[0]:,}")
    print(f"  Target: {target_col} (mean: {y.mean():,.2f}, std: {y.std():,.2f})")
    
    # ==========================================================================
    # 2. TRAIN/TEST SPLIT
    # ==========================================================================
    print("\n[2/6] Train/Test Split (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_seed'],
    )
    print(f"  Train: {len(X_train):,}, Test: {len(X_test):,}")
    
    # ==========================================================================
    # 3. PREPROCESSING
    # ==========================================================================
    print("\n[3/6] Preprocessing...")
    preprocessor = AdvancedPreprocessor(
        target_col=target_col,
        categorical_cols=CONFIG['categorical_cols'],
        winsor_lower=CONFIG['winsor_lower'],
        winsor_upper=CONFIG['winsor_upper'],
    )
    
    # Fit on training data
    X_train_processed, y_train_log = preprocessor.fit_transform(X_train, y_train)
    X_test_processed = preprocessor.transform_features(X_test)
    
    print(f"  Winsorization: {CONFIG['winsor_lower']*100:.0f}th - {CONFIG['winsor_upper']*100:.0f}th percentile")
    print(f"  Target transformed with log1p")
    print(f"  Scaled with RobustScaler")
    
    # ==========================================================================
    # 4. FEATURE ENGINEERING
    # ==========================================================================
    print("\n[4/6] Feature Engineering...")
    feature_engineer = AdvancedFeatureEngineer(
        n_clusters=CONFIG['n_clusters'],
        n_bins=CONFIG['n_bins'],
        balance_cols=CONFIG['balance_cols'],
    )
    
    # Fit on training, transform both
    X_train_engineered = feature_engineer.fit_transform(X_train_processed)
    X_test_engineered = feature_engineer.transform(X_test_processed)
    
    print(f"  Features after engineering: {X_train_engineered.shape[1]}")
    print(f"  New features created: {X_train_engineered.shape[1] - X_train_processed.shape[1]}")
    
    # Handle any remaining NaN/Inf
    X_train_engineered = X_train_engineered.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test_engineered = X_test_engineered.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    feature_names = X_train_engineered.columns.tolist()
    
    # ==========================================================================
    # 5. MODEL TRAINING
    # ==========================================================================
    print("\n[5/6] Training Models with K-Fold CV...")
    models = get_models(seed=CONFIG['random_seed'])
    
    trained_models, oof_preds = train_with_kfold(
        X_train_engineered,
        y_train_log,
        models,
        n_folds=CONFIG['n_folds'],
        seed=CONFIG['random_seed'],
    )
    
    # ==========================================================================
    # 6. EVALUATION
    # ==========================================================================
    print("\n[6/6] Evaluating Models...")
    
    results = {}
    
    # Evaluate individual models on OOF predictions
    print("\n  OOF Validation Results (Original Scale):")
    print("  " + "-" * 50)
    
    for name, preds in oof_preds.items():
        metrics = evaluate_predictions(y_train.values, preds, preprocessor)
        results[f'{name}_oof'] = metrics
        print(f"  {name.upper():>5}: RMSE = {metrics['RMSE']:>12,.0f} | R² = {metrics['R2']:.4f}")
    
    # Ensemble OOF
    weights = CONFIG['ensemble_weights']
    ensemble_oof = np.zeros(len(y_train))
    for name, preds in oof_preds.items():
        ensemble_oof += weights.get(name, 0) * preds
    
    ensemble_oof_metrics = evaluate_predictions(y_train.values, ensemble_oof, preprocessor)
    results['ensemble_oof'] = ensemble_oof_metrics
    print("  " + "-" * 50)
    print(f"  {'ENSEMBLE':>5}: RMSE = {ensemble_oof_metrics['RMSE']:>12,.0f} | R² = {ensemble_oof_metrics['R2']:.4f}")
    
    # Evaluate on test set
    print("\n  Test Set Results (Original Scale):")
    print("  " + "-" * 50)
    
    X_test_array = X_test_engineered.values
    
    for name, fold_models in trained_models.items():
        test_pred_log = np.zeros(len(X_test))
        for model in fold_models:
            test_pred_log += model.predict(X_test_array)
        test_pred_log /= len(fold_models)
        
        metrics = evaluate_predictions(y_test.values, test_pred_log, preprocessor)
        results[f'{name}_test'] = metrics
        print(f"  {name.upper():>5}: RMSE = {metrics['RMSE']:>12,.0f} | R² = {metrics['R2']:.4f}")
    
    # Ensemble test
    test_ensemble_pred = ensemble_predict(trained_models, X_test_array, weights)
    ensemble_test_metrics = evaluate_predictions(y_test.values, test_ensemble_pred, preprocessor)
    results['ensemble_test'] = ensemble_test_metrics
    print("  " + "-" * 50)
    print(f"  {'ENSEMBLE':>5}: RMSE = {ensemble_test_metrics['RMSE']:>12,.0f} | R² = {ensemble_test_metrics['R2']:.4f}")
    
    # ==========================================================================
    # VISUALIZATION
    # ==========================================================================
    print("\n  Generating Plots...")
    
    # Feature importance
    plot_feature_importance(trained_models, feature_names, output_dir)
    
    # Predictions
    test_pred_final = preprocessor.transform_target(test_ensemble_pred, inverse=True)
    plot_predictions(y_test.values, test_pred_final, output_dir)
    
    # ==========================================================================
    # SUMMARY
    # ==========================================================================
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"\n  Final Test RMSE: {ensemble_test_metrics['RMSE']:,.0f}")
    print(f"  Target RMSE:     < 1,000,000")
    print(f"  Status:          {'✓ PASSED' if ensemble_test_metrics['RMSE'] < 1_000_000 else '✗ NEEDS IMPROVEMENT'}")
    print(f"\n  Outputs saved to: {output_dir}")
    
    return {
        'results': results,
        'trained_models': trained_models,
        'preprocessor': preprocessor,
        'feature_engineer': feature_engineer,
        'feature_names': feature_names,
    }


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Advanced ML Pipeline')
    parser.add_argument(
        '--data', '-d',
        type=str,
        default=None,
        help='Path to training data CSV'
    )
    
    args = parser.parse_args()
    
    try:
        results = run_pipeline(data_path=args.data)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise
