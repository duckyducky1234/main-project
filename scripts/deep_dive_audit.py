#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DEEP DIVE AUDIT - Breaking the 1.15M RMSE Barrier
==================================================
Current: RMSE = 1,276,000
Target:  RMSE < 1,150,000

Step 1: Data Distribution Audit
Step 2: Advanced Feature Engineering
Step 3: Aggressive Outlier Handling
Step 4: Model Retraining & Error Analysis

Author: Lead Data Scientist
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
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error

warnings.filterwarnings('ignore')

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    'seed': 42,
    'test_size': 0.2,
    'target_col': 'Avg_Trans_Amount',
    'id_col': 'Customer_number',
    'categorical_cols': ['Client_gender', 'Staff', 'SMS', 'Verify_method', 'EB_register_channel', 'Churn'],
    'output_dir': PROJECT_ROOT / 'outputs' / 'deep_dive',
    
    # Aggressive outlier handling
    'outlier_percentile': 0.98,  # 98th percentile
    
    # K-Means options
    'kmeans_clusters': [5, 10],
    
    # Top correlated features for polynomial
    'top_n_features': 3,
}

set_seed(CONFIG['seed'])


# =============================================================================
# STEP 1: DATA DISTRIBUTION AUDIT
# =============================================================================
class DataDistributionAuditor:
    """
    Comprehensive data distribution audit.
    
    Checks:
    1. Zero-Inflation
    2. Low Variance Features
    3. Duplicate Feature Groups
    """
    
    def __init__(self, df: pd.DataFrame, target_col: str, id_col: str):
        self.df = df.copy()
        self.target_col = target_col
        self.id_col = id_col
        self.audit_results = {}
    
    def check_zero_inflation(self, threshold: float = 0.0001) -> Dict[str, Any]:
        """
        Check what percentage of target is zero or near-zero.
        
        If > 20%, recommend Two-Stage Model.
        """
        print("\n" + "=" * 70)
        print("AUDIT 1: ZERO-INFLATION CHECK")
        print("=" * 70)
        
        target = self.df[self.target_col]
        
        # Exact zeros
        n_zeros = (target == 0).sum()
        pct_zeros = n_zeros / len(target) * 100
        
        # Near-zeros (< 0.0001 * mean)
        near_zero_threshold = target.mean() * threshold
        n_near_zeros = (target < near_zero_threshold).sum()
        pct_near_zeros = n_near_zeros / len(target) * 100
        
        # Very low values (< 1% of mean)
        low_threshold = target.mean() * 0.01
        n_low = (target < low_threshold).sum()
        pct_low = n_low / len(target) * 100
        
        print(f"\n  Target: {self.target_col}")
        print(f"  Mean: {target.mean():,.0f}")
        print(f"  Median: {target.median():,.0f}")
        print(f"  Min: {target.min():,.0f}")
        print(f"  Max: {target.max():,.0f}")
        print(f"\n  Zero-Inflation Analysis:")
        print(f"  " + "-" * 50)
        print(f"  Exact zeros:           {n_zeros:>8,} ({pct_zeros:>5.2f}%)")
        print(f"  Near-zeros (<{near_zero_threshold:,.0f}): {n_near_zeros:>8,} ({pct_near_zeros:>5.2f}%)")
        print(f"  Low values (<{low_threshold:,.0f}):  {n_low:>8,} ({pct_low:>5.2f}%)")
        
        # Recommendation
        if pct_zeros > 20:
            print(f"\n  ⚠️  ALERT: {pct_zeros:.1f}% zeros detected!")
            print(f"  → RECOMMENDATION: Implement Two-Stage Model")
            print(f"     Stage 1: Classify 0 vs Non-0")
            print(f"     Stage 2: Regress on Non-0 only")
            need_two_stage = True
        elif pct_near_zeros > 20:
            print(f"\n  ⚠️  ALERT: {pct_near_zeros:.1f}% near-zero values!")
            print(f"  → RECOMMENDATION: Consider treating near-zeros as zeros")
            need_two_stage = True
        else:
            print(f"\n  ✓ Zero-inflation is NOT a major issue")
            need_two_stage = False
        
        result = {
            'n_zeros': n_zeros,
            'pct_zeros': pct_zeros,
            'n_near_zeros': n_near_zeros,
            'pct_near_zeros': pct_near_zeros,
            'need_two_stage': need_two_stage,
        }
        self.audit_results['zero_inflation'] = result
        return result
    
    def check_low_variance_features(self, threshold: float = 0.90) -> Dict[str, Any]:
        """
        Identify features where > 90% of values are identical.
        These are noise and should be dropped.
        """
        print("\n" + "=" * 70)
        print("AUDIT 2: LOW VARIANCE FEATURE CHECK")
        print("=" * 70)
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c not in [self.id_col, self.target_col]]
        
        low_variance_features = []
        
        print(f"\n  Checking {len(numeric_cols)} numeric features...")
        print(f"  Threshold: > {threshold*100:.0f}% identical values = DROP")
        print(f"\n  " + "-" * 60)
        
        for col in numeric_cols:
            # Get most common value ratio
            mode_count = self.df[col].value_counts().iloc[0]
            mode_ratio = mode_count / len(self.df)
            
            if mode_ratio >= threshold:
                mode_value = self.df[col].value_counts().index[0]
                low_variance_features.append({
                    'feature': col,
                    'mode_value': mode_value,
                    'mode_ratio': mode_ratio,
                })
                print(f"  ✗ {col:35s} | {mode_ratio*100:>5.1f}% = {mode_value}")
        
        if low_variance_features:
            print(f"\n  ⚠️  FOUND {len(low_variance_features)} low-variance features!")
            print(f"  → ACTION: Drop these features immediately")
        else:
            print(f"\n  ✓ No low-variance features found")
        
        result = {
            'low_variance_features': low_variance_features,
            'features_to_drop': [f['feature'] for f in low_variance_features],
        }
        self.audit_results['low_variance'] = result
        return result
    
    def check_duplicate_trap(self) -> Dict[str, Any]:
        """
        Check for groups with identical features but different target values.
        This confuses the model.
        """
        print("\n" + "=" * 70)
        print("AUDIT 3: DUPLICATE TRAP CHECK")
        print("=" * 70)
        
        feature_cols = [c for c in self.df.columns if c not in [self.id_col, self.target_col]]
        
        # Group by all features
        grouped = self.df.groupby(feature_cols)[self.target_col].agg(['count', 'nunique', 'std', 'mean'])
        
        # Find groups with multiple different target values
        conflicting = grouped[grouped['nunique'] > 1]
        
        n_conflicting_groups = len(conflicting)
        n_conflicting_rows = conflicting['count'].sum() if n_conflicting_groups > 0 else 0
        
        print(f"\n  Checking for identical feature sets with different targets...")
        print(f"  " + "-" * 50)
        print(f"  Total unique feature combinations: {len(grouped):,}")
        print(f"  Conflicting groups (same features, diff target): {n_conflicting_groups:,}")
        print(f"  Rows affected: {n_conflicting_rows:,} ({n_conflicting_rows/len(self.df)*100:.2f}%)")
        
        if n_conflicting_groups > 0:
            # Show variance in conflicting groups
            avg_std = conflicting['std'].mean()
            max_std = conflicting['std'].max()
            print(f"\n  Within-group target variation:")
            print(f"    - Average std: {avg_std:,.0f}")
            print(f"    - Max std:     {max_std:,.0f}")
            
            if n_conflicting_rows / len(self.df) > 0.05:
                print(f"\n  ⚠️  ALERT: Significant duplicate trap detected!")
                print(f"  → This limits model accuracy (irreducible noise)")
            else:
                print(f"\n  ℹ️  Minor duplicate trap (likely acceptable)")
        else:
            print(f"\n  ✓ No duplicate trap detected")
        
        result = {
            'n_conflicting_groups': n_conflicting_groups,
            'n_conflicting_rows': n_conflicting_rows,
            'pct_affected': n_conflicting_rows / len(self.df) * 100,
        }
        self.audit_results['duplicate_trap'] = result
        return result
    
    def run_full_audit(self) -> Dict[str, Any]:
        """Run all audit checks."""
        self.check_zero_inflation()
        self.check_low_variance_features()
        self.check_duplicate_trap()
        
        print("\n" + "=" * 70)
        print("AUDIT SUMMARY")
        print("=" * 70)
        
        # Summary
        zi = self.audit_results['zero_inflation']
        lv = self.audit_results['low_variance']
        dt = self.audit_results['duplicate_trap']
        
        print(f"\n  1. Zero-Inflation: {zi['pct_zeros']:.2f}% zeros")
        print(f"     → Two-Stage Model Needed: {'YES' if zi['need_two_stage'] else 'NO'}")
        
        print(f"\n  2. Low-Variance Features: {len(lv['features_to_drop'])} to drop")
        if lv['features_to_drop']:
            print(f"     → Drop: {lv['features_to_drop']}")
        
        print(f"\n  3. Duplicate Trap: {dt['n_conflicting_rows']:,} rows affected ({dt['pct_affected']:.2f}%)")
        
        return self.audit_results


# =============================================================================
# STEP 2: ADVANCED FEATURE ENGINEERING
# =============================================================================
class AdvancedFeatureEngineer:
    """
    Advanced feature engineering for breaking RMSE barrier.
    
    1. Polynomial Features (top correlated)
    2. K-Means Segmentation
    3. Binning Continuous Variables
    """
    
    def __init__(self, target_col: str, categorical_cols: List[str]):
        self.target_col = target_col
        self.categorical_cols = categorical_cols
        
        self._scaler = StandardScaler()
        self._kmeans_models = {}
        self._top_features = []
        self._bin_edges = {}
        self._label_encoders = {}
        self._is_fitted = False
    
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'AdvancedFeatureEngineer':
        """
        Fit feature engineering transformers.
        """
        print("\n" + "=" * 70)
        print("STEP 2: ADVANCED FEATURE ENGINEERING - FIT")
        print("=" * 70)
        
        # 1. Find top correlated features for polynomial
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        correlations = {}
        for col in numeric_cols:
            correlations[col] = abs(X[col].corr(pd.Series(y)))
        
        sorted_corr = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        self._top_features = [f[0] for f in sorted_corr[:CONFIG['top_n_features']]]
        
        print(f"\n  [1] Top {CONFIG['top_n_features']} Correlated Features for Polynomial:")
        for i, (feat, corr) in enumerate(sorted_corr[:CONFIG['top_n_features']]):
            print(f"      {i+1}. {feat}: {corr:.4f}")
        
        # 2. Fit K-Means on scaled data
        cluster_cols = [c for c in numeric_cols if c in X.columns]
        X_scaled = self._scaler.fit_transform(X[cluster_cols].fillna(0))
        
        print(f"\n  [2] K-Means Segmentation:")
        for k in CONFIG['kmeans_clusters']:
            kmeans = KMeans(n_clusters=k, random_state=CONFIG['seed'], n_init=10)
            kmeans.fit(X_scaled)
            self._kmeans_models[k] = kmeans
            
            # Show cluster distribution
            labels = kmeans.labels_
            unique, counts = np.unique(labels, return_counts=True)
            print(f"      K={k}: {dict(zip(unique, counts))}")
        
        # 3. Compute bin edges for Age and Tenure
        print(f"\n  [3] Binning Continuous Variables:")
        bin_configs = {
            'Age': [18, 22, 30, 40, 50, 60, 100],
            'Tenure': [0, 1, 3, 5, 10, 20, 50],
        }
        
        for col, edges in bin_configs.items():
            if col in X.columns:
                self._bin_edges[col] = edges
                print(f"      {col}: {edges}")
        
        # 4. Fit label encoders
        for col in self.categorical_cols:
            if col in X.columns:
                le = LabelEncoder()
                le.fit(X[col].astype(str).fillna('MISSING'))
                self._label_encoders[col] = le
        
        self._cluster_cols = cluster_cols
        self._is_fitted = True
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features with advanced engineering.
        """
        if not self._is_fitted:
            raise ValueError("AdvancedFeatureEngineer not fitted!")
        
        X = X.copy()
        
        # 1. POLYNOMIAL FEATURES
        # Squared terms
        for feat in self._top_features:
            if feat in X.columns:
                X[f'{feat}_squared'] = X[feat] ** 2
        
        # Interaction terms (pairwise)
        for i, f1 in enumerate(self._top_features):
            for f2 in self._top_features[i+1:]:
                if f1 in X.columns and f2 in X.columns:
                    X[f'{f1}_x_{f2}'] = X[f1] * X[f2]
        
        # 2. K-MEANS CLUSTER ID
        X_scaled = self._scaler.transform(X[self._cluster_cols].fillna(0))
        for k, kmeans in self._kmeans_models.items():
            X[f'Cluster_K{k}'] = kmeans.predict(X_scaled)
        
        # 3. BINNING
        for col, edges in self._bin_edges.items():
            if col in X.columns:
                X[f'{col}_Bin'] = pd.cut(X[col], bins=edges, labels=False, include_lowest=True)
                X[f'{col}_Bin'] = X[f'{col}_Bin'].fillna(-1).astype(int)
        
        # 4. ENCODE CATEGORICALS
        for col, le in self._label_encoders.items():
            if col in X.columns:
                X[col] = X[col].astype(str).fillna('MISSING')
                known_labels = set(le.classes_)
                X[col] = X[col].apply(lambda x: x if x in known_labels else 'MISSING')
                X[col] = le.transform(X[col])
        
        # 5. ADDITIONAL RATIO FEATURES
        if 'Avg_CurrentAccount_Balance' in X.columns and 'Avg_Loan_Balance' in X.columns:
            X['Deposit_to_Loan'] = X['Avg_CurrentAccount_Balance'] / (X['Avg_Loan_Balance'].abs() + 1)
        
        if 'Avg_Trans_no_month' in X.columns and 'Tenure' in X.columns:
            X['Trans_Velocity'] = X['Avg_Trans_no_month'] / (X['Tenure'] + 1)
        
        if 'Age' in X.columns and 'Tenure' in X.columns:
            X['Banking_Maturity'] = X['Tenure'] / (X['Age'] - 18 + 1)
        
        # Handle infinities and NaN
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Fit and transform."""
        self.fit(X, y)
        return self.transform(X)


# =============================================================================
# STEP 3: AGGRESSIVE OUTLIER HANDLING
# =============================================================================
def apply_aggressive_outlier_cap(y: np.ndarray, percentile: float = 0.98) -> Tuple[np.ndarray, float]:
    """
    Apply aggressive outlier capping on training target only.
    
    Cap at specified percentile (default 98th).
    """
    print("\n" + "=" * 70)
    print("STEP 3: AGGRESSIVE OUTLIER HANDLING (TRAINING ONLY)")
    print("=" * 70)
    
    cap_value = np.percentile(y, percentile * 100)
    
    n_above = (y > cap_value).sum()
    pct_above = n_above / len(y) * 100
    
    print(f"\n  Original target stats:")
    print(f"    Mean:   {y.mean():>12,.0f}")
    print(f"    Median: {np.median(y):>12,.0f}")
    print(f"    Max:    {y.max():>12,.0f}")
    
    print(f"\n  Capping at {percentile*100:.0f}th percentile = {cap_value:,.0f}")
    print(f"  Rows affected: {n_above:,} ({pct_above:.2f}%)")
    
    y_capped = np.clip(y, None, cap_value)
    
    print(f"\n  After capping:")
    print(f"    Mean:   {y_capped.mean():>12,.0f}")
    print(f"    Median: {np.median(y_capped):>12,.0f}")
    print(f"    Max:    {y_capped.max():>12,.0f}")
    
    return y_capped, cap_value


# =============================================================================
# STEP 4: MODEL RETRAINING & ERROR ANALYSIS
# =============================================================================
def train_xgboost_models(X_train: pd.DataFrame, y_train_log: np.ndarray,
                         X_val: pd.DataFrame, y_val_orig: np.ndarray) -> Dict[str, Any]:
    """
    Train XGBoost with different objectives and analyze errors.
    """
    from xgboost import XGBRegressor
    
    print("\n" + "=" * 70)
    print("STEP 4: MODEL RETRAINING (XGBoost)")
    print("=" * 70)
    
    results = {}
    
    # Objectives to try
    objectives = {
        'squarederror': 'reg:squarederror',
        'huber': 'reg:pseudohubererror',
    }
    
    for name, objective in objectives.items():
        print(f"\n  Training XGBoost with objective: {objective}")
        
        model = XGBRegressor(
            n_estimators=1500,
            learning_rate=0.02,
            max_depth=10,
            min_child_weight=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=3.0,
            gamma=0.1,
            objective=objective,
            random_state=CONFIG['seed'],
            n_jobs=-1,
            verbosity=0,
            early_stopping_rounds=50,
        )
        
        model.fit(
            X_train, y_train_log,
            eval_set=[(X_val, np.log1p(y_val_orig))],
            verbose=False,
        )
        
        # Predict and inverse transform
        y_pred_log = model.predict(X_val)
        y_pred = np.expm1(y_pred_log)
        
        # Ensure non-negative and handle infinities
        y_pred = np.clip(y_pred, 0, 1e12)
        y_pred = np.nan_to_num(y_pred, nan=0, posinf=1e12, neginf=0)
        
        rmse = np.sqrt(mean_squared_error(y_val_orig, y_pred))
        
        print(f"  → RMSE: {rmse:,.0f}")
        
        results[name] = {
            'model': model,
            'predictions': y_pred,
            'rmse': rmse,
        }
    
    return results


def analyze_errors_by_cluster(y_true: np.ndarray, y_pred: np.ndarray,
                              X_val: pd.DataFrame) -> Dict[str, Any]:
    """
    Deep error analysis grouped by cluster.
    """
    print("\n" + "=" * 70)
    print("STEP 4: DEEP ERROR ANALYSIS BY CLUSTER")
    print("=" * 70)
    
    residuals = y_true - y_pred
    abs_errors = np.abs(residuals)
    
    # Find cluster columns
    cluster_cols = [c for c in X_val.columns if c.startswith('Cluster_K')]
    
    if not cluster_cols:
        print("  No cluster columns found!")
        return {}
    
    analysis = {}
    
    for cluster_col in cluster_cols:
        print(f"\n  Analysis by {cluster_col}:")
        print("  " + "-" * 60)
        
        clusters = X_val[cluster_col].values
        unique_clusters = np.unique(clusters)
        
        cluster_stats = []
        
        for c in sorted(unique_clusters):
            mask = clusters == c
            n_samples = mask.sum()
            
            if n_samples == 0:
                continue
            
            cluster_rmse = np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
            cluster_mae = np.mean(abs_errors[mask])
            cluster_mean_actual = y_true[mask].mean()
            cluster_mean_pred = y_pred[mask].mean()
            cluster_bias = cluster_mean_pred - cluster_mean_actual
            
            cluster_stats.append({
                'cluster': c,
                'n_samples': n_samples,
                'rmse': cluster_rmse,
                'mae': cluster_mae,
                'mean_actual': cluster_mean_actual,
                'mean_pred': cluster_mean_pred,
                'bias': cluster_bias,
            })
            
            print(f"  Cluster {c}: n={n_samples:>5,} | RMSE={cluster_rmse:>12,.0f} | "
                  f"Bias={cluster_bias:>+12,.0f}")
        
        # Find worst cluster
        worst = max(cluster_stats, key=lambda x: x['rmse'])
        print(f"\n  → WORST CLUSTER: {worst['cluster']} (RMSE = {worst['rmse']:,.0f})")
        print(f"    - Samples: {worst['n_samples']:,}")
        print(f"    - Mean Actual: {worst['mean_actual']:,.0f}")
        print(f"    - Mean Predicted: {worst['mean_pred']:,.0f}")
        print(f"    - Bias: {worst['bias']:+,.0f}")
        
        analysis[cluster_col] = {
            'stats': cluster_stats,
            'worst_cluster': worst,
        }
    
    return analysis


def train_ensemble_models(X_train: pd.DataFrame, y_train_log: np.ndarray,
                          X_val: pd.DataFrame, y_val_orig: np.ndarray) -> Dict[str, Any]:
    """
    Train ensemble of LightGBM + XGBoost + CatBoost.
    """
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    from catboost import CatBoostRegressor
    import lightgbm as lgb
    
    print("\n" + "=" * 70)
    print("ENSEMBLE TRAINING (LGBM + XGB + CatBoost)")
    print("=" * 70)
    
    models = {}
    predictions = {}
    
    # LightGBM
    print("\n  Training LightGBM...")
    lgbm = LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.015,
        max_depth=12,
        num_leaves=80,
        min_child_samples=40,
        subsample=0.75,
        colsample_bytree=0.75,
        reg_alpha=3.0,
        reg_lambda=3.0,
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_train, y_train_log,
        eval_set=[(X_val, np.log1p(y_val_orig))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    lgbm_pred = np.expm1(lgbm.predict(X_val))
    lgbm_rmse = np.sqrt(mean_squared_error(y_val_orig, lgbm_pred))
    print(f"  → LGBM RMSE: {lgbm_rmse:,.0f}")
    models['lgbm'] = lgbm
    predictions['lgbm'] = lgbm_pred
    
    # XGBoost
    print("\n  Training XGBoost...")
    xgb = XGBRegressor(
        n_estimators=1500,
        learning_rate=0.015,
        max_depth=10,
        min_child_weight=40,
        subsample=0.75,
        colsample_bytree=0.75,
        reg_alpha=3.0,
        reg_lambda=3.0,
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbosity=0,
        early_stopping_rounds=50,
    )
    xgb.fit(
        X_train, y_train_log,
        eval_set=[(X_val, np.log1p(y_val_orig))],
        verbose=False,
    )
    xgb_pred = np.expm1(xgb.predict(X_val))
    xgb_rmse = np.sqrt(mean_squared_error(y_val_orig, xgb_pred))
    print(f"  → XGB RMSE: {xgb_rmse:,.0f}")
    models['xgb'] = xgb
    predictions['xgb'] = xgb_pred
    
    # CatBoost
    print("\n  Training CatBoost...")
    cat = CatBoostRegressor(
        iterations=1500,
        learning_rate=0.015,
        depth=10,
        l2_leaf_reg=3.0,
        min_data_in_leaf=40,
        random_seed=CONFIG['seed'],
        verbose=False,
        early_stopping_rounds=50,
    )
    cat.fit(
        X_train, y_train_log,
        eval_set=(X_val, np.log1p(y_val_orig)),
        verbose=False,
    )
    cat_pred = np.expm1(cat.predict(X_val))
    cat_rmse = np.sqrt(mean_squared_error(y_val_orig, cat_pred))
    print(f"  → CAT RMSE: {cat_rmse:,.0f}")
    models['cat'] = cat
    predictions['cat'] = cat_pred
    
    # Ensemble with different weights
    print("\n  Ensemble Predictions:")
    print("  " + "-" * 50)
    
    ensemble_configs = [
        ('equal', {'lgbm': 0.33, 'xgb': 0.33, 'cat': 0.34}),
        ('lgbm_heavy', {'lgbm': 0.5, 'xgb': 0.3, 'cat': 0.2}),
        ('xgb_heavy', {'lgbm': 0.3, 'xgb': 0.5, 'cat': 0.2}),
        ('cat_heavy', {'lgbm': 0.3, 'xgb': 0.2, 'cat': 0.5}),
    ]
    
    best_ensemble = None
    best_rmse = float('inf')
    
    for name, weights in ensemble_configs:
        ens_pred = (
            weights['lgbm'] * predictions['lgbm'] +
            weights['xgb'] * predictions['xgb'] +
            weights['cat'] * predictions['cat']
        )
        ens_rmse = np.sqrt(mean_squared_error(y_val_orig, ens_pred))
        print(f"  {name:15s}: RMSE = {ens_rmse:>12,.0f}")
        
        if ens_rmse < best_rmse:
            best_rmse = ens_rmse
            best_ensemble = {
                'name': name,
                'weights': weights,
                'predictions': ens_pred,
                'rmse': ens_rmse,
            }
    
    print(f"\n  → BEST ENSEMBLE: {best_ensemble['name']} (RMSE = {best_ensemble['rmse']:,.0f})")
    
    return {
        'models': models,
        'individual_predictions': predictions,
        'best_ensemble': best_ensemble,
        'individual_rmse': {
            'lgbm': lgbm_rmse,
            'xgb': xgb_rmse,
            'cat': cat_rmse,
        }
    }


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def run_deep_dive():
    """
    Execute the complete Deep Dive audit and retraining pipeline.
    """
    print("=" * 70)
    print("DEEP DIVE AUDIT - BREAKING THE 1.15M BARRIER")
    print("=" * 70)
    print(f"Current: RMSE = 1,276,000")
    print(f"Target:  RMSE < 1,150,000")
    
    # Create output directory
    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\n[0] Loading Data...")
    data_path = PROJECT_ROOT / 'data' / 'raw' / 'train.csv'
    df = pd.read_csv(data_path)
    print(f"    Loaded {len(df):,} rows × {len(df.columns)} columns")
    
    # =========================================================================
    # STEP 1: DATA DISTRIBUTION AUDIT
    # =========================================================================
    auditor = DataDistributionAuditor(df, CONFIG['target_col'], CONFIG['id_col'])
    audit_results = auditor.run_full_audit()
    
    # Drop low-variance features if any
    features_to_drop = audit_results['low_variance']['features_to_drop']
    if features_to_drop:
        print(f"\n  Dropping {len(features_to_drop)} low-variance features...")
        df = df.drop(columns=features_to_drop, errors='ignore')
    
    # =========================================================================
    # TRAIN/VAL SPLIT
    # =========================================================================
    X = df.drop(columns=[CONFIG['target_col'], CONFIG['id_col']], errors='ignore')
    y = df[CONFIG['target_col']].values
    
    X_train, X_val, y_train_orig, y_val_orig = train_test_split(
        X, y, test_size=CONFIG['test_size'], random_state=CONFIG['seed']
    )
    
    print(f"\n  Train/Val Split: {len(X_train):,} / {len(X_val):,}")
    
    # =========================================================================
    # STEP 3: AGGRESSIVE OUTLIER HANDLING (before feature engineering)
    # =========================================================================
    y_train_capped, cap_value = apply_aggressive_outlier_cap(
        y_train_orig, 
        percentile=CONFIG['outlier_percentile']
    )
    
    # =========================================================================
    # STEP 2: ADVANCED FEATURE ENGINEERING
    # =========================================================================
    fe = AdvancedFeatureEngineer(
        target_col=CONFIG['target_col'],
        categorical_cols=CONFIG['categorical_cols']
    )
    
    X_train_fe = fe.fit_transform(X_train, y_train_capped)
    X_val_fe = fe.transform(X_val)
    
    print(f"\n  Features after engineering: {X_train_fe.shape[1]}")
    
    # Apply log1p to capped target
    y_train_log = np.log1p(y_train_capped)
    
    # =========================================================================
    # STEP 4: MODEL RETRAINING
    # =========================================================================
    
    # Train XGBoost with different objectives
    xgb_results = train_xgboost_models(X_train_fe, y_train_log, X_val_fe, y_val_orig)
    
    # Train full ensemble
    ensemble_results = train_ensemble_models(X_train_fe, y_train_log, X_val_fe, y_val_orig)
    
    # =========================================================================
    # ERROR ANALYSIS
    # =========================================================================
    best_pred = ensemble_results['best_ensemble']['predictions']
    error_analysis = analyze_errors_by_cluster(y_val_orig, best_pred, X_val_fe)
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    
    print(f"\n  XGBoost Results:")
    for name, res in xgb_results.items():
        print(f"    - {name}: {res['rmse']:,.0f}")
    
    print(f"\n  Ensemble Results:")
    for model, rmse in ensemble_results['individual_rmse'].items():
        print(f"    - {model.upper()}: {rmse:,.0f}")
    
    best = ensemble_results['best_ensemble']
    print(f"\n  Best Ensemble ({best['name']}): {best['rmse']:,.0f}")
    
    print(f"\n  " + "-" * 50)
    print(f"  Previous RMSE:  1,276,000")
    print(f"  Current RMSE:   {best['rmse']:,.0f}")
    print(f"  Improvement:    {1276000 - best['rmse']:+,.0f}")
    print(f"  Target:         < 1,150,000")
    print(f"  Status:         {'✓ TARGET ACHIEVED!' if best['rmse'] < 1150000 else '✗ Need more work'}")
    
    return {
        'audit_results': audit_results,
        'xgb_results': xgb_results,
        'ensemble_results': ensemble_results,
        'error_analysis': error_analysis,
        'final_rmse': best['rmse'],
    }


if __name__ == '__main__':
    results = run_deep_dive()
