#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RMSE Reduction Roadmap - Senior Data Scientist Approach
========================================================
Target: RMSE < 1,000,000 on Avg_Trans_Amount

Phase 1: Foundation (Data Sanity, Target Transform, Winsorization)
Phase 2: Feature Engineering (Ratios, Clustering, Interactions)
Phase 3: Aggressive Tuning (Optuna + Ensemble)

Author: Bank Predict Team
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
from sklearn.preprocessing import LabelEncoder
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
    'output_dir': PROJECT_ROOT / 'outputs' / 'rmse_roadmap',
}

set_seed(CONFIG['seed'])


# =============================================================================
# PHASE 1: THE FOUNDATION
# =============================================================================
def phase1_data_sanity_check(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Phase 1.1: Data Sanity Check
    - Check duplicate rows (same features, different Customer_number)
    - Check correlations between features and target
    """
    print("\n" + "=" * 70)
    print("PHASE 1.1: DATA SANITY CHECK")
    print("=" * 70)
    
    results = {}
    target = CONFIG['target_col']
    id_col = CONFIG['id_col']
    
    # 1. Check for duplicate rows (excluding ID and target)
    feature_cols = [c for c in df.columns if c not in [id_col, target]]
    
    # Find duplicates based on features only
    dup_mask = df.duplicated(subset=feature_cols, keep=False)
    n_feature_dups = dup_mask.sum()
    
    # Among those duplicates, check if Customer_number differs
    if n_feature_dups > 0:
        dup_df = df[dup_mask].copy()
        dup_groups = dup_df.groupby(feature_cols)[id_col].nunique()
        suspicious_dups = dup_groups[dup_groups > 1]
        n_suspicious = len(suspicious_dups)
    else:
        n_suspicious = 0
    
    print(f"\n  [1] Duplicate Check:")
    print(f"      - Rows with identical features: {n_feature_dups:,}")
    print(f"      - Suspicious duplicates (diff ID, same features): {n_suspicious:,}")
    
    if n_suspicious > 0:
        print(f"      ⚠️  ALERT: Found {n_suspicious} suspicious duplicate patterns!")
        results['duplicate_alert'] = True
    else:
        print(f"      ✓ No suspicious duplicates found")
        results['duplicate_alert'] = False
    
    results['n_feature_dups'] = n_feature_dups
    results['n_suspicious_dups'] = n_suspicious
    
    # 2. Check correlations with target
    print(f"\n  [2] Feature-Target Correlation Check:")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in [id_col, target]]
    
    correlations = {}
    for col in numeric_cols:
        corr = df[col].corr(df[target])
        correlations[col] = corr
    
    corr_df = pd.DataFrame.from_dict(correlations, orient='index', columns=['Correlation'])
    corr_df['Abs_Corr'] = corr_df['Correlation'].abs()
    corr_df = corr_df.sort_values('Abs_Corr', ascending=False)
    
    print(f"\n      Top 10 Correlations with {target}:")
    print("      " + "-" * 45)
    for idx, (feat, row) in enumerate(corr_df.head(10).iterrows()):
        print(f"      {idx+1:2}. {feat:35s} | {row['Correlation']:+.4f}")
    
    # Check if all correlations are weak
    max_corr = corr_df['Abs_Corr'].max()
    weak_signal = max_corr < 0.05
    
    if weak_signal:
        print(f"\n      ⚠️  ALERT: Max correlation = {max_corr:.4f} < 0.05")
        print(f"          Signal is too weak!")
        results['weak_signal_alert'] = True
    else:
        print(f"\n      ✓ Max correlation = {max_corr:.4f} (Signal exists)")
        results['weak_signal_alert'] = False
    
    results['correlations'] = corr_df
    results['max_correlation'] = max_corr
    
    return results


def phase1_prepare_data(df: pd.DataFrame, is_train: bool = True, 
                        p99_cap: float = None) -> Tuple[pd.DataFrame, Optional[float]]:
    """
    Phase 1.2 & 1.3: Target Transformation + Winsorization
    
    - Apply log1p to target
    - Winsorize at 99th percentile (train only)
    """
    df = df.copy()
    target = CONFIG['target_col']
    
    if is_train:
        # Calculate p99 on training data
        p99_cap = df[target].quantile(0.99)
        print(f"\n  Target p99 = {p99_cap:,.0f}")
        
        # Cap target at p99 (training only)
        n_capped = (df[target] > p99_cap).sum()
        df[target] = df[target].clip(upper=p99_cap)
        print(f"  Capped {n_capped:,} rows ({n_capped/len(df)*100:.2f}%) at p99")
    
    # Apply log1p transformation
    df[f'{target}_log'] = np.log1p(df[target])
    
    return df, p99_cap


def phase1_baseline_lgbm(X_train: pd.DataFrame, y_train: np.ndarray,
                         X_val: pd.DataFrame, y_val_original: np.ndarray) -> Dict[str, Any]:
    """
    Phase 1.4: Quick LightGBM Baseline
    
    Train on log-transformed target, evaluate on original scale
    """
    from lightgbm import LGBMRegressor
    import lightgbm as lgb
    
    print("\n" + "=" * 70)
    print("PHASE 1.4: LIGHTGBM BASELINE")
    print("=" * 70)
    
    # Simple baseline parameters
    model = LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbose=-1,
    )
    
    # Fit with early stopping
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, np.log1p(y_val_original))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    
    # Predict (in log scale)
    y_pred_log = model.predict(X_val)
    
    # Transform back to original scale
    y_pred = np.expm1(y_pred_log)
    
    # Calculate RMSE on original scale
    rmse = np.sqrt(mean_squared_error(y_val_original, y_pred))
    
    print(f"\n  PHASE 1 BASELINE RESULTS:")
    print(f"  " + "-" * 40)
    print(f"  RMSE (Original Scale): {rmse:,.0f}")
    print(f"  Target RMSE:           < 1,000,000")
    print(f"  Status:                {'✓ PASSED' if rmse < 1_000_000 else '✗ NEEDS PHASE 2'}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n  Top 10 Feature Importances:")
    print("  " + "-" * 40)
    for idx, row in importance.head(10).iterrows():
        print(f"  {row['feature']:35s} | {row['importance']:>8.0f}")
    
    return {
        'model': model,
        'rmse': rmse,
        'y_pred': y_pred,
        'feature_importance': importance,
    }


# =============================================================================
# PHASE 2: FEATURE ENGINEERING
# =============================================================================
def phase2_create_features(df: pd.DataFrame, y_train: np.ndarray = None,
                           kmeans_model: KMeans = None,
                           fit_kmeans: bool = True) -> Tuple[pd.DataFrame, KMeans]:
    """
    Phase 2: Feature Engineering
    
    1. Ratio Features
    2. Behavior Clustering
    3. Interaction Terms (to be added after Phase 1 importance)
    """
    df = df.copy()
    
    # 1. RATIO FEATURES (using existing columns, not target)
    # Balance Ratio = Avg_CurrentAccount_Balance / Avg_Loan_Balance
    if 'Avg_CurrentAccount_Balance' in df.columns and 'Avg_Loan_Balance' in df.columns:
        df['Balance_Ratio'] = df['Avg_CurrentAccount_Balance'] / (df['Avg_Loan_Balance'].abs() + 1)
        df['Deposit_Loan_Ratio'] = (df['Avg_CurrentAccount_Balance'] + df.get('Avg_TermDeposit_Balance', 0)) / (df['Avg_Loan_Balance'].abs() + 1)
    
    # Transaction ratios
    if 'Avg_Trans_no_month' in df.columns and 'Type_Transactions' in df.columns:
        df['Trans_per_Type'] = df['Avg_Trans_no_month'] / (df['Type_Transactions'] + 1)
    
    if 'Avg_Trans_no_month' in df.columns and 'Tenure' in df.columns:
        df['Trans_per_Tenure'] = df['Avg_Trans_no_month'] / (df['Tenure'] + 1)
    
    if 'No_CurrentAccount' in df.columns and 'No_TermDeposit' in df.columns:
        df['Account_Ratio'] = df['No_CurrentAccount'] / (df['No_TermDeposit'] + 1)
    
    # Balance per tenure
    if 'Avg_CurrentAccount_Balance' in df.columns and 'Tenure' in df.columns:
        df['Balance_per_Tenure'] = df['Avg_CurrentAccount_Balance'] / (df['Tenure'] + 1)
    
    # 2. BEHAVIOR CLUSTERING
    cluster_cols = []
    for col in ['Avg_CurrentAccount_Balance', 'Avg_TermDeposit_Balance', 'Avg_Loan_Balance', 
                'Tenure', 'Age']:
        if col in df.columns:
            cluster_cols.append(col)
    
    if len(cluster_cols) >= 3:
        X_cluster = df[cluster_cols].fillna(0).values
        
        if fit_kmeans:
            kmeans_model = KMeans(n_clusters=5, random_state=CONFIG['seed'], n_init=10)
            df['Cluster_ID'] = kmeans_model.fit_predict(X_cluster)
        else:
            df['Cluster_ID'] = kmeans_model.predict(X_cluster)
    
    return df, kmeans_model


def phase2_add_interactions(df: pd.DataFrame, top_features: List[str]) -> pd.DataFrame:
    """
    Add interaction terms for top features.
    """
    df = df.copy()
    
    # Create interactions between top 3 features
    for i, f1 in enumerate(top_features[:3]):
        for f2 in top_features[i+1:3]:
            if f1 in df.columns and f2 in df.columns:
                df[f'{f1}_x_{f2}'] = df[f1] * df[f2]
    
    return df


def phase2_train_lgbm(X_train: pd.DataFrame, y_train: np.ndarray,
                      X_val: pd.DataFrame, y_val_original: np.ndarray) -> Dict[str, Any]:
    """
    Phase 2: Retrain LightGBM with new features
    """
    from lightgbm import LGBMRegressor
    import lightgbm as lgb
    
    print("\n" + "=" * 70)
    print("PHASE 2: LIGHTGBM WITH ENGINEERED FEATURES")
    print("=" * 70)
    
    model = LGBMRegressor(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=10,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=0.5,
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbose=-1,
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, np.log1p(y_val_original))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    
    y_pred_log = model.predict(X_val)
    y_pred = np.expm1(y_pred_log)
    rmse = np.sqrt(mean_squared_error(y_val_original, y_pred))
    
    print(f"\n  PHASE 2 RESULTS:")
    print(f"  " + "-" * 40)
    print(f"  RMSE (Original Scale): {rmse:,.0f}")
    print(f"  Target RMSE:           < 1,000,000")
    print(f"  Status:                {'✓ PASSED' if rmse < 1_000_000 else '✗ NEEDS PHASE 3'}")
    
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return {
        'model': model,
        'rmse': rmse,
        'y_pred': y_pred,
        'feature_importance': importance,
    }


# =============================================================================
# PHASE 3: AGGRESSIVE TUNING
# =============================================================================
def phase3_optuna_tuning(X_train: pd.DataFrame, y_train: np.ndarray,
                         X_val: pd.DataFrame, y_val_original: np.ndarray,
                         n_trials: int = 50) -> Dict[str, Any]:
    """
    Phase 3: Optuna hyperparameter optimization
    """
    import optuna
    from lightgbm import LGBMRegressor
    import lightgbm as lgb
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    print("\n" + "=" * 70)
    print("PHASE 3.1: OPTUNA HYPERPARAMETER TUNING")
    print("=" * 70)
    print(f"  Running {n_trials} trials...")
    
    def objective(trial):
        params = {
            'n_estimators': 1000,
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 100),
            'min_child_samples': trial.suggest_int('min_child_samples', 20, 300),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'max_depth': trial.suggest_int('max_depth', 5, 15),
            'random_state': CONFIG['seed'],
            'n_jobs': -1,
            'verbose': -1,
        }
        
        model = LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, np.log1p(y_val_original))],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        
        y_pred_log = model.predict(X_val)
        y_pred = np.expm1(y_pred_log)
        rmse = np.sqrt(mean_squared_error(y_val_original, y_pred))
        
        return rmse
    
    study = optuna.create_study(direction='minimize', 
                                 sampler=optuna.samplers.TPESampler(seed=CONFIG['seed']))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    print(f"\n  Best RMSE: {study.best_value:,.0f}")
    print(f"  Best Parameters:")
    for k, v in study.best_params.items():
        print(f"    - {k}: {v}")
    
    return {
        'study': study,
        'best_params': study.best_params,
        'best_rmse': study.best_value,
    }


def phase3_train_ensemble(X_train: pd.DataFrame, y_train: np.ndarray,
                          X_val: pd.DataFrame, y_val_original: np.ndarray,
                          lgbm_params: Dict) -> Dict[str, Any]:
    """
    Phase 3.2: Train LGBM + XGBoost Ensemble
    """
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    import lightgbm as lgb
    
    print("\n" + "=" * 70)
    print("PHASE 3.2: ENSEMBLE (LGBM + XGBoost)")
    print("=" * 70)
    
    # Train optimized LightGBM
    lgbm_model = LGBMRegressor(
        n_estimators=1000,
        **lgbm_params,
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_model.fit(
        X_train, y_train,
        eval_set=[(X_val, np.log1p(y_val_original))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    
    # Train XGBoost with similar settings
    xgb_model = XGBRegressor(
        n_estimators=1000,
        learning_rate=lgbm_params.get('learning_rate', 0.03),
        max_depth=lgbm_params.get('max_depth', 8),
        min_child_weight=lgbm_params.get('min_child_samples', 50),
        subsample=lgbm_params.get('subsample', 0.8),
        colsample_bytree=lgbm_params.get('colsample_bytree', 0.8),
        reg_alpha=lgbm_params.get('reg_alpha', 0.5),
        reg_lambda=lgbm_params.get('reg_lambda', 0.5),
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbosity=0,
        early_stopping_rounds=50,
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, np.log1p(y_val_original))],
        verbose=False,
    )
    
    # Individual predictions
    lgbm_pred = np.expm1(lgbm_model.predict(X_val))
    xgb_pred = np.expm1(xgb_model.predict(X_val))
    
    # Ensemble
    ensemble_pred = 0.5 * lgbm_pred + 0.5 * xgb_pred
    
    # Calculate RMSEs
    lgbm_rmse = np.sqrt(mean_squared_error(y_val_original, lgbm_pred))
    xgb_rmse = np.sqrt(mean_squared_error(y_val_original, xgb_pred))
    ensemble_rmse = np.sqrt(mean_squared_error(y_val_original, ensemble_pred))
    
    print(f"\n  PHASE 3 ENSEMBLE RESULTS:")
    print(f"  " + "-" * 40)
    print(f"  LGBM RMSE:     {lgbm_rmse:>12,.0f}")
    print(f"  XGBoost RMSE:  {xgb_rmse:>12,.0f}")
    print(f"  Ensemble RMSE: {ensemble_rmse:>12,.0f}")
    print(f"  " + "-" * 40)
    print(f"  Target RMSE:   < 1,000,000")
    print(f"  Status:        {'✓ PASSED' if ensemble_rmse < 1_000_000 else '✗ NEEDS DIAGNOSTICS'}")
    
    return {
        'lgbm_model': lgbm_model,
        'xgb_model': xgb_model,
        'lgbm_rmse': lgbm_rmse,
        'xgb_rmse': xgb_rmse,
        'ensemble_rmse': ensemble_rmse,
        'ensemble_pred': ensemble_pred,
    }


# =============================================================================
# DIAGNOSTIC REPORT
# =============================================================================
def generate_error_analysis(y_true: np.ndarray, y_pred: np.ndarray,
                            X_val: pd.DataFrame, df_original: pd.DataFrame) -> None:
    """
    Generate Error Analysis Report for Top 10 worst predictions
    """
    print("\n" + "=" * 70)
    print("DIAGNOSTIC REPORT: ERROR ANALYSIS")
    print("=" * 70)
    
    errors = pd.DataFrame({
        'Actual': y_true,
        'Predicted': y_pred,
        'Absolute_Error': np.abs(y_true - y_pred),
        'Pct_Error': np.abs(y_true - y_pred) / (np.abs(y_true) + 1) * 100,
    })
    
    # Add original features
    errors = pd.concat([errors.reset_index(drop=True), 
                        X_val.reset_index(drop=True)], axis=1)
    
    # Sort by absolute error
    errors = errors.sort_values('Absolute_Error', ascending=False)
    
    print("\n  TOP 10 ROWS WITH HIGHEST ABSOLUTE ERROR:")
    print("  " + "-" * 70)
    
    top10 = errors.head(10)
    for idx, row in top10.iterrows():
        print(f"\n  Row {idx}:")
        print(f"    Actual:     {row['Actual']:>15,.0f}")
        print(f"    Predicted:  {row['Predicted']:>15,.0f}")
        print(f"    Error:      {row['Absolute_Error']:>15,.0f} ({row['Pct_Error']:.1f}%)")
    
    # Pattern Analysis
    print("\n\n  PATTERN ANALYSIS:")
    print("  " + "-" * 70)
    
    # Check if they're high-value customers
    median_actual = np.median(y_true)
    high_value_in_top10 = (top10['Actual'] > median_actual).sum()
    print(f"  - High-value customers (above median): {high_value_in_top10}/10")
    
    # Check balance patterns
    if 'Avg_CurrentAccount_Balance' in top10.columns:
        avg_balance = top10['Avg_CurrentAccount_Balance'].mean()
        overall_avg = X_val['Avg_CurrentAccount_Balance'].mean()
        print(f"  - Avg CurrentAccount Balance (Top10): {avg_balance:,.0f}")
        print(f"  - Avg CurrentAccount Balance (All):   {overall_avg:,.0f}")
        print(f"  - Ratio: {avg_balance/overall_avg:.2f}x")
    
    # Check zero balances
    if 'Avg_CurrentAccount_Balance' in top10.columns:
        zero_balance = (top10['Avg_CurrentAccount_Balance'] == 0).sum()
        print(f"  - Zero-balance accounts in Top10: {zero_balance}/10")
    
    # Cluster distribution
    if 'Cluster_ID' in top10.columns:
        cluster_dist = top10['Cluster_ID'].value_counts()
        print(f"\n  Cluster Distribution in Top10 Errors:")
        for cluster, count in cluster_dist.items():
            print(f"    - Cluster {cluster}: {count} rows")
    
    # Summary
    print("\n\n  CONCLUSION:")
    print("  " + "-" * 70)
    if high_value_in_top10 >= 7:
        print("  → Model struggles with HIGH-VALUE customers (VIP segment)")
        print("  → Recommendation: Stratified sampling or separate model for VIPs")
    elif zero_balance > 3:
        print("  → Model struggles with ZERO-BALANCE accounts")
        print("  → Recommendation: Create separate feature for zero-balance flag")
    else:
        print("  → No clear pattern detected")
        print("  → Recommendation: More domain-specific feature engineering")


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def run_rmse_roadmap():
    """
    Execute the complete RMSE Reduction Roadmap
    """
    print("=" * 70)
    print("RMSE REDUCTION ROADMAP")
    print("Senior Data Scientist Approach")
    print("=" * 70)
    print(f"Target: RMSE < 1,000,000")
    print(f"Current Status: RMSE ~1.28M")
    
    # Create output directory
    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\n[0] Loading Data...")
    data_path = PROJECT_ROOT / 'data' / 'raw' / 'train.csv'
    df = pd.read_csv(data_path)
    print(f"    Loaded {len(df):,} rows × {len(df.columns)} columns")
    print(f"    Target Mean: {df[CONFIG['target_col']].mean():,.0f}")
    print(f"    Target Std:  {df[CONFIG['target_col']].std():,.0f}")
    
    # =========================================================================
    # PHASE 1: THE FOUNDATION
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 1: THE FOUNDATION")
    print("=" * 70)
    
    # 1.1 Data Sanity Check
    sanity_results = phase1_data_sanity_check(df)
    
    # Train/Val Split (before any transformation)
    X = df.drop(columns=[CONFIG['target_col'], CONFIG['id_col']], errors='ignore')
    y = df[CONFIG['target_col']].values
    
    X_train, X_val, y_train_orig, y_val_orig = train_test_split(
        X, y, test_size=CONFIG['test_size'], random_state=CONFIG['seed']
    )
    
    print(f"\n  Train/Val Split: {len(X_train):,} / {len(X_val):,}")
    
    # 1.2 & 1.3: Prepare data (cap + log transform)
    print("\n" + "=" * 70)
    print("PHASE 1.2-1.3: TARGET TRANSFORMATION + WINSORIZATION")
    print("=" * 70)
    
    # Create training DataFrame
    train_df = X_train.copy()
    train_df[CONFIG['target_col']] = y_train_orig
    
    # Apply capping and log transform (train only)
    train_df, p99_cap = phase1_prepare_data(train_df, is_train=True)
    
    # Prepare features
    X_train_prep = train_df.drop(columns=[CONFIG['target_col'], f"{CONFIG['target_col']}_log"], errors='ignore')
    y_train_log = train_df[f"{CONFIG['target_col']}_log"].values
    
    # Encode categoricals
    label_encoders = {}
    for col in CONFIG['categorical_cols']:
        if col in X_train_prep.columns:
            le = LabelEncoder()
            X_train_prep[col] = le.fit_transform(X_train_prep[col].astype(str).fillna('MISSING'))
            label_encoders[col] = le
    
    # Apply same to validation
    X_val_prep = X_val.copy()
    for col, le in label_encoders.items():
        if col in X_val_prep.columns:
            X_val_prep[col] = X_val_prep[col].astype(str).fillna('MISSING')
            # Handle unseen labels
            known_labels = set(le.classes_)
            X_val_prep[col] = X_val_prep[col].apply(lambda x: x if x in known_labels else 'MISSING')
            X_val_prep[col] = le.transform(X_val_prep[col])
    
    # Handle NaN
    X_train_prep = X_train_prep.fillna(0)
    X_val_prep = X_val_prep.fillna(0)
    
    # 1.4: Baseline LightGBM
    phase1_results = phase1_baseline_lgbm(X_train_prep, y_train_log, X_val_prep, y_val_orig)
    
    # =========================================================================
    # PHASE 2: FEATURE ENGINEERING (if RMSE > 1M)
    # =========================================================================
    if phase1_results['rmse'] >= 1_000_000:
        print("\n" + "=" * 70)
        print("PHASE 2: FEATURE ENGINEERING")
        print("=" * 70)
        
        # Get top features from Phase 1
        top_features = phase1_results['feature_importance'].head(5)['feature'].tolist()
        print(f"\n  Top Features from Phase 1: {top_features[:3]}")
        
        # Add ratio features and clustering
        X_train_fe, kmeans = phase2_create_features(X_train_prep.copy(), fit_kmeans=True)
        X_val_fe, _ = phase2_create_features(X_val_prep.copy(), kmeans_model=kmeans, fit_kmeans=False)
        
        # Add interaction terms
        X_train_fe = phase2_add_interactions(X_train_fe, top_features)
        X_val_fe = phase2_add_interactions(X_val_fe, top_features)
        
        print(f"  Features after engineering: {X_train_fe.shape[1]}")
        
        # Handle NaN/Inf
        X_train_fe = X_train_fe.replace([np.inf, -np.inf], np.nan).fillna(0)
        X_val_fe = X_val_fe.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Retrain
        phase2_results = phase2_train_lgbm(X_train_fe, y_train_log, X_val_fe, y_val_orig)
    else:
        print("\n  ✓ Phase 1 achieved target. Skipping Phase 2.")
        phase2_results = phase1_results
        X_train_fe = X_train_prep
        X_val_fe = X_val_prep
    
    # =========================================================================
    # PHASE 3: AGGRESSIVE TUNING (if RMSE > 1M)
    # =========================================================================
    if phase2_results['rmse'] >= 1_000_000:
        # 3.1: Optuna
        optuna_results = phase3_optuna_tuning(X_train_fe, y_train_log, X_val_fe, y_val_orig, n_trials=50)
        
        # 3.2: Ensemble
        ensemble_results = phase3_train_ensemble(
            X_train_fe, y_train_log, X_val_fe, y_val_orig,
            optuna_results['best_params']
        )
        
        final_rmse = ensemble_results['ensemble_rmse']
        final_pred = ensemble_results['ensemble_pred']
    else:
        print("\n  ✓ Phase 2 achieved target. Skipping Phase 3.")
        final_rmse = phase2_results['rmse']
        final_pred = phase2_results['y_pred']
    
    # =========================================================================
    # DIAGNOSTIC REPORT (if RMSE still > 1M)
    # =========================================================================
    if final_rmse >= 1_000_000:
        generate_error_analysis(y_val_orig, final_pred, X_val_fe, df)
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"\n  Phase 1 Baseline RMSE:  {phase1_results['rmse']:>12,.0f}")
    if 'rmse' in phase2_results:
        print(f"  Phase 2 FE RMSE:        {phase2_results['rmse']:>12,.0f}")
    if 'ensemble_rmse' in locals().get('ensemble_results', {}):
        print(f"  Phase 3 Ensemble RMSE:  {ensemble_results['ensemble_rmse']:>12,.0f}")
    print(f"  " + "-" * 40)
    print(f"  Final RMSE:             {final_rmse:>12,.0f}")
    print(f"  Target:                 < 1,000,000")
    print(f"  Status:                 {'✓ SUCCESS!' if final_rmse < 1_000_000 else '✗ NEEDS MORE WORK'}")
    
    return {
        'phase1_rmse': phase1_results['rmse'],
        'phase2_rmse': phase2_results.get('rmse'),
        'final_rmse': final_rmse,
    }


if __name__ == '__main__':
    results = run_rmse_roadmap()
