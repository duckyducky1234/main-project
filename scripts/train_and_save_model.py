#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train and Save Model for Docker Inference
==========================================
This script trains the best model (Multi-Segment Strategy) and saves:
- model.joblib: Main ensemble model
- segment_models.joblib: Segment-specific models
- label_encoders.joblib: Fitted label encoders

Run this script before building Docker image.
"""

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error

warnings.filterwarnings('ignore')

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DOCKER_DIR = PROJECT_ROOT / 'docker'
SAVED_MODELS_DIR = DOCKER_DIR / 'saved_models'
DATA_PATH = PROJECT_ROOT / 'data' / 'raw' / 'train.csv'

sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.seed import set_seed

CONFIG = {
    'seed': 42,
    'test_size': 0.2,
    'target_col': 'Avg_Trans_Amount',
    'id_col': 'Customer_number',
    'categorical_cols': ['Client_gender', 'Staff', 'SMS', 'Verify_method', 'EB_register_channel', 'Churn'],
}

set_seed(CONFIG['seed'])

# Balance columns for feature engineering
BALANCE_COLS = [
    'Avg_CurrentAccount_Balance', 'Max_CurrentAccount_Balance', 'Min_CurrentAccount_Balance',
    'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance', 'Min_TermDeposit_Balance',
    'Avg_Loan_Balance', 'Max_Loan_Balance', 'Min_Loan_Balance',
]


def create_features(df: pd.DataFrame, label_encoders: Dict = None, 
                    fit: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Create features with emphasis on balance columns."""
    df = df.copy()
    
    if label_encoders is None:
        label_encoders = {}
    
    # Log transforms on balance
    for col in BALANCE_COLS:
        if col in df.columns:
            df[f'{col}_log'] = np.sign(df[col]) * np.log1p(np.abs(df[col]))
    
    # Interaction features
    if 'Avg_CurrentAccount_Balance' in df.columns:
        df['Total_Balance'] = (
            df['Avg_CurrentAccount_Balance'].fillna(0) + 
            df['Avg_TermDeposit_Balance'].fillna(0) +
            df['Avg_Loan_Balance'].fillna(0)
        )
        df['Total_Balance_log'] = np.sign(df['Total_Balance']) * np.log1p(np.abs(df['Total_Balance']))
        
        df['Deposit_to_Loan'] = df['Avg_CurrentAccount_Balance'] / (df['Avg_Loan_Balance'].abs() + 1)
        df['Term_to_Current'] = df['Avg_TermDeposit_Balance'] / (df['Avg_CurrentAccount_Balance'].abs() + 1)
        
        df['CurrentAccount_Range'] = df['Max_CurrentAccount_Balance'] - df['Min_CurrentAccount_Balance']
        df['TermDeposit_Range'] = df['Max_TermDeposit_Balance'] - df['Min_TermDeposit_Balance']
    
    # Transaction features
    if 'Avg_Trans_no_month' in df.columns:
        df['Trans_x_Tenure'] = df['Avg_Trans_no_month'] * df['Tenure']
        df['Trans_per_Tenure'] = df['Avg_Trans_no_month'] / (df['Tenure'] + 1)
    
    # Diversity
    df['Total_Accounts'] = df['No_CurrentAccount'] + df['No_TermDeposit'] + df['No_Loan']
    df['Total_Cards'] = df['No_CC'] + df['No_DC']
    
    # Encode categoricals
    for col in CONFIG['categorical_cols']:
        if col in df.columns:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str).fillna('MISSING'))
                label_encoders[col] = le
            else:
                le = label_encoders.get(col)
                if le:
                    df[col] = df[col].astype(str).fillna('MISSING')
                    known = set(le.classes_)
                    df[col] = df[col].apply(lambda x: x if x in known else 'MISSING')
                    df[col] = le.transform(df[col])
    
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df, label_encoders


def find_optimal_weights(preds_list, y_true, n_iter=5000):
    """Find optimal ensemble weights via random search."""
    best_rmse = float('inf')
    best_weights = None
    
    for _ in range(n_iter):
        weights = np.random.dirichlet(np.ones(len(preds_list)))
        blend = sum(w * p for w, p in zip(weights, preds_list))
        rmse = np.sqrt(mean_squared_error(y_true, blend))
        if rmse < best_rmse:
            best_rmse = rmse
            best_weights = weights.tolist()
    
    return best_weights, best_rmse


def train_and_save():
    """Train models and save to docker/saved_models/"""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    from catboost import CatBoostRegressor
    import lightgbm as lgb
    
    print("=" * 70)
    print("TRAINING AND SAVING MODELS FOR DOCKER")
    print("=" * 70)
    
    # Create output directory
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\n[1] Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"    Loaded {len(df):,} rows")
    
    # Prepare features
    X = df.drop(columns=[CONFIG['target_col'], CONFIG['id_col']], errors='ignore')
    y = df[CONFIG['target_col']].values
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=CONFIG['test_size'], random_state=CONFIG['seed']
    )
    print(f"    Train: {len(X_train):,}, Val: {len(X_val):,}")
    
    # Create features
    print("\n[2] Feature engineering...")
    X_train_fe, label_encoders = create_features(X_train.copy(), fit=True)
    X_val_fe, _ = create_features(X_val.copy(), label_encoders=label_encoders, fit=False)
    print(f"    Features: {X_train_fe.shape[1]}")
    
    # Save label encoders
    encoder_path = SAVED_MODELS_DIR / 'label_encoders.joblib'
    joblib.dump(label_encoders, encoder_path)
    print(f"    Saved: {encoder_path}")
    
    # Define segments
    p50 = np.percentile(y_train, 50)
    p85 = np.percentile(y_train, 85)
    
    segments = {
        'low': y_train <= p50,
        'mid': (y_train > p50) & (y_train <= p85),
        'high': y_train > p85,
    }
    
    # Log transform target
    y_train_log = np.log1p(y_train)
    
    # Train main models
    print("\n[3] Training main models...")
    
    main_models = {}
    main_preds = {}
    
    # LGBM
    lgbm = LGBMRegressor(
        n_estimators=2500,
        learning_rate=0.015,
        max_depth=12,
        num_leaves=100,
        min_child_samples=25,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.8,
        reg_lambda=0.8,
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_train_fe, y_train_log,
        eval_set=[(X_val_fe, np.log1p(y_val))],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    main_models['lgbm'] = lgbm
    main_preds['lgbm'] = np.clip(np.expm1(lgbm.predict(X_val_fe)), 0, 1e12)
    print(f"    LGBM RMSE: {np.sqrt(mean_squared_error(y_val, main_preds['lgbm'])):,.0f}")
    
    # XGBoost
    xgb = XGBRegressor(
        n_estimators=2500,
        learning_rate=0.015,
        max_depth=12,
        min_child_weight=25,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.8,
        reg_lambda=0.8,
        random_state=CONFIG['seed'],
        n_jobs=-1,
        verbosity=0,
        early_stopping_rounds=100,
    )
    xgb.fit(X_train_fe, y_train_log, eval_set=[(X_val_fe, np.log1p(y_val))], verbose=False)
    main_models['xgb'] = xgb
    main_preds['xgb'] = np.clip(np.expm1(xgb.predict(X_val_fe)), 0, 1e12)
    print(f"    XGB RMSE:  {np.sqrt(mean_squared_error(y_val, main_preds['xgb'])):,.0f}")
    
    # CatBoost
    cat = CatBoostRegressor(
        iterations=2500,
        learning_rate=0.015,
        depth=12,
        l2_leaf_reg=0.8,
        min_data_in_leaf=25,
        random_seed=CONFIG['seed'],
        verbose=False,
        early_stopping_rounds=100,
    )
    cat.fit(X_train_fe, y_train_log, eval_set=(X_val_fe, np.log1p(y_val)), verbose=False)
    main_models['cat'] = cat
    main_preds['cat'] = np.clip(np.expm1(cat.predict(X_val_fe)), 0, 1e12)
    print(f"    CAT RMSE:  {np.sqrt(mean_squared_error(y_val, main_preds['cat'])):,.0f}")
    
    # Find optimal weights
    print("\n[4] Finding optimal ensemble weights...")
    preds_list = [main_preds['lgbm'], main_preds['xgb'], main_preds['cat']]
    weights, ensemble_rmse = find_optimal_weights(preds_list, y_val)
    print(f"    Weights: LGBM={weights[0]:.3f}, XGB={weights[1]:.3f}, CAT={weights[2]:.3f}")
    print(f"    Ensemble RMSE: {ensemble_rmse:,.0f}")
    
    # Train segment models
    print("\n[5] Training segment models...")
    segment_models = {}
    
    for name, train_mask in segments.items():
        if train_mask.sum() < 100:
            continue
        
        seg_model = LGBMRegressor(
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=8,
            num_leaves=60,
            min_child_samples=15,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=CONFIG['seed'],
            n_jobs=-1,
            verbose=-1,
        )
        seg_model.fit(X_train_fe[train_mask], np.log1p(y_train[train_mask]))
        segment_models[name] = seg_model
        print(f"    {name.upper()} model trained")
    
    # Save everything
    print("\n[6] Saving models...")
    
    # Save main models
    model_data = {
        'main_models': main_models,
        'weights': weights,
        'segment_models': segment_models,
        'segment_thresholds': {'p50': p50, 'p85': p85},
        'feature_columns': list(X_train_fe.columns),
    }
    
    model_path = SAVED_MODELS_DIR / 'model.joblib'
    joblib.dump(model_data, model_path)
    print(f"    Saved: {model_path}")
    
    # Validate by loading and predicting
    print("\n[7] Validating saved model...")
    loaded = joblib.load(model_path)
    
    # Predict with loaded model
    lgbm_pred = np.expm1(loaded['main_models']['lgbm'].predict(X_val_fe))
    xgb_pred = np.expm1(loaded['main_models']['xgb'].predict(X_val_fe))
    cat_pred = np.expm1(loaded['main_models']['cat'].predict(X_val_fe))
    
    w = loaded['weights']
    base_ensemble = w[0] * lgbm_pred + w[1] * xgb_pred + w[2] * cat_pred
    base_ensemble = np.clip(base_ensemble, 0, 1e12)
    
    # Apply segment blending
    p50 = loaded['segment_thresholds']['p50']
    p85 = loaded['segment_thresholds']['p85']
    
    final_pred = base_ensemble.copy()
    
    for name, seg_model in loaded['segment_models'].items():
        seg_pred = np.expm1(seg_model.predict(X_val_fe))
        seg_pred = np.clip(seg_pred, 0, 1e12)
        
        if name == 'low':
            mask = base_ensemble <= p50
        elif name == 'mid':
            mask = (base_ensemble > p50) & (base_ensemble <= p85)
        else:  # high
            mask = base_ensemble > p85
        
        final_pred[mask] = 0.6 * base_ensemble[mask] + 0.4 * seg_pred[mask]
    
    final_rmse = np.sqrt(mean_squared_error(y_val, final_pred))
    print(f"    Validation RMSE: {final_rmse:,.0f}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nSaved files in {SAVED_MODELS_DIR}:")
    for f in SAVED_MODELS_DIR.iterdir():
        size = f.stat().st_size / 1024 / 1024
        print(f"  - {f.name} ({size:.2f} MB)")
    
    return final_rmse


if __name__ == '__main__':
    train_and_save()
