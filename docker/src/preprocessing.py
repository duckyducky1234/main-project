"""
Preprocessing module for Bank Predict inference.
This module handles all data preprocessing and feature engineering.
Must produce EXACTLY the same features as train_production_model.py
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from typing import Dict, Tuple, Optional
import joblib
import os

# Categorical columns to encode (same as training)
CATEGORICAL_COLS = ['Client_gender', 'Staff', 'SMS', 'Verify_method', 'EB_register_channel', 'Churn']

# Balance columns for feature engineering (same as training)
BALANCE_COLS = [
    'Avg_CurrentAccount_Balance', 'Max_CurrentAccount_Balance', 'Min_CurrentAccount_Balance',
    'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance', 'Min_TermDeposit_Balance',
    'Avg_Loan_Balance', 'Max_Loan_Balance', 'Min_Loan_Balance',
]

# Path to saved encoders and model
ENCODER_PATH = os.path.join(os.path.dirname(__file__), "..", "saved_models", "label_encoders.joblib")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "saved_models", "model.joblib")


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features with emphasis on balance columns.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    
    # 1. Log transforms on balance columns (highest correlation with target)
    for col in BALANCE_COLS:
        if col in df.columns:
            df[f'{col}_log'] = np.sign(df[col]) * np.log1p(np.abs(df[col]))
    
    # 2. Interaction features
    if 'Avg_CurrentAccount_Balance' in df.columns:
        # Total balance
        df['Total_Balance'] = (
            df['Avg_CurrentAccount_Balance'].fillna(0) + 
            df['Avg_TermDeposit_Balance'].fillna(0) +
            df['Avg_Loan_Balance'].fillna(0)
        )
        df['Total_Balance_log'] = np.sign(df['Total_Balance']) * np.log1p(np.abs(df['Total_Balance']))
        
        # Ratios
        df['Deposit_to_Loan'] = df['Avg_CurrentAccount_Balance'] / (df['Avg_Loan_Balance'].abs() + 1)
        df['Term_to_Current'] = df['Avg_TermDeposit_Balance'] / (df['Avg_CurrentAccount_Balance'].abs() + 1)
        
        # Ranges (volatility)
        df['CurrentAccount_Range'] = df['Max_CurrentAccount_Balance'] - df['Min_CurrentAccount_Balance']
        df['TermDeposit_Range'] = df['Max_TermDeposit_Balance'] - df['Min_TermDeposit_Balance']
    
    # 3. Transaction features
    if 'Avg_Trans_no_month' in df.columns:
        df['Trans_x_Tenure'] = df['Avg_Trans_no_month'] * df['Tenure']
        df['Trans_per_Tenure'] = df['Avg_Trans_no_month'] / (df['Tenure'] + 1)
    
    # 4. Diversity features
    if 'No_CurrentAccount' in df.columns:
        df['Total_Accounts'] = df['No_CurrentAccount'] + df['No_TermDeposit'] + df['No_Loan']
        df['Total_Cards'] = df['No_CC'] + df['No_DC']
    
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical columns using saved label encoders.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with encoded categoricals
    """
    df = df.copy()
    
    # Load saved encoders
    if os.path.exists(ENCODER_PATH):
        label_encoders = joblib.load(ENCODER_PATH)
    else:
        label_encoders = {}
        print(f"Warning: No saved encoders found at {ENCODER_PATH}")
    
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = label_encoders.get(col)
            if le:
                df[col] = df[col].astype(str).fillna('MISSING')
                known = set(le.classes_)
                df[col] = df[col].apply(lambda x: x if x in known else 'MISSING')
                df[col] = le.transform(df[col])
            else:
                # Fallback: simple numeric encoding
                df[col] = pd.factorize(df[col].astype(str).fillna('MISSING'))[0]
    
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main preprocessing function called by predict.py.
    
    Args:
        df: Raw input DataFrame
        
    Returns:
        Preprocessed DataFrame ready for prediction
    """
    # Drop ID and target columns if present
    cols_to_drop = ['Customer_number', 'Avg_Trans_Amount']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    
    # Create features
    df = create_features(df)
    
    # Encode categoricals
    df = encode_categoricals(df)
    
    # Handle infinities and NaN
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # CRITICAL: Ensure columns match training feature order
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        expected_cols = model.get('feature_columns', None)
        if expected_cols:
            # Add missing columns with 0
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = 0
            # Reorder to match training
            df = df[expected_cols]
    
    return df
