"""
Test fixtures.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path


@pytest.fixture
def sample_data():
    """Create sample training data."""
    np.random.seed(42)
    n_samples = 100
    
    return pd.DataFrame({
        'ID': range(1, n_samples + 1),
        'Cur_Bal_Savings': np.random.uniform(0, 100000, n_samples),
        'Cur_Bal_CA': np.random.uniform(-5000, 50000, n_samples),
        'Cur_Bal_TD': np.random.uniform(0, 200000, n_samples),
        'Cur_Bal_Loan': np.random.uniform(0, 500000, n_samples),
        'Max_Bal_Savings': np.random.uniform(50000, 150000, n_samples),
        'Min_Bal_Savings': np.random.uniform(0, 50000, n_samples),
        'Max_Bal_CA': np.random.uniform(10000, 100000, n_samples),
        'Min_Bal_CA': np.random.uniform(-10000, 10000, n_samples),
        'No_Debits': np.random.randint(0, 100, n_samples),
        'No_Credits': np.random.randint(0, 50, n_samples),
        'ATM_Count': np.random.randint(0, 30, n_samples),
        'POS_Count': np.random.randint(0, 50, n_samples),
        'Avg_Trans_Amount': np.random.uniform(100, 10000, n_samples),
    })


@pytest.fixture
def sample_features(sample_data):
    """Get features from sample data."""
    exclude_cols = ['ID', 'Avg_Trans_Amount']
    return sample_data[[c for c in sample_data.columns if c not in exclude_cols]]


@pytest.fixture
def sample_target(sample_data):
    """Get target from sample data."""
    return sample_data['Avg_Trans_Amount']


@pytest.fixture
def project_root():
    """Get project root path."""
    return Path(__file__).parent.parent.parent
