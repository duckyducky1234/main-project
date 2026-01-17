"""
Tests for feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.features.transforms import (
    signed_log1p,
    inverse_signed_log1p,
    SignedLog1pTransformer,
    WinsorizeTransformer,
    FrequencyEncoder,
)


class TestSignedLog1p:
    """Tests for signed_log1p transformation."""
    
    def test_positive_values(self):
        """Test transformation of positive values."""
        x = np.array([1, 10, 100, 1000])
        result = signed_log1p(x)
        
        assert all(result > 0)
        assert np.allclose(result, np.log1p(x))
    
    def test_negative_values(self):
        """Test transformation of negative values."""
        x = np.array([-1, -10, -100])
        result = signed_log1p(x)
        
        assert all(result < 0)
        assert np.allclose(result, -np.log1p(np.abs(x)))
    
    def test_zero(self):
        """Test transformation of zero."""
        result = signed_log1p(0)
        assert result == 0
    
    def test_inverse(self):
        """Test that inverse_signed_log1p is correct inverse."""
        x = np.array([-100, -10, 0, 10, 100])
        transformed = signed_log1p(x)
        recovered = inverse_signed_log1p(transformed)
        
        assert np.allclose(x, recovered)
    
    def test_pandas_series(self):
        """Test with pandas Series."""
        s = pd.Series([1, -1, 10, -10])
        result = signed_log1p(s)
        
        assert isinstance(result, pd.Series)
        assert len(result) == 4


class TestSignedLog1pTransformer:
    """Tests for SignedLog1pTransformer."""
    
    def test_fit_transform(self):
        """Test fit and transform."""
        df = pd.DataFrame({
            'a': [1, 10, 100],
            'b': [-1, -10, -100],
            'c': ['x', 'y', 'z'],  # Non-numeric, should be ignored
        })
        
        transformer = SignedLog1pTransformer()
        result = transformer.fit_transform(df)
        
        assert 'a' in result.columns
        assert 'b' in result.columns
        assert result['a'].iloc[0] == signed_log1p(1)
    
    def test_specific_columns(self):
        """Test with specific columns."""
        df = pd.DataFrame({
            'a': [1, 10, 100],
            'b': [1, 2, 3],
        })
        
        transformer = SignedLog1pTransformer(columns=['a'])
        transformer.fit(df)
        result = transformer.transform(df)
        
        # 'a' should be transformed
        assert result['a'].iloc[2] == signed_log1p(100)
        # 'b' should be unchanged
        assert result['b'].iloc[0] == 1


class TestWinsorizeTransformer:
    """Tests for WinsorizeTransformer."""
    
    def test_winsorize(self):
        """Test winsorization."""
        df = pd.DataFrame({
            'a': [1, 2, 3, 4, 5, 100],  # 100 is outlier
        })
        
        transformer = WinsorizeTransformer(lower=0.0, upper=0.9)
        result = transformer.fit_transform(df)
        
        # The max should be clipped
        assert result['a'].max() < 100


class TestFrequencyEncoder:
    """Tests for FrequencyEncoder."""
    
    def test_encode(self):
        """Test frequency encoding."""
        df = pd.DataFrame({
            'cat': ['a', 'a', 'a', 'b', 'c'],
        })
        
        encoder = FrequencyEncoder()
        result = encoder.fit_transform(df)
        
        # 'a' appears 3/5 = 0.6 times
        assert result['cat'].iloc[0] == pytest.approx(0.6)
    
    def test_unseen_category(self):
        """Test handling of unseen categories."""
        train = pd.DataFrame({'cat': ['a', 'b']})
        test = pd.DataFrame({'cat': ['a', 'c']})  # 'c' is unseen
        
        encoder = FrequencyEncoder()
        encoder.fit(train)
        result = encoder.transform(test)
        
        # Unseen category should be 0
        assert result['cat'].iloc[1] == 0
