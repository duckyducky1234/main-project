"""
Tests for evaluation metrics.
"""

import pytest
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.evaluation.metrics import rmse, mae, r2, mape, evaluate


class TestRMSE:
    """Tests for RMSE metric."""
    
    def test_perfect_prediction(self):
        """Test RMSE is 0 for perfect predictions."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])
        
        assert rmse(y_true, y_pred) == 0.0
    
    def test_known_value(self):
        """Test RMSE with known value."""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([2, 3, 4])  # All predictions off by 1
        
        assert rmse(y_true, y_pred) == pytest.approx(1.0)
    
    def test_positive(self):
        """Test RMSE is always positive."""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([10, 20, 30])
        
        assert rmse(y_true, y_pred) > 0


class TestMAE:
    """Tests for MAE metric."""
    
    def test_perfect_prediction(self):
        """Test MAE is 0 for perfect predictions."""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1, 2, 3])
        
        assert mae(y_true, y_pred) == 0.0
    
    def test_known_value(self):
        """Test MAE with known value."""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([2, 3, 4])
        
        assert mae(y_true, y_pred) == pytest.approx(1.0)


class TestR2:
    """Tests for R2 metric."""
    
    def test_perfect_prediction(self):
        """Test R2 is 1 for perfect predictions."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])
        
        assert r2(y_true, y_pred) == pytest.approx(1.0)
    
    def test_baseline_prediction(self):
        """Test R2 is 0 for mean prediction."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([3, 3, 3, 3, 3])  # Mean is 3
        
        assert r2(y_true, y_pred) == pytest.approx(0.0)


class TestEvaluate:
    """Tests for evaluate function."""
    
    def test_default_metrics(self):
        """Test evaluation with default metrics."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        
        results = evaluate(y_true, y_pred)
        
        assert 'rmse' in results
        assert 'mae' in results
        assert 'r2' in results
    
    def test_specific_metrics(self):
        """Test evaluation with specific metrics."""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1, 2, 3])
        
        results = evaluate(y_true, y_pred, metrics=['rmse'])
        
        assert 'rmse' in results
        assert 'mae' not in results
    
    def test_inverse_transform(self):
        """Test evaluation with inverse transform."""
        # Simulate log-transformed values
        y_true = np.log1p(np.array([100, 200, 300]))
        y_pred = np.log1p(np.array([100, 200, 300]))
        
        results = evaluate(y_true, y_pred, inverse_transform=True)
        
        assert results['rmse'] == pytest.approx(0.0)
