"""
Tests for model training.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.train import get_model, Trainer


class TestGetModel:
    """Tests for get_model function."""
    
    def test_get_ridge(self):
        """Test getting Ridge model."""
        model = get_model('ridge')
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_get_xgboost(self):
        """Test getting XGBoost model."""
        try:
            model = get_model('xgboost')
            assert model is not None
        except ImportError:
            pytest.skip("XGBoost not installed")
    
    def test_get_lightgbm(self):
        """Test getting LightGBM model."""
        try:
            model = get_model('lightgbm')
            assert model is not None
        except ImportError:
            pytest.skip("LightGBM not installed")
    
    def test_unknown_model(self):
        """Test error for unknown model type."""
        with pytest.raises(ValueError):
            get_model('unknown_model')
    
    def test_custom_params(self):
        """Test model with custom parameters."""
        model = get_model('ridge', params={'alpha': 0.5})
        assert model.alpha == 0.5


class TestTrainer:
    """Tests for Trainer class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randn(100)
        return X, y
    
    def test_train_ridge(self, sample_data, tmp_path):
        """Test training Ridge model."""
        X, y = sample_data
        
        # Create minimal config
        config_path = tmp_path / "model.yaml"
        config_path.write_text("""
model_type: ridge
seed: 42
models:
  ridge:
    alpha: 1.0
""")
        
        trainer = Trainer(config_path=str(config_path), model_type='ridge')
        model = trainer.train(X, y)
        
        assert model is not None
        predictions = model.predict(X)
        assert len(predictions) == len(y)
    
    def test_save_load(self, sample_data, tmp_path):
        """Test saving and loading trainer."""
        X, y = sample_data
        
        config_path = tmp_path / "model.yaml"
        config_path.write_text("""
model_type: ridge
seed: 42
models:
  ridge:
    alpha: 1.0
""")
        
        # Train and save
        trainer = Trainer(config_path=str(config_path), model_type='ridge')
        trainer.train(X, y)
        
        model_path = tmp_path / "model.pkl"
        trainer.save(str(model_path))
        
        assert model_path.exists()
        
        # Load and predict
        loaded_trainer = Trainer.load(str(model_path))
        predictions = loaded_trainer.model.predict(X)
        
        assert len(predictions) == len(y)
