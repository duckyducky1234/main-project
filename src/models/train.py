"""
Model training module.

Handles training of regression models:
- XGBoost
- LightGBM
- CatBoost
- Ridge
- Ensemble
"""

from typing import Dict, List, Optional, Any, Tuple, Union
from pathlib import Path
import pickle
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, RegressorMixin

from src.data.io import load_yaml
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


def get_model(
    model_type: str,
    params: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> BaseEstimator:
    """
    Get model instance by type.
    
    Args:
        model_type: Model type ('xgboost', 'lightgbm', 'catboost', 'ridge')
        params: Model parameters
        seed: Random seed
        
    Returns:
        Model instance
    """
    params = params or {}
    
    if model_type == 'xgboost':
        from xgboost import XGBRegressor
        default_params = {
            'n_estimators': 1000,
            'learning_rate': 0.05,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'random_state': seed,
            'n_jobs': -1,
        }
        default_params.update(params)
        return XGBRegressor(**default_params)
    
    elif model_type == 'lightgbm':
        from lightgbm import LGBMRegressor
        default_params = {
            'n_estimators': 1000,
            'learning_rate': 0.05,
            'max_depth': -1,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'random_state': seed,
            'n_jobs': -1,
            'verbose': -1,
        }
        default_params.update(params)
        return LGBMRegressor(**default_params)
    
    elif model_type == 'catboost':
        from catboost import CatBoostRegressor
        default_params = {
            'iterations': 1000,
            'learning_rate': 0.05,
            'depth': 6,
            'l2_leaf_reg': 3,
            'random_seed': seed,
            'verbose': False,
        }
        default_params.update(params)
        return CatBoostRegressor(**default_params)
    
    elif model_type == 'ridge':
        default_params = {
            'alpha': 1.0,
        }
        default_params.update(params)
        return Ridge(**default_params)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


class EnsembleRegressor(BaseEstimator, RegressorMixin):
    """
    Ensemble of multiple regressors with weighted averaging.
    """
    
    def __init__(
        self,
        models: Optional[List[Tuple[str, BaseEstimator]]] = None,
        weights: Optional[List[float]] = None,
    ):
        self.models = models or []
        self.weights = weights
        self._fitted_models = []
    
    def fit(self, X, y):
        """Fit all models."""
        self._fitted_models = []
        
        for name, model in self.models:
            logger.info(f"Fitting {name}...")
            model.fit(X, y)
            self._fitted_models.append((name, model))
        
        return self
    
    def predict(self, X) -> np.ndarray:
        """Predict with weighted average."""
        predictions = []
        
        for name, model in self._fitted_models:
            pred = model.predict(X)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        if self.weights is not None:
            weights = np.array(self.weights)
            return np.average(predictions, axis=0, weights=weights)
        else:
            return np.mean(predictions, axis=0)


class Trainer:
    """
    Model trainer with configuration support.
    """
    
    def __init__(
        self,
        config_path: str = "configs/model.yaml",
        model_type: Optional[str] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            config_path: Path to model config
            model_type: Override model type from config
        """
        self.config = load_yaml(config_path)
        self.model_type = model_type or self.config.get('model_type', 'xgboost')
        self.seed = self.config.get('seed', 42)
        
        set_seed(self.seed)
        
        self.model = None
        self._training_info = {}
    
    def train(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        early_stopping_rounds: Optional[int] = None,
    ) -> BaseEstimator:
        """
        Train model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            early_stopping_rounds: Early stopping rounds
            
        Returns:
            Trained model
        """
        logger.info(f"Training {self.model_type} model...")
        
        # Get model params from config
        model_params = self.config.get('models', {}).get(self.model_type, {})
        
        # Create model
        self.model = get_model(self.model_type, model_params, self.seed)
        
        # Train with early stopping if supported
        fit_params = {}
        
        if X_val is not None and y_val is not None:
            if self.model_type == 'xgboost':
                fit_params['eval_set'] = [(X_val, y_val)]
                if early_stopping_rounds:
                    fit_params['early_stopping_rounds'] = early_stopping_rounds
                fit_params['verbose'] = False
            
            elif self.model_type == 'lightgbm':
                fit_params['eval_set'] = [(X_val, y_val)]
                if early_stopping_rounds:
                    fit_params['callbacks'] = [
                        __import__('lightgbm').early_stopping(early_stopping_rounds)
                    ]
            
            elif self.model_type == 'catboost':
                fit_params['eval_set'] = (X_val, y_val)
                if early_stopping_rounds:
                    fit_params['early_stopping_rounds'] = early_stopping_rounds
        
        # Fit model
        start_time = datetime.now()
        self.model.fit(X_train, y_train, **fit_params)
        train_time = (datetime.now() - start_time).total_seconds()
        
        # Store training info
        self._training_info = {
            'model_type': self.model_type,
            'n_samples': len(X_train),
            'n_features': X_train.shape[1],
            'train_time_seconds': train_time,
            'timestamp': datetime.now().isoformat(),
        }
        
        logger.info(f"Training complete in {train_time:.1f}s")
        
        return self.model
    
    def save(self, path: str) -> None:
        """
        Save trained model and metadata.
        
        Args:
            path: Output path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'model_type': self.model_type,
                'config': self.config,
                'training_info': self._training_info,
            }, f)
        
        # Save metadata
        meta_path = path.with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump(self._training_info, f, indent=2)
        
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> "Trainer":
        """Load trained model."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        trainer = cls.__new__(cls)
        trainer.model = data['model']
        trainer.model_type = data['model_type']
        trainer.config = data.get('config', {})
        trainer._training_info = data.get('training_info', {})
        trainer.seed = trainer.config.get('seed', 42)
        
        logger.info(f"Model loaded from {path}")
        return trainer


def train_model(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    model_type: str = "xgboost",
    config_path: str = "configs/model.yaml",
    save_path: Optional[str] = None,
    **kwargs,
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    """
    Train a model with configuration.
    
    Args:
        X_train: Training features
        y_train: Training target
        model_type: Model type
        config_path: Path to config
        save_path: Path to save model
        **kwargs: Additional training arguments
        
    Returns:
        Tuple of (trained model, training info)
    """
    trainer = Trainer(config_path, model_type)
    model = trainer.train(X_train, y_train, **kwargs)
    
    if save_path:
        trainer.save(save_path)
    
    return model, trainer._training_info
