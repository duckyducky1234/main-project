"""
Cross-validation module.

Implements K-Fold cross-validation with OOF predictions.
"""

from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from src.data.io import load_yaml
from src.evaluation.metrics import evaluate, rmse
from src.models.train import get_model
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


@dataclass
class CVResult:
    """Cross-validation results."""
    oof_predictions: np.ndarray
    fold_scores: List[float]
    mean_score: float
    std_score: float
    fold_models: List[Any] = field(default_factory=list)
    feature_importance: Optional[pd.DataFrame] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'mean_score': self.mean_score,
            'std_score': self.std_score,
            'fold_scores': self.fold_scores,
        }


class KFoldCV:
    """
    K-Fold Cross-Validation with OOF predictions.
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42,
        stratified: bool = False,
    ):
        """
        Initialize CV.
        
        Args:
            n_splits: Number of folds
            shuffle: Shuffle data before splitting
            random_state: Random seed
            stratified: Use stratified splitting (for classification)
        """
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.stratified = stratified
        
        set_seed(random_state)
    
    def _get_splitter(self, y: np.ndarray) -> KFold:
        """Get appropriate splitter."""
        if self.stratified:
            return StratifiedKFold(
                n_splits=self.n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state,
            )
        return KFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state,
        )
    
    def run(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        model_type: str = "xgboost",
        model_params: Optional[Dict[str, Any]] = None,
        eval_metric: str = "rmse",
        early_stopping_rounds: Optional[int] = 50,
        store_models: bool = True,
        verbose: bool = True,
    ) -> CVResult:
        """
        Run cross-validation.
        
        Args:
            X: Features
            y: Target
            model_type: Model type
            model_params: Model parameters
            eval_metric: Evaluation metric
            early_stopping_rounds: Early stopping rounds
            store_models: Store trained models
            verbose: Print progress
            
        Returns:
            CVResult with OOF predictions and scores
        """
        logger.info(f"Starting {self.n_splits}-fold CV with {model_type}")
        
        X = np.array(X) if isinstance(X, pd.DataFrame) else X
        y = np.array(y) if isinstance(y, pd.Series) else y
        
        oof_predictions = np.zeros(len(y))
        fold_scores = []
        fold_models = []
        feature_importances = []
        
        splitter = self._get_splitter(y)
        
        for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y)):
            if verbose:
                logger.info(f"Fold {fold + 1}/{self.n_splits}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Create model
            model = get_model(model_type, model_params, self.random_state + fold)
            
            # Train with early stopping
            fit_params = {}
            
            if model_type == 'xgboost':
                fit_params['eval_set'] = [(X_val, y_val)]
                if early_stopping_rounds:
                    fit_params['early_stopping_rounds'] = early_stopping_rounds
                fit_params['verbose'] = False
            
            elif model_type == 'lightgbm':
                fit_params['eval_set'] = [(X_val, y_val)]
                if early_stopping_rounds:
                    import lightgbm as lgb
                    fit_params['callbacks'] = [lgb.early_stopping(early_stopping_rounds)]
            
            elif model_type == 'catboost':
                fit_params['eval_set'] = (X_val, y_val)
                if early_stopping_rounds:
                    fit_params['early_stopping_rounds'] = early_stopping_rounds
            
            model.fit(X_train, y_train, **fit_params)
            
            # Predict
            val_preds = model.predict(X_val)
            oof_predictions[val_idx] = val_preds
            
            # Score
            fold_score = rmse(y_val, val_preds)
            fold_scores.append(fold_score)
            
            if verbose:
                logger.info(f"  Fold {fold + 1} RMSE: {fold_score:.4f}")
            
            # Store model
            if store_models:
                fold_models.append(model)
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                feature_importances.append(model.feature_importances_)
        
        # Aggregate results
        mean_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        
        logger.info(f"CV Complete: RMSE = {mean_score:.4f} ± {std_score:.4f}")
        
        # Aggregate feature importance
        importance_df = None
        if feature_importances:
            importance_df = pd.DataFrame({
                'importance': np.mean(feature_importances, axis=0),
                'std': np.std(feature_importances, axis=0),
            })
        
        return CVResult(
            oof_predictions=oof_predictions,
            fold_scores=fold_scores,
            mean_score=mean_score,
            std_score=std_score,
            fold_models=fold_models if store_models else [],
            feature_importance=importance_df,
        )


def cross_validate(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    model_type: str = "xgboost",
    config_path: str = "configs/cv.yaml",
    **kwargs,
) -> CVResult:
    """
    Run cross-validation with configuration.
    
    Args:
        X: Features
        y: Target
        model_type: Model type
        config_path: Path to CV config
        **kwargs: Additional arguments
        
    Returns:
        CVResult
    """
    config = load_yaml(config_path)
    
    cv = KFoldCV(
        n_splits=config.get('n_splits', 5),
        shuffle=config.get('shuffle', True),
        random_state=config.get('random_state', 42),
        stratified=config.get('stratified', False),
    )
    
    model_params = kwargs.pop('model_params', None)
    if model_params is None:
        model_config = load_yaml("configs/model.yaml")
        model_params = model_config.get('models', {}).get(model_type, {})
    
    return cv.run(
        X, y,
        model_type=model_type,
        model_params=model_params,
        early_stopping_rounds=config.get('early_stopping_rounds', 50),
        **kwargs,
    )
