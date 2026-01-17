"""
Model inference module.

Handles model loading and prediction.
"""

from typing import Dict, Optional, Any, Union
from pathlib import Path
import pickle
import os

import numpy as np
import pandas as pd

from src.data.io import load_yaml, load_data, save_data, resolve_path
from src.features.build import FeatureBuilder
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_model(path: str) -> Any:
    """
    Load model from file.
    
    Args:
        path: Path to model file
        
    Returns:
        Loaded model
    """
    path = resolve_path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    # Handle different save formats
    if isinstance(data, dict) and 'model' in data:
        model = data['model']
        logger.info(f"Loaded {data.get('model_type', 'unknown')} model from {path}")
    else:
        model = data
        logger.info(f"Loaded model from {path}")
    
    return model


def predict(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    inverse_transform: bool = False,
) -> np.ndarray:
    """
    Make predictions with model.
    
    Args:
        model: Trained model
        X: Features
        inverse_transform: Apply inverse log1p transform
        
    Returns:
        Predictions
    """
    predictions = model.predict(X)
    
    if inverse_transform:
        predictions = np.expm1(predictions)
        predictions = np.maximum(predictions, 0)  # Ensure non-negative
    
    return predictions


class Predictor:
    """
    Production predictor with full pipeline.
    """
    
    def __init__(
        self,
        model_path: str,
        feature_builder_path: Optional[str] = None,
        config_path: str = "configs/paths.yaml",
    ):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model
            feature_builder_path: Path to fitted feature builder
            config_path: Path to paths config
        """
        self.model = load_model(model_path)
        
        if feature_builder_path:
            self.feature_builder = FeatureBuilder.load(feature_builder_path)
        else:
            self.feature_builder = None
        
        self.config_path = config_path
    
    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict from DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with predictions
        """
        # Apply feature engineering
        if self.feature_builder:
            X = self.feature_builder.transform(df)
        else:
            X = df
        
        # Make predictions
        predictions = predict(self.model, X)
        
        # Build output DataFrame
        result = df[['ID']].copy() if 'ID' in df.columns else pd.DataFrame()
        result['Avg_Trans_Amount'] = predictions
        
        return result
    
    def predict_file(
        self,
        input_path: str,
        output_path: str,
    ) -> None:
        """
        Predict from file and save results.
        
        Args:
            input_path: Path to input CSV
            output_path: Path to output CSV
        """
        logger.info(f"Loading data from {input_path}")
        df = load_data(input_path)
        
        result = self.predict_df(df)
        
        logger.info(f"Saving predictions to {output_path}")
        save_data(result, output_path)


def run_inference(
    input_path: Optional[str] = None,
    output_path: Optional[str] = None,
    model_path: Optional[str] = None,
    config_path: str = "configs/paths.yaml",
) -> pd.DataFrame:
    """
    Run inference pipeline.
    
    Uses environment variables if paths not provided:
    - $INPUT_PATH: Input data path
    - $OUTPUT_PATH: Output path
    - $MODEL_PATH: Model path
    
    Args:
        input_path: Input data path (or use $INPUT_PATH)
        output_path: Output path (or use $OUTPUT_PATH)
        model_path: Model path (or use $MODEL_PATH)
        config_path: Path to paths config
        
    Returns:
        Predictions DataFrame
    """
    # Resolve paths from environment or config
    config = load_yaml(config_path)
    
    input_path = input_path or os.environ.get('INPUT_PATH', config['data']['raw']['test'])
    output_path = output_path or os.environ.get('OUTPUT_PATH', 'outputs/submission.csv')
    model_path = model_path or os.environ.get('MODEL_PATH', config['models']['final'])
    
    logger.info("Starting inference pipeline")
    logger.info(f"  Input: {input_path}")
    logger.info(f"  Output: {output_path}")
    logger.info(f"  Model: {model_path}")
    
    # Load model
    model = load_model(model_path)
    
    # Load data
    df = load_data(input_path)
    logger.info(f"Loaded {len(df):,} samples")
    
    # Check for feature builder
    feature_builder_path = config.get('models', {}).get('feature_builder')
    if feature_builder_path and Path(feature_builder_path).exists():
        feature_builder = FeatureBuilder.load(feature_builder_path)
        X = feature_builder.transform(df)
    else:
        # Use raw data (assume already processed)
        exclude_cols = ['ID', 'Avg_Trans_Amount']
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        X = df[feature_cols]
    
    # Predict
    predictions = predict(model, X)
    
    # Build submission
    result = pd.DataFrame({
        'ID': df['ID'] if 'ID' in df.columns else range(len(df)),
        'Avg_Trans_Amount': predictions,
    })
    
    # Save
    output_path = resolve_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_data(result, output_path)
    
    logger.info(f"Saved {len(result):,} predictions to {output_path}")
    
    return result
