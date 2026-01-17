"""
Evaluation metrics module.

Implements metrics for regression evaluation.
Primary metric: RMSE
"""

from typing import Dict, Optional, Union, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
)

from src.utils.logging import get_logger

logger = get_logger(__name__)


def rmse(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> float:
    """
    Root Mean Squared Error.
    
    This is the primary competition metric.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        RMSE value
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> float:
    """
    Mean Absolute Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        MAE value
    """
    return float(mean_absolute_error(y_true, y_pred))


def r2(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> float:
    """
    R-squared (Coefficient of Determination).
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        R2 value
    """
    return float(r2_score(y_true, y_pred))


def mape(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    epsilon: float = 1e-10,
) -> float:
    """
    Mean Absolute Percentage Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        MAPE value (as percentage)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Avoid division by zero
    mask = np.abs(y_true) > epsilon
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def smape(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> float:
    """
    Symmetric Mean Absolute Percentage Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        SMAPE value (as percentage)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denominator > 0
    
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100)


def evaluate(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    metrics: Optional[List[str]] = None,
    inverse_transform: bool = False,
) -> Dict[str, float]:
    """
    Evaluate predictions with multiple metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        metrics: List of metrics to compute (default: rmse, mae, r2)
        inverse_transform: Apply inverse log1p transform before evaluation
        
    Returns:
        Dictionary of metric values
    """
    if metrics is None:
        metrics = ['rmse', 'mae', 'r2']
    
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # Inverse transform if needed (for log-transformed targets)
    if inverse_transform:
        y_true = np.expm1(y_true)
        y_pred = np.expm1(y_pred)
        y_pred = np.maximum(y_pred, 0)  # Ensure non-negative
    
    metric_funcs = {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'smape': smape,
    }
    
    results = {}
    for metric_name in metrics:
        if metric_name in metric_funcs:
            try:
                results[metric_name] = metric_funcs[metric_name](y_true, y_pred)
            except Exception as e:
                logger.warning(f"Failed to compute {metric_name}: {e}")
                results[metric_name] = None
    
    # Log results
    metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in results.items() if v is not None])
    logger.info(f"Evaluation: {metrics_str}")
    
    return results


def evaluate_by_segment(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    segments: Union[np.ndarray, pd.Series],
    metric: str = 'rmse',
) -> Dict[str, float]:
    """
    Evaluate predictions by segment/group.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        segments: Segment labels
        metric: Metric to compute
        
    Returns:
        Dictionary of metric values by segment
    """
    df = pd.DataFrame({
        'y_true': y_true,
        'y_pred': y_pred,
        'segment': segments,
    })
    
    metric_funcs = {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
    }
    
    func = metric_funcs.get(metric, rmse)
    
    results = {}
    for segment in df['segment'].unique():
        mask = df['segment'] == segment
        if mask.sum() > 0:
            results[str(segment)] = func(
                df.loc[mask, 'y_true'],
                df.loc[mask, 'y_pred']
            )
    
    return results


def residual_analysis(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> Dict[str, float]:
    """
    Analyze prediction residuals.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Residual statistics
    """
    residuals = np.array(y_true) - np.array(y_pred)
    
    return {
        'mean_residual': float(np.mean(residuals)),
        'std_residual': float(np.std(residuals)),
        'median_residual': float(np.median(residuals)),
        'min_residual': float(np.min(residuals)),
        'max_residual': float(np.max(residuals)),
        'skewness': float(pd.Series(residuals).skew()),
        'kurtosis': float(pd.Series(residuals).kurtosis()),
    }
