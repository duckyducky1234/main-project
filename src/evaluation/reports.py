"""
Evaluation reports module.

Generates comprehensive evaluation reports.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate, residual_analysis
from src.utils.logging import get_logger

logger = get_logger(__name__)


def create_evaluation_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "model",
    output_path: Optional[str] = None,
    feature_importance: Optional[pd.DataFrame] = None,
    cv_scores: Optional[List[float]] = None,
    additional_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Create comprehensive evaluation report.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Model name for report
        output_path: Path to save report
        feature_importance: Feature importance DataFrame
        cv_scores: Cross-validation fold scores
        additional_info: Additional information to include
        
    Returns:
        Report dictionary
    """
    logger.info(f"Creating evaluation report for {model_name}")
    
    # Basic metrics
    metrics = evaluate(y_true, y_pred, metrics=['rmse', 'mae', 'r2', 'mape'])
    
    # Residual analysis
    residuals = residual_analysis(y_true, y_pred)
    
    # Prediction statistics
    pred_stats = {
        'mean': float(np.mean(y_pred)),
        'std': float(np.std(y_pred)),
        'min': float(np.min(y_pred)),
        'max': float(np.max(y_pred)),
        'median': float(np.median(y_pred)),
    }
    
    # True value statistics
    true_stats = {
        'mean': float(np.mean(y_true)),
        'std': float(np.std(y_true)),
        'min': float(np.min(y_true)),
        'max': float(np.max(y_true)),
        'median': float(np.median(y_true)),
    }
    
    # Error distribution
    errors = y_true - y_pred
    error_percentiles = {
        f'p{p}': float(np.percentile(np.abs(errors), p))
        for p in [50, 75, 90, 95, 99]
    }
    
    # Build report
    report = {
        'model_name': model_name,
        'timestamp': datetime.now().isoformat(),
        'n_samples': len(y_true),
        'metrics': metrics,
        'residual_analysis': residuals,
        'prediction_stats': pred_stats,
        'true_stats': true_stats,
        'error_percentiles': error_percentiles,
    }
    
    # Add CV scores
    if cv_scores:
        report['cv_scores'] = {
            'fold_scores': cv_scores,
            'mean': float(np.mean(cv_scores)),
            'std': float(np.std(cv_scores)),
        }
    
    # Add feature importance
    if feature_importance is not None:
        top_features = feature_importance.nlargest(20, 'importance')
        report['top_features'] = top_features['importance'].to_dict()
    
    # Add additional info
    if additional_info:
        report['additional_info'] = additional_info
    
    # Save report
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Report saved to {output_path}")
    
    return report


def format_report_text(report: Dict[str, Any]) -> str:
    """
    Format report as human-readable text.
    
    Args:
        report: Report dictionary
        
    Returns:
        Formatted text
    """
    lines = []
    lines.append("=" * 60)
    lines.append(f"EVALUATION REPORT: {report.get('model_name', 'Model')}")
    lines.append("=" * 60)
    lines.append(f"Timestamp: {report.get('timestamp', 'N/A')}")
    lines.append(f"Samples: {report.get('n_samples', 'N/A'):,}")
    lines.append("")
    
    # Metrics
    lines.append("METRICS:")
    lines.append("-" * 40)
    for metric, value in report.get('metrics', {}).items():
        if value is not None:
            lines.append(f"  {metric.upper()}: {value:.4f}")
    lines.append("")
    
    # CV scores
    if 'cv_scores' in report:
        cv = report['cv_scores']
        lines.append("CROSS-VALIDATION:")
        lines.append("-" * 40)
        lines.append(f"  Mean: {cv['mean']:.4f} ± {cv['std']:.4f}")
        lines.append(f"  Folds: {cv['fold_scores']}")
        lines.append("")
    
    # Residuals
    lines.append("RESIDUAL ANALYSIS:")
    lines.append("-" * 40)
    for key, value in report.get('residual_analysis', {}).items():
        lines.append(f"  {key}: {value:.4f}")
    lines.append("")
    
    # Top features
    if 'top_features' in report:
        lines.append("TOP 10 FEATURES:")
        lines.append("-" * 40)
        for i, (feat, imp) in enumerate(list(report['top_features'].items())[:10], 1):
            lines.append(f"  {i}. {feat}: {imp:.4f}")
    
    lines.append("=" * 60)
    
    return "\n".join(lines)


def compare_models(
    reports: List[Dict[str, Any]],
    primary_metric: str = 'rmse',
) -> Dict[str, Any]:
    """
    Compare multiple model reports.
    
    Args:
        reports: List of report dictionaries
        primary_metric: Primary metric for ranking
        
    Returns:
        Comparison results
    """
    comparison = {
        'models': [],
        'primary_metric': primary_metric,
        'timestamp': datetime.now().isoformat(),
    }
    
    for report in reports:
        model_summary = {
            'name': report.get('model_name'),
            'metrics': report.get('metrics', {}),
        }
        if 'cv_scores' in report:
            model_summary['cv_mean'] = report['cv_scores']['mean']
            model_summary['cv_std'] = report['cv_scores']['std']
        comparison['models'].append(model_summary)
    
    # Rank by primary metric
    if comparison['models']:
        sorted_models = sorted(
            comparison['models'],
            key=lambda x: x['metrics'].get(primary_metric, float('inf'))
        )
        comparison['ranking'] = [m['name'] for m in sorted_models]
        comparison['best_model'] = sorted_models[0]['name']
    
    return comparison
