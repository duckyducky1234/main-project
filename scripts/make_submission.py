#!/usr/bin/env python
"""
Submission Generation Script.

Create competition submission file.

Usage:
    python scripts/make_submission.py [--input PATH] [--output PATH]
"""

import argparse
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.data.io import load_data, save_data, load_yaml
from src.models.infer import load_model, predict
from src.utils.logging import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Create submission file")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to test data"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to submission file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model file"
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Use ensemble of models"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logger("make_submission", level=log_level)
    
    logger.info("Creating submission file...")
    
    # Load config
    paths_config = load_yaml("configs/paths.yaml")
    dataset_config = load_yaml("configs/dataset.yaml")
    
    # Resolve paths
    input_path = args.input or paths_config['data']['raw']['test']
    
    if args.output:
        output_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"outputs/submission_{timestamp}.csv"
    
    model_path = args.model or paths_config['models']['final']
    
    # Load test data
    logger.info(f"Loading test data from {input_path}")
    df_test = load_data(input_path)
    
    # Prepare features
    target_col = dataset_config['target']
    exclude_cols = ['ID', target_col]
    feature_cols = [c for c in df_test.columns if c not in exclude_cols and df_test[c].dtype in ['int64', 'float64']]
    
    X_test = df_test[feature_cols].copy()
    X_test = X_test.fillna(X_test.median())
    
    # Load model and predict
    if args.ensemble:
        # Ensemble prediction
        logger.info("Using ensemble prediction...")
        models_dir = Path("models")
        model_files = list(models_dir.glob("*.pkl"))
        
        if not model_files:
            logger.error("No model files found in models/")
            return 1
        
        predictions = []
        for model_file in model_files:
            if 'features' not in str(model_file):
                logger.info(f"  Loading {model_file.name}")
                model = load_model(str(model_file))
                pred = predict(model, X_test)
                predictions.append(pred)
        
        # Average predictions
        final_predictions = sum(predictions) / len(predictions)
        logger.info(f"Ensembled {len(predictions)} models")
    else:
        # Single model prediction
        logger.info(f"Loading model from {model_path}")
        model = load_model(model_path)
        final_predictions = predict(model, X_test)
    
    # Create submission
    submission = pd.DataFrame({
        'ID': df_test['ID'],
        'Avg_Trans_Amount': final_predictions,
    })
    
    # Ensure non-negative predictions
    submission['Avg_Trans_Amount'] = submission['Avg_Trans_Amount'].clip(lower=0)
    
    # Save submission
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUBMISSION CREATED")
    print("=" * 60)
    print(f"File: {output_path}")
    print(f"Rows: {len(submission):,}")
    print(f"Columns: {list(submission.columns)}")
    print(f"\nPrediction Statistics:")
    print(f"  Mean: {submission['Avg_Trans_Amount'].mean():.2f}")
    print(f"  Std: {submission['Avg_Trans_Amount'].std():.2f}")
    print(f"  Min: {submission['Avg_Trans_Amount'].min():.2f}")
    print(f"  Max: {submission['Avg_Trans_Amount'].max():.2f}")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
