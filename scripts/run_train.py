#!/usr/bin/env python
"""
Training Script.

Train model with cross-validation.

Usage:
    python scripts/run_train.py [--model xgboost] [--cv] [--save PATH]
"""

import argparse
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.data.io import load_data, load_yaml
from src.features.build import FeatureBuilder
from src.models.train import Trainer, train_model
from src.evaluation.cv import cross_validate
from src.evaluation.metrics import evaluate
from src.evaluation.reports import create_evaluation_report
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Train model")
    parser.add_argument(
        "--model",
        type=str,
        default="xgboost",
        choices=["xgboost", "lightgbm", "catboost", "ridge"],
        help="Model type"
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help="Run cross-validation"
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save model"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to training data"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logger("run_train", level=log_level)
    set_seed(args.seed)
    
    logger.info(f"Training {args.model} model...")
    
    # Load config
    paths_config = load_yaml("configs/paths.yaml")
    dataset_config = load_yaml("configs/dataset.yaml")
    
    # Load data
    data_path = args.data or paths_config['data']['train']
    logger.info(f"Loading data from {data_path}")
    df = load_data(data_path)
    
    # Prepare features
    target_col = dataset_config['target']
    id_col = dataset_config.get('id_column', 'Customer_number')
    logger.info(f"Target: {target_col}, ID: {id_col}")
    
    # Build features with data fixes
    logger.info("Building features with data quality fixes...")
    feature_builder = FeatureBuilder(
        config_path="configs/features.yaml",
        dataset_config_path="configs/dataset.yaml",
    )
    
    # Separate target before feature building
    y = df[target_col].copy()
    
    # Fit and transform features
    df_features = feature_builder.fit_transform(df)
    
    # Get data fix statistics
    fix_stats = feature_builder.get_data_fix_stats()
    if fix_stats:
        print("\n" + "=" * 60)
        print("DATA FIX STATISTICS")
        print("=" * 60)
        if 'min_max_imputation' in fix_stats:
            print(f"Min>Max imputed: {fix_stats['min_max_imputation'].get('total_invalid', 0)} rows")
        if 'tenure_fix' in fix_stats:
            t = fix_stats['tenure_fix']
            print(f"Tenure fixed: {t.get('n_unit_fixed', 0)} by div12, {t.get('n_clipped', 0)} clipped")
        if 'zombie_account' in fix_stats:
            print(f"Zombie accounts flagged: {fix_stats['zombie_account'].get('total', 0)}")
        if 'outlier_flags' in fix_stats:
            outlier_cols = len(fix_stats['outlier_flags'].get('outlier_counts', {}))
            print(f"Outlier flags created for {outlier_cols} columns")
        print("=" * 60)
    
    # Exclude ID and target from features
    exclude_cols = [id_col, target_col]
    feature_cols = [c for c in df_features.columns if c not in exclude_cols]
    
    X = df_features[feature_cols].copy()
    
    # Fill any remaining missing values
    X = X.fillna(0)
    
    logger.info(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
    
    # Cross-validation
    if args.cv:
        logger.info("Running cross-validation...")
        cv_result = cross_validate(
            X, y,
            model_type=args.model,
            config_path="configs/cv.yaml",
        )
        
        print("\n" + "=" * 60)
        print("CROSS-VALIDATION RESULTS")
        print("=" * 60)
        print(f"Model: {args.model.upper()}")
        print(f"RMSE: {cv_result.mean_score:.4f} ± {cv_result.std_score:.4f}")
        print(f"Fold scores: {[f'{s:.4f}' for s in cv_result.fold_scores]}")
        print("=" * 60 + "\n")
        
        # Save OOF predictions
        oof_path = paths_config.get('outputs', {}).get('oof', 'outputs/oof_predictions.csv')
        oof_df = pd.DataFrame({
            id_col: df[id_col] if id_col in df.columns else range(len(df)),
            'y_true': y,
            'y_pred': cv_result.oof_predictions,
        })
        Path(oof_path).parent.mkdir(parents=True, exist_ok=True)
        oof_df.to_csv(oof_path, index=False)
        logger.info(f"OOF predictions saved to {oof_path}")
    
    # Train final model
    logger.info("Training final model on full data...")
    trainer = Trainer(model_type=args.model)
    model = trainer.train(X, y)
    
    # Save model
    if args.save:
        model_path = args.save
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f"saved_models/{args.model}_{timestamp}.pkl"
    
    trainer.save(model_path)
    
    # Save feature builder
    feature_builder_path = model_path.replace('.pkl', '_feature_builder.pkl')
    feature_builder.save(feature_builder_path)
    logger.info(f"Feature builder saved to {feature_builder_path}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model: {args.model.upper()}")
    print(f"Features: {len(feature_cols)}")
    print(f"Saved to: {model_path}")
    if args.cv:
        print(f"CV RMSE: {cv_result.mean_score:.4f} ± {cv_result.std_score:.4f}")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
