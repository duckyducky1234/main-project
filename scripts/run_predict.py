#!/usr/bin/env python
"""
Prediction Script.

Run inference on test data.

Usage:
    python scripts/run_predict.py [--input PATH] [--output PATH] [--model PATH]
    
Docker usage (with env vars):
    INPUT_PATH=/data/test.csv OUTPUT_PATH=/output/predictions.csv python scripts/run_predict.py
"""

import argparse
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.io import load_data, save_data, load_yaml
from src.models.infer import load_model, predict, run_inference
from src.utils.logging import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Run predictions")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input data (or use $INPUT_PATH)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output file (or use $OUTPUT_PATH)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model file (or use $MODEL_PATH)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logger("run_predict", level=log_level)
    
    logger.info("Starting prediction pipeline...")
    
    # Run inference
    predictions = run_inference(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("PREDICTION COMPLETE")
    print("=" * 60)
    print(f"Predictions: {len(predictions):,}")
    print(f"Mean: {predictions['Avg_Trans_Amount'].mean():.2f}")
    print(f"Std: {predictions['Avg_Trans_Amount'].std():.2f}")
    print(f"Min: {predictions['Avg_Trans_Amount'].min():.2f}")
    print(f"Max: {predictions['Avg_Trans_Amount'].max():.2f}")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
