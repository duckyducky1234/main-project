"""
Inference script for Docker container.

This is the main entry point for the inference container.
Reads input from $INPUT_PATH, loads model, predicts, writes to $OUTPUT_PATH.

IMPORTANT: This script follows the competition requirements exactly.
"""

import os
import sys
import pandas as pd
import joblib
from pathlib import Path

# ============================================================
# PATHS - From environment variables
# ============================================================
INPUT_PATH = os.environ.get('INPUT_PATH', '/data/input')
OUTPUT_PATH = os.environ.get('OUTPUT_PATH', '/data/output')

# Model paths (relative to script location)
SCRIPT_DIR = Path(__file__).parent
MODEL_PATH = SCRIPT_DIR / "saved_models" / "model.joblib"
PIPELINE_PATH = SCRIPT_DIR / "saved_models" / "pipeline.joblib"
METADATA_PATH = SCRIPT_DIR / "saved_models" / "metadata.json"


def log(msg: str) -> None:
    """Print log message with prefix."""
    print(f"[INFERENCE] {msg}")


def validate_paths() -> None:
    """Validate that required paths exist."""
    if not os.path.exists(INPUT_PATH):
        log(f"ERROR: Input path not found: {INPUT_PATH}")
        sys.exit(1)
    
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    
    if not MODEL_PATH.exists():
        log(f"ERROR: Model not found: {MODEL_PATH}")
        sys.exit(1)


def load_artifacts():
    """Load model and preprocessing pipeline."""
    log("Loading model and pipeline...")
    
    model = joblib.load(MODEL_PATH)
    log(f"Model loaded from: {MODEL_PATH}")
    
    pipeline = None
    if PIPELINE_PATH.exists():
        pipeline = joblib.load(PIPELINE_PATH)
        log(f"Pipeline loaded from: {PIPELINE_PATH}")
    else:
        log("WARNING: Pipeline not found, will use basic preprocessing")
    
    # Load metadata for target transform info
    metadata = {}
    if METADATA_PATH.exists():
        import json
        with open(METADATA_PATH, 'r') as f:
            metadata = json.load(f)
        log(f"Metadata loaded. Target transform: {metadata.get('target_transform')}")
    
    return model, pipeline, metadata


def preprocess_data(df: pd.DataFrame, pipeline) -> pd.DataFrame:
    """
    Preprocess input data for prediction.
    
    Args:
        df: Raw input DataFrame
        pipeline: Fitted preprocessing pipeline
        
    Returns:
        Preprocessed features ready for prediction
    """
    if pipeline is not None:
        return pipeline.transform(df)
    
    # Fallback: basic preprocessing
    log("Using fallback preprocessing...")
    df_processed = df.copy()
    
    # Drop ID and target if present
    drop_cols = ['Customer_number', 'Avg_Trans_Amount']
    for col in drop_cols:
        if col in df_processed.columns:
            df_processed = df_processed.drop(columns=[col])
    
    # Handle categoricals
    for col in df_processed.select_dtypes(include=['object']).columns:
        df_processed[col] = df_processed[col].fillna('missing').astype('category').cat.codes
    
    # Fill numeric missing
    for col in df_processed.select_dtypes(include=['number']).columns:
        df_processed[col] = df_processed[col].fillna(df_processed[col].median())
    
    return df_processed


def inverse_target_transform(predictions, metadata):
    """Apply inverse transform to predictions if needed."""
    import numpy as np
    
    transform = metadata.get('target_transform')
    
    if transform is None:
        return predictions
    
    if transform == 'log1p':
        return np.expm1(predictions)
    elif transform == 'sqrt':
        return np.square(predictions)
    elif transform == 'signed_log1p':
        return np.sign(predictions) * np.expm1(np.abs(predictions))
    
    return predictions


def predict(model, X, metadata):
    """Make predictions."""
    log(f"Making predictions on {len(X)} samples...")
    
    predictions = model.predict(X)
    
    # Apply inverse transform
    predictions = inverse_target_transform(predictions, metadata)
    
    return predictions


def save_submission(predictions, customer_numbers, output_file):
    """Save predictions to submission file."""
    result_df = pd.DataFrame({
        'Customer_number': customer_numbers,
        'Avg_Trans_Amount': predictions
    })
    
    result_df.to_csv(output_file, index=False)
    log(f"Submission saved to: {output_file}")
    log(f"Predictions summary: mean={predictions.mean():.2f}, std={predictions.std():.2f}")


def process_file(filename: str, model, pipeline, metadata) -> None:
    """Process a single input file."""
    input_file = os.path.join(INPUT_PATH, filename)
    
    log(f"Processing: {filename}")
    
    try:
        # Load data
        df = pd.read_csv(input_file)
        log(f"  Loaded {len(df)} rows")
        
        # Keep customer numbers
        customer_numbers = df['Customer_number'].copy() if 'Customer_number' in df.columns else None
        
        # Preprocess
        X = preprocess_data(df, pipeline)
        log(f"  Features shape: {X.shape}")
        
        # Predict
        predictions = predict(model, X, metadata)
        
        # Save
        output_file = os.path.join(OUTPUT_PATH, 'submission.csv')
        save_submission(predictions, customer_numbers, output_file)
        
        log(f"  ✓ Success")
        
    except Exception as e:
        log(f"  ✗ ERROR: {e}")
        import traceback
        traceback.print_exc()


def run_inference():
    """Main inference pipeline."""
    log("=" * 60)
    log("STARTING INFERENCE")
    log("=" * 60)
    
    log(f"INPUT_PATH: {INPUT_PATH}")
    log(f"OUTPUT_PATH: {OUTPUT_PATH}")
    
    # Validate paths
    validate_paths()
    
    # Load model and pipeline
    model, pipeline, metadata = load_artifacts()
    
    # Get input files
    csv_files = [f for f in os.listdir(INPUT_PATH) if f.endswith('.csv')]
    
    if not csv_files:
        log("WARNING: No CSV files found in input directory")
        return
    
    log(f"Found {len(csv_files)} CSV file(s): {csv_files}")
    
    # Process each file
    for filename in csv_files:
        process_file(filename, model, pipeline, metadata)
    
    log("=" * 60)
    log("INFERENCE COMPLETED")
    log("=" * 60)


if __name__ == "__main__":
    run_inference()
