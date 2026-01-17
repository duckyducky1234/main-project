#!/bin/bash
# Inference entrypoint script

set -e

echo "=========================================="
echo "Bank Transaction Amount Prediction"
echo "=========================================="
echo "Input:  ${INPUT_PATH}"
echo "Output: ${OUTPUT_PATH}"
echo "Model:  ${MODEL_PATH}"
echo "=========================================="

# Check if input file exists
if [ ! -f "${INPUT_PATH}" ]; then
    echo "ERROR: Input file not found: ${INPUT_PATH}"
    exit 1
fi

# Check if model file exists
if [ ! -f "${MODEL_PATH}" ]; then
    echo "ERROR: Model file not found: ${MODEL_PATH}"
    exit 1
fi

# Run prediction
echo "Running prediction..."
python scripts/run_predict.py \
    --input "${INPUT_PATH}" \
    --output "${OUTPUT_PATH}" \
    --model "${MODEL_PATH}"

# Verify output
if [ -f "${OUTPUT_PATH}" ]; then
    echo "=========================================="
    echo "Prediction complete!"
    echo "Output saved to: ${OUTPUT_PATH}"
    echo "=========================================="
else
    echo "ERROR: Output file was not created"
    exit 1
fi
