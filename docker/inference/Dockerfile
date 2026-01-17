# Inference Dockerfile
# Production image for running predictions

FROM python:3.10-slim

LABEL maintainer="Bank Predict Team"
LABEL description="Bank Transaction Amount Prediction - Inference"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/run_predict.py ./scripts/
COPY models/ ./models/

# Copy entrypoint
COPY docker/inference/entrypoint.sh .
RUN chmod +x entrypoint.sh

# Create output directory
RUN mkdir -p /output

# Set environment variables
ENV PYTHONPATH=/app
ENV INPUT_PATH=/data/test.csv
ENV OUTPUT_PATH=/output/submission.csv
ENV MODEL_PATH=/app/models/final_model.pkl

# Run as non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app /output
USER appuser

# Entrypoint
ENTRYPOINT ["./entrypoint.sh"]
