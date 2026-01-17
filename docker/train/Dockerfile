# Training Dockerfile
# Image for model training with GPU support (optional)

FROM python:3.10-slim

LABEL maintainer="Bank Predict Team"
LABEL description="Bank Transaction Amount Prediction - Training"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

# Create directories
RUN mkdir -p /app/data/raw /app/models /app/outputs /app/reports

# Set environment variables
ENV PYTHONPATH=/app

# Default command - run training
CMD ["python", "scripts/run_train.py", "--model", "xgboost", "--cv"]
