# =============================================================================
# Bank Predict - Makefile
# =============================================================================
# Provides standardized commands for the ML pipeline
#
# Usage:
#   make help       - Show available commands
#   make setup      - Setup development environment
#   make qc         - Run data quality check
#   make train      - Train model with CV
#   make predict    - Generate predictions
#   make docker-build - Build Docker image
#   make docker-test  - Test Docker inference

.PHONY: help setup qc train cv predict evaluate docker-build docker-test clean

# Default Python
PYTHON := python
CONFIG := configs/config.yaml

# Colors for output
CYAN := \033[0;36m
GREEN := \033[0;32m
YELLOW := \033[0;33m
NC := \033[0m # No Color

help:
	@echo "$(CYAN)Bank Predict - ML Pipeline Commands$(NC)"
	@echo ""
	@echo "$(GREEN)Setup:$(NC)"
	@echo "  make setup          - Setup development environment"
	@echo "  make install        - Install dependencies"
	@echo ""
	@echo "$(GREEN)Pipeline:$(NC)"
	@echo "  make qc             - Run data quality check"
	@echo "  make train          - Train model with cross-validation"
	@echo "  make train-xgb      - Train XGBoost model"
	@echo "  make train-lgb      - Train LightGBM model"
	@echo "  make train-cat      - Train CatBoost model"
	@echo "  make predict        - Generate predictions on test data"
	@echo "  make evaluate       - Evaluate model performance"
	@echo ""
	@echo "$(GREEN)Docker:$(NC)"
	@echo "  make docker-build   - Build production Docker image"
	@echo "  make docker-test    - Test Docker inference locally"
	@echo ""
	@echo "$(GREEN)Utilities:$(NC)"
	@echo "  make clean          - Clean generated files"
	@echo "  make lint           - Run code linters"
	@echo "  make test           - Run tests"

# =============================================================================
# SETUP
# =============================================================================

setup: install
	@echo "$(GREEN)Creating directory structure...$(NC)"
	mkdir -p data/raw data/interim data/processed data/external
	mkdir -p saved_models
	mkdir -p reports/qc reports/eval reports/figures
	mkdir -p logs
	mkdir -p outputs
	@echo "$(GREEN)Setup complete!$(NC)"

install:
	@echo "$(GREEN)Installing dependencies...$(NC)"
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -r requirements-dev.txt

# =============================================================================
# PIPELINE COMMANDS
# =============================================================================

qc:
	@echo "$(CYAN)Running Data Quality Check...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) qc

train:
	@echo "$(CYAN)Training Model with Cross-Validation...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) train

train-xgb:
	@echo "$(CYAN)Training XGBoost Model...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) train --model xgboost

train-lgb:
	@echo "$(CYAN)Training LightGBM Model...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) train --model lightgbm

train-cat:
	@echo "$(CYAN)Training CatBoost Model...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) train --model catboost

predict:
	@echo "$(CYAN)Generating Predictions...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) predict

predict-test:
	@echo "$(CYAN)Generating Predictions on Test Data...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) predict --input data/raw/test.csv --output outputs/submission.csv

evaluate:
	@echo "$(CYAN)Evaluating Model...$(NC)"
	$(PYTHON) -m scripts.cli --config $(CONFIG) evaluate

# =============================================================================
# DOCKER COMMANDS
# =============================================================================

docker-build:
	@echo "$(CYAN)Building Docker Image...$(NC)"
	docker build -f docker/Dockerfile -t bank-predict:latest .

docker-build-dev:
	@echo "$(CYAN)Building Development Docker Image...$(NC)"
	docker build -f docker/Dockerfile.dev -t bank-predict:dev .

docker-test:
	@echo "$(CYAN)Testing Docker Inference...$(NC)"
	@echo "Creating test directories..."
	mkdir -p docker/example/input docker/example/output
	@echo "Copying test data..."
	cp data/raw/train.csv docker/example/input/test.csv 2>/dev/null || echo "No test data found"
	@echo "Running container..."
	docker run --rm \
		-v $(PWD)/docker/example/input:/data/input \
		-v $(PWD)/docker/example/output:/data/output \
		-e INPUT_PATH=/data/input \
		-e OUTPUT_PATH=/data/output \
		bank-predict:latest
	@echo "$(GREEN)Output saved to docker/example/output/$(NC)"

docker-shell:
	@echo "$(CYAN)Starting Docker Shell...$(NC)"
	docker run -it --rm \
		-v $(PWD):/app \
		bank-predict:dev /bin/bash

# =============================================================================
# UTILITIES
# =============================================================================

clean:
	@echo "$(YELLOW)Cleaning generated files...$(NC)"
	rm -rf __pycache__ .pytest_cache .mypy_cache
	rm -rf src/__pycache__ src/*/__pycache__
	rm -rf logs/*.log
	rm -rf outputs/*
	rm -rf reports/qc/*.json reports/eval/*.json
	rm -rf reports/figures/*.png
	@echo "$(GREEN)Clean complete!$(NC)"

clean-models:
	@echo "$(YELLOW)Cleaning saved models...$(NC)"
	rm -rf saved_models/*
	@echo "$(GREEN)Models cleaned!$(NC)"

lint:
	@echo "$(CYAN)Running Linters...$(NC)"
	$(PYTHON) -m black --check src/ scripts/ tools/
	$(PYTHON) -m flake8 src/ scripts/ tools/
	$(PYTHON) -m isort --check-only src/ scripts/ tools/

format:
	@echo "$(CYAN)Formatting Code...$(NC)"
	$(PYTHON) -m black src/ scripts/ tools/
	$(PYTHON) -m isort src/ scripts/ tools/

test:
	@echo "$(CYAN)Running Tests...$(NC)"
	$(PYTHON) -m pytest tests/ -v

test-cov:
	@echo "$(CYAN)Running Tests with Coverage...$(NC)"
	$(PYTHON) -m pytest tests/ -v --cov=src --cov-report=html

# =============================================================================
# FULL PIPELINE (Golden Path)
# =============================================================================

pipeline: qc train evaluate
	@echo "$(GREEN)Full pipeline complete!$(NC)"

submission: pipeline predict
	@echo "$(GREEN)Submission ready at outputs/submission.csv$(NC)"
