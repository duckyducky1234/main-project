# Bank Predict 🏦

> **Dự đoán số tiền giao dịch trung bình của khách hàng ngân hàng**
> 
> Regression Task | Metric: RMSE

## 📁 Project Structure

```
bank-predict/
├── configs/                    # Configuration files
│   └── config.yaml            # Master configuration
├── data/                       # Data directory (gitignored)
│   ├── raw/                   # Original, immutable data
│   ├── interim/               # Intermediate transformed data
│   ├── processed/             # Final, cleaned data
│   └── external/              # External data sources
├── docker/                     # Docker configurations
│   ├── Dockerfile             # Production image
│   ├── Dockerfile.dev         # Development image
│   └── predict.py             # Inference entrypoint
├── notebooks/                  # Jupyter notebooks (exploration only)
├── reports/                    # Generated reports
│   ├── qc/                    # Data quality reports
│   ├── eval/                  # Evaluation reports
│   └── figures/               # Generated plots
├── saved_models/              # Model artifacts
├── scripts/                    # CLI scripts
│   └── cli.py                 # Main CLI entrypoint
├── src/                        # Source code package
│   ├── data/                  # Data loading & validation
│   ├── features/              # Feature engineering
│   ├── models/                # Model training & inference
│   ├── evaluation/            # Metrics & reporting
│   └── utils/                 # Utilities & helpers
├── tests/                      # Unit tests
├── tools/                      # Standalone tools
│   └── data_qc.py            # Data QC script
├── Makefile                    # Pipeline commands
├── requirements.txt            # Production dependencies
├── requirements-dev.txt        # Development dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Setup directories
make setup
```

### 2. Golden Path - Full Pipeline

```bash
# Step 1: Data Quality Check
make qc

# Step 2: Train model with cross-validation
make train

# Step 3: Evaluate model
make evaluate

# Step 4: Generate predictions
make predict

# Step 5: Build Docker image
make docker-build

# Step 6: Test Docker inference
make docker-test
```

### 3. Individual Commands

```bash
# Train specific model
make train-xgb    # XGBoost
make train-lgb    # LightGBM
make train-cat    # CatBoost

# Custom prediction
python -m scripts.cli predict --input data/raw/test.csv --output outputs/submission.csv
```

## 📊 Pipeline Flow

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Raw Data  │ ──▶ │   Data QC   │ ──▶ │   Features  │
└─────────────┘     └─────────────┘     └─────────────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ Submission  │ ◀── │   Predict   │ ◀── │   Train CV  │
└─────────────┘     └─────────────┘     └─────────────┘
```

## 🔧 Configuration

All configurations are in `configs/config.yaml`:

```yaml
# Key configurations
seed: 42
cv:
  n_splits: 5
  strategy: kfold

model:
  type: xgboost
  xgboost:
    n_estimators: 1000
    max_depth: 6
    learning_rate: 0.05
```

## 📈 Feature Engineering

Pre-built features include:
- **Deposit Features**: `Total_Deposit`, `Net_Position`, `Debt_Ratio`
- **Range Features**: `Range_CurrentAccount`, `Range_TermDeposit`, `Range_Loan`
- **Stability Features**: `Stability_CurrentAccount`, `Stability_TermDeposit`
- **Activity Features**: `Activity_per_Tenure`, `TxnTypes_per_Activity`
- **Ratio Features**: `Avg_Deposit_per_Account`, `Cards_Total`

Balance columns use **signed log transform**: `sign(x) * log1p(|x|)`

## 🐳 Docker Inference

The inference container follows competition requirements:

```bash
# Build
docker build -f docker/Dockerfile -t bank-predict:latest .

# Run (competition format)
docker run --rm \
  -v /path/to/input:/data/input \
  -v /path/to/output:/data/output \
  -e INPUT_PATH=/data/input \
  -e OUTPUT_PATH=/data/output \
  bank-predict:latest
```

## 📁 Artifacts

After training, the following artifacts are saved to `saved_models/`:

| File | Description |
|------|-------------|
| `model.joblib` | Trained model |
| `pipeline.joblib` | Feature preprocessing pipeline |
| `metadata.json` | Training metadata (seed, CV score, features) |
| `oof_predictions.csv` | Out-of-fold predictions |
| `feature_importance.csv` | Feature importance rankings |

## 🔒 Data Governance

- **Raw data is immutable** - never modified
- **No data leakage** - pipeline fitted only on training folds
- **Reproducible** - seed controlled, dependencies locked
- **Schema validated** - automatic data quality checks

## 📝 License

This project is for the DataStorm 2025 competition.
