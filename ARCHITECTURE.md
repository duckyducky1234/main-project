# Bank Transaction Amount Prediction - Architecture

## A. Mục tiêu & Phạm vi

### A.1. Business Context
Dự án dự đoán số tiền giao dịch trung bình (`Avg_Trans_Amount`) của khách hàng ngân hàng dựa trên:
- Số dư tài khoản (Savings, CA, TD, Loan)
- Lịch sử giao dịch (Credits, Debits)
- Hoạt động thẻ (ATM, POS)

### A.2. Technical Objective
- **Task**: Regression
- **Target**: `Avg_Trans_Amount`
- **Primary Metric**: RMSE (Root Mean Squared Error)
- **Secondary Metrics**: MAE, R², MAPE

### A.3. Success Criteria
- CV RMSE ổn định (std < 10% mean)
- Model reproducible với fixed seed
- Inference time < 1s per 1000 samples

---

## B. Cấu trúc Project

```
Bank Predict/
├── configs/                      # ⚙️ Configuration
│   ├── paths.yaml               # Data/model paths
│   ├── dataset.yaml             # Schema, dtypes, QC thresholds
│   ├── features.yaml            # Feature engineering config
│   ├── model.yaml               # Model hyperparameters
│   └── cv.yaml                  # Cross-validation settings
├── data/
│   ├── raw/                     # 📥 Original data (immutable)
│   │   ├── train.csv
│   │   └── dataset.md
│   ├── processed/               # 🔄 Processed features
│   └── external/                # 🌐 External data
├── docker/
│   ├── inference/               # 🐳 Inference container
│   │   ├── Dockerfile
│   │   └── entrypoint.sh
│   └── train/                   # 🐳 Training container
│       └── Dockerfile
├── models/                       # 💾 Saved models
├── notebooks/                    # 📓 Jupyter notebooks
├── outputs/                      # 📤 Predictions
├── reports/                      # 📊 QC/Evaluation reports
├── scripts/                      # 🖥️ CLI scripts
│   ├── run_qc.py
│   ├── run_audit.py
│   ├── run_train.py
│   ├── run_predict.py
│   └── make_submission.py
├── src/                          # 📦 Source code
│   ├── data/
│   │   ├── __init__.py
│   │   ├── io.py                # Load/save data
│   │   ├── schema.py            # Schema validation
│   │   └── quality/             # Data quality checks
│   │       ├── __init__.py
│   │       ├── qc.py            # Quality checks
│   │       ├── drift.py         # Drift detection
│   │       ├── leakage.py       # Leakage detection
│   │       └── audit.py         # Data audit
│   ├── features/
│   │   ├── __init__.py
│   │   ├── build.py             # Feature builder
│   │   └── transforms.py        # Custom transforms
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py             # Model training
│   │   ├── infer.py             # Inference
│   │   └── registry.py          # Model registry
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py           # RMSE, MAE, R²
│   │   ├── cv.py                # Cross-validation
│   │   └── reports.py           # Evaluation reports
│   └── utils/
│       ├── __init__.py
│       ├── logging.py           # Logging config
│       └── seed.py              # Reproducibility
└── tests/                        # 🧪 Unit tests
    ├── data/
    ├── features/
    ├── models/
    ├── evaluation/
    └── fixtures/
```

---

## C. Data Pipeline

### C.1. Data Flow

```
Raw Data → Schema Validation → Quality Check → Feature Engineering → Model Ready
```

### C.2. Data Schema

| Column | Type | Description |
|--------|------|-------------|
| ID | int | Customer identifier |
| Cur_Bal_Savings | float | Current savings balance |
| Cur_Bal_CA | float | Current account balance |
| Cur_Bal_TD | float | Term deposit balance |
| Cur_Bal_Loan | float | Loan balance |
| Max/Min_Bal_* | float | Max/Min balances |
| No_Debits | int | Number of debit transactions |
| No_Credits | int | Number of credit transactions |
| ATM_Count | int | ATM usage count |
| POS_Count | int | POS usage count |
| **Avg_Trans_Amount** | float | **TARGET** |

### C.3. Quality Checks

```yaml
# configs/dataset.yaml
qc_thresholds:
  max_missing_pct: 0.1      # Max 10% missing per column
  outlier_iqr_multiplier: 3.0
  min_unique_values: 2
```

---

## D. Feature Engineering

### D.1. Transformations

#### signed_log1p
```python
def signed_log1p(x):
    """Preserves sign while applying log1p to absolute value."""
    return np.sign(x) * np.log1p(np.abs(x))
```

Áp dụng cho các cột balance (có thể âm).

### D.2. Engineered Features

| Feature | Formula | Rationale |
|---------|---------|-----------|
| Total_Deposit | Savings + TD | Tổng tiền gửi |
| Debt_Ratio | Loan / (Deposit + 1) | Tỷ lệ nợ |
| Net_Position | Deposit - Loan | Vị thế tài chính |
| Range_Savings | Max - Min Savings | Biên độ dao động |
| Stability_Savings | Min / (Max + 1) | Độ ổn định |
| Total_Transactions | Debits + Credits | Tổng giao dịch |
| Debit_Credit_Ratio | Debits / (Credits + 1) | Tỷ lệ chi/thu |
| Total_Card_Activity | ATM + POS | Hoạt động thẻ |

### D.3. Scaling

```yaml
# configs/features.yaml
scaling:
  method: standard  # Options: standard, robust, minmax
  columns: auto     # Apply to all numeric
```

---

## E. Model Architecture

### E.1. Model Selection

| Model | Role | Key Params |
|-------|------|------------|
| XGBoost | Primary | n_estimators=1000, lr=0.05, max_depth=6 |
| LightGBM | Alternative | num_leaves=31, lr=0.05 |
| CatBoost | Alternative | depth=6, iterations=1000 |
| Ridge | Baseline | alpha=1.0 |
| Ensemble | Final | Weighted average |

### E.2. Training Pipeline

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ Load Data   │ -> │ Build       │ -> │ Train       │
│             │    │ Features    │    │ Model       │
└─────────────┘    └─────────────┘    └─────────────┘
                          │
                          v
                   ┌─────────────┐
                   │ Cross-      │
                   │ Validation  │
                   └─────────────┘
                          │
                          v
                   ┌─────────────┐
                   │ Save        │
                   │ Model       │
                   └─────────────┘
```

### E.3. Cross-Validation

```yaml
# configs/cv.yaml
n_splits: 5
shuffle: true
random_state: 42
early_stopping_rounds: 50
save_oof: true
```

---

## F. Evaluation

### F.1. Metrics

```python
# Primary
RMSE = sqrt(mean((y_true - y_pred)^2))

# Secondary
MAE = mean(|y_true - y_pred|)
R² = 1 - SS_res / SS_tot
MAPE = mean(|y_true - y_pred| / y_true) * 100
```

### F.2. Evaluation Report

```json
{
  "model_name": "xgboost_v1",
  "metrics": {
    "rmse": 1234.56,
    "mae": 987.65,
    "r2": 0.85
  },
  "cv_scores": {
    "mean": 1234.56,
    "std": 45.67,
    "fold_scores": [...]
  }
}
```

---

## G. Deployment (Docker)

### G.1. Inference Container

```bash
# Build
docker build -t bank-predict-inference -f docker/inference/Dockerfile .

# Run
docker run \
  -v /path/to/test.csv:/data/test.csv \
  -v /path/to/output:/output \
  -e INPUT_PATH=/data/test.csv \
  -e OUTPUT_PATH=/output/submission.csv \
  bank-predict-inference
```

### G.2. Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| INPUT_PATH | Input data path | /data/test.csv |
| OUTPUT_PATH | Output path | /output/submission.csv |
| MODEL_PATH | Model file path | /app/models/final_model.pkl |

---

## H. Development Workflow

### H.1. Daily Development

```bash
# 1. Run quality checks
python scripts/run_qc.py

# 2. Train with CV
python scripts/run_train.py --model xgboost --cv

# 3. Check results
cat reports/evaluation_report.json
```

### H.2. Creating Submission

```bash
# Generate submission file
python scripts/make_submission.py --output outputs/submission.csv
```

### H.3. Running Tests

```bash
pytest tests/ -v
```

### H.4. Docker Workflow

```bash
# Development
docker-compose up train

# Production inference
docker-compose up inference
```

---

## Appendix: Configuration Reference

### paths.yaml
```yaml
data:
  raw:
    train: data/raw/train.csv
    test: data/raw/test.csv
  processed:
    train: data/processed/train_features.parquet
models:
  final: models/final_model.pkl
```

### dataset.yaml
```yaml
target: Avg_Trans_Amount
id_column: ID
required_columns:
  - ID
  - Avg_Trans_Amount
dtypes:
  ID: int
  Avg_Trans_Amount: float
```

### features.yaml
```yaml
balance_columns:
  - Cur_Bal_Savings
  - Cur_Bal_CA
  - Cur_Bal_TD
transforms:
  signed_log1p:
    enabled: true
    columns: balance_columns
```

### model.yaml
```yaml
model_type: xgboost
seed: 42
models:
  xgboost:
    n_estimators: 1000
    learning_rate: 0.05
    max_depth: 6
```

### cv.yaml
```yaml
n_splits: 5
shuffle: true
random_state: 42
early_stopping_rounds: 50
```
