# =============================================================================
# BANK PREDICT - DATA ARCHITECTURE & MLOPS DOCUMENTATION
# =============================================================================
# Version: 1.0.0
# Author: Data Architecture / MLOps Lead
# Purpose: Thiết kế và chuẩn hoá cấu trúc repo + pipeline end-to-end
# Target: Dự đoán Avg_Trans_Amount (Regression) | Metric: RMSE
# =============================================================================

## A. CÂY THƯ MỤC FINAL

```
bank-predict/
│
├── configs/                          # 📋 CONFIGURATION LAYER
│   └── config.yaml                   # Master config (paths, features, model, cv, etc.)
│
├── data/                             # 📊 DATA LAYER (gitignored, immutable raw)
│   ├── raw/                          # Original data - NEVER MODIFY
│   │   ├── train.csv                 # Training dataset
│   │   ├── test.csv                  # Test dataset (if provided)
│   │   └── dataset.md                # Data dictionary
│   ├── interim/                      # Intermediate transformations
│   ├── processed/                    # Final cleaned data (optional)
│   └── external/                     # External data sources
│
├── docker/                           # 🐳 DEPLOYMENT LAYER
│   ├── Dockerfile                    # Production inference image (từ BTC)
│   ├── Dockerfile.prod               # Optimized production build
│   ├── Dockerfile.dev                # Development environment
│   ├── inference.py                  # Main inference entrypoint
│   ├── predict.py                    # Competition predict script
│   └── example/                      # Test input/output for Docker
│       ├── input/
│       └── output/
│
├── logs/                             # 📝 LOG FILES
│   └── .gitkeep
│
├── notebooks/                        # 📓 EXPLORATION ONLY (không production)
│   └── .gitkeep
│
├── outputs/                          # 📤 PREDICTION OUTPUTS
│   └── .gitkeep
│
├── reports/                          # 📈 REPORTS LAYER
│   ├── qc/                           # Data quality reports
│   ├── eval/                         # Evaluation reports
│   └── figures/                      # Visualization outputs
│
├── saved_models/                     # 💾 ARTIFACT LAYER
│   ├── model.joblib                  # Trained model
│   ├── pipeline.joblib               # Feature preprocessing pipeline
│   ├── metadata.json                 # Training metadata
│   ├── oof_predictions.csv           # Out-of-fold predictions
│   └── feature_importance.csv        # Feature rankings
│
├── scripts/                          # 🎯 CLI ENTRYPOINTS
│   ├── cli.py                        # Main CLI (qc/train/predict/evaluate)
│   └── validate_submission.sh        # Submission validation
│
├── src/                              # 🏗️ SOURCE CODE PACKAGE
│   ├── __init__.py
│   ├── data/                         # Data layer
│   │   ├── __init__.py
│   │   ├── loader.py                 # Load data from files
│   │   ├── validation.py             # Schema & quality validation
│   │   └── splitter.py               # Train/test split, CV folds
│   ├── features/                     # Feature layer
│   │   ├── __init__.py
│   │   ├── engineer.py               # Feature engineering logic
│   │   ├── transforms.py             # Signed-log, target transforms
│   │   └── pipeline.py               # FeaturePipeline class
│   ├── models/                       # Model layer
│   │   ├── __init__.py
│   │   ├── registry.py               # Model factory/registry
│   │   ├── trainer.py                # Training with CV
│   │   └── inference.py              # Inference handler
│   ├── evaluation/                   # Evaluation layer
│   │   ├── __init__.py
│   │   ├── metrics.py                # RMSE, MAE, R2, MAPE
│   │   └── reports.py                # Report generation
│   └── utils/                        # Utilities
│       ├── __init__.py
│       ├── config.py                 # Config loading
│       ├── logger.py                 # Logging setup
│       └── helpers.py                # Seed, timer, pickle, etc.
│
├── tests/                            # 🧪 UNIT TESTS
│   └── .gitkeep
│
├── tools/                            # 🔧 STANDALONE TOOLS
│   └── data_qc.py                    # Data quality check script
│
├── .gitignore                        # Git ignore rules
├── Makefile                          # Pipeline commands
├── README.md                         # Project documentation
├── requirements.txt                  # Production dependencies (từ BTC)
├── requirements-prod.txt             # Optimized production deps
└── requirements-dev.txt              # Development dependencies
```

### Giải thích Boundary/Ownership:

| Folder | Owner | Responsibility | Boundary |
|--------|-------|----------------|----------|
| `configs/` | DevOps/MLOps | Configuration management | Single source of truth |
| `data/raw/` | Data Team | Raw data preservation | IMMUTABLE - never modify |
| `data/interim/` | Feature Team | Intermediate outputs | Disposable, regenerable |
| `src/data/` | Data Engineer | Loading, validation, splitting | Input contract |
| `src/features/` | Feature Engineer | Feature engineering | Transform contract |
| `src/models/` | ML Engineer | Training, inference | Model contract |
| `src/evaluation/` | ML Engineer | Metrics, reporting | Eval contract |
| `saved_models/` | MLOps | Artifact management | Deployment contract |
| `docker/` | DevOps | Containerization | Deployment contract |
| `reports/` | All | Reporting | Read-only outputs |

---

## B. QUY ƯỚC ĐẶT TÊN & KIẾN TRÚC CODE THEO LỚP

### Layer Architecture:

```
┌─────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATION / CLI LAYER                     │
│              (Makefile, scripts/cli.py, tools/)                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐            │
│  │  DATA LAYER  │→│FEATURE LAYER │→│ MODEL LAYER  │            │
│  │  (src/data)  │ │(src/features)│ │ (src/models) │            │
│  └──────────────┘ └──────────────┘ └──────────────┘            │
│         │                │                │                      │
│         ▼                ▼                ▼                      │
│  ┌─────────────────────────────────────────────────┐            │
│  │              EVALUATION LAYER                    │            │
│  │              (src/evaluation)                    │            │
│  └─────────────────────────────────────────────────┘            │
│                                                                  │
├─────────────────────────────────────────────────────────────────┤
│                     DEPLOYMENT LAYER                             │
│                    (docker/, saved_models/)                      │
└─────────────────────────────────────────────────────────────────┘
```

### 1. DATA LAYER (`src/data/`)

**Responsibility**: Ingest, validate, split data

| File | Purpose | Input | Output |
|------|---------|-------|--------|
| `loader.py` | Load CSV files | File path | DataFrame |
| `validation.py` | Schema/quality checks | DataFrame | ValidationResult |
| `splitter.py` | Train/test, CV folds | DataFrame + config | Fold indices |

**Quy ước:**
- Tất cả hàm load đều return `pd.DataFrame`
- Validation return `ValidationResult` dataclass
- Splitter yield `(train_idx, val_idx)` tuples

### 2. FEATURE LAYER (`src/features/`)

**Responsibility**: Transform, engineer, encode features

| File | Purpose | Input | Output |
|------|---------|-------|--------|
| `engineer.py` | Feature engineering | DataFrame | DataFrame + new cols |
| `transforms.py` | Mathematical transforms | Series/array | Transformed values |
| `pipeline.py` | Full preprocessing pipeline | DataFrame | Processed DataFrame |

**Quy ước:**
- Tất cả transformer implement sklearn interface: `fit()`, `transform()`, `fit_transform()`
- Pipeline có thể pickle để dùng trong inference
- NO LEAKAGE: `fit()` chỉ gọi trên training data

### 3. MODEL LAYER (`src/models/`)

**Responsibility**: Train, tune, infer

| File | Purpose | Input | Output |
|------|---------|-------|--------|
| `registry.py` | Model factory pattern | Config | Model instance |
| `trainer.py` | Training with CV | X, y, config | TrainingResult |
| `inference.py` | Load & predict | Model, pipeline, X | Predictions |

**Quy ước:**
- Model registry dùng decorator `@register_model("name")`
- TrainingResult chứa: model, pipeline, cv_scores, oof_predictions
- Inference handle inverse transform tự động

### 4. EVALUATION LAYER (`src/evaluation/`)

**Responsibility**: Metrics, reporting, visualization

| File | Purpose | Input | Output |
|------|---------|-------|--------|
| `metrics.py` | Metric functions | y_true, y_pred | float/dict |
| `reports.py` | Report generation | Results | JSON/PNG files |

**Quy ước:**
- Primary metric: `rmse()` - tính trên original scale
- Nếu target transform, inverse trước khi tính metrics

### 5. DEPLOYMENT LAYER (`docker/`)

**Responsibility**: Containerization, inference

| File | Purpose | Input | Output |
|------|---------|-------|--------|
| `Dockerfile` | Production image | - | Docker image |
| `inference.py` | Inference entrypoint | $INPUT_PATH | $OUTPUT_PATH |

**Quy ước:**
- Tuân thủ `$INPUT_PATH`, `$OUTPUT_PATH` environment variables
- Output format: `Customer_number, Avg_Trans_Amount`

### 6. ORCHESTRATION LAYER (`Makefile`, `scripts/`)

**Responsibility**: Command interface, pipeline orchestration

**Commands:**
```bash
make qc          # Data quality
make train       # Train with CV
make predict     # Generate predictions
make docker-test # Test container
```

---

## C. DANH SÁCH FILE CỤ THỂ + IO CONTRACT

### Core Configuration

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `configs/config.yaml` | Master configuration | - | Dict config |

### Data Layer

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `src/data/__init__.py` | Export public API | - | - |
| `src/data/loader.py` | Load CSV data | `file_path: str` | `pd.DataFrame` |
| `src/data/validation.py` | Validate data quality | `df: DataFrame, config` | `ValidationResult` |
| `src/data/splitter.py` | Create CV folds | `X, y, config` | `List[(train_idx, val_idx)]` |

### Feature Layer

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `src/features/__init__.py` | Export public API | - | - |
| `src/features/engineer.py` | Feature engineering | `df: DataFrame` | `df with new features` |
| `src/features/transforms.py` | Math transforms | `array/Series` | `transformed values` |
| `src/features/pipeline.py` | Full pipeline | `df: DataFrame` | `processed df + pipeline object` |

### Model Layer

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `src/models/__init__.py` | Export public API | - | - |
| `src/models/registry.py` | Model factory | `model_type, params` | `model instance` |
| `src/models/trainer.py` | Train with CV | `X, y, model_type` | `TrainingResult` |
| `src/models/inference.py` | Load & predict | `model_path, X` | `predictions array` |

### Evaluation Layer

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `src/evaluation/__init__.py` | Export public API | - | - |
| `src/evaluation/metrics.py` | Calculate metrics | `y_true, y_pred` | `dict of metrics` |
| `src/evaluation/reports.py` | Generate reports | `results` | `JSON, PNG files` |

### Utils Layer

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `src/utils/__init__.py` | Export public API | - | - |
| `src/utils/config.py` | Config management | `config_path` | `dict` |
| `src/utils/logger.py` | Logging setup | `name, level` | `Logger` |
| `src/utils/helpers.py` | Helpers (seed, timer) | various | various |

### CLI / Scripts

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `scripts/cli.py` | Main CLI | CLI args | Execute commands |
| `tools/data_qc.py` | Standalone QC | `data_path` | `QC report` |

### Docker

| File | Nhiệm vụ | Input | Output |
|------|----------|-------|--------|
| `docker/Dockerfile` | Production build | - | Docker image |
| `docker/Dockerfile.prod` | Optimized build | - | Docker image |
| `docker/Dockerfile.dev` | Dev environment | - | Docker image |
| `docker/inference.py` | Inference script | `$INPUT_PATH/*.csv` | `$OUTPUT_PATH/submission.csv` |

---

## D. GOLDEN PATH COMMANDS

Đây là 10 lệnh tiêu chuẩn để chạy pipeline từ đầu đến cuối:

### 1. Setup Environment
```bash
make setup
# hoặc
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```
**Input**: requirements.txt
**Output**: Python environment ready

### 2. Data Quality Check
```bash
make qc
# hoặc
python -m scripts.cli qc
```
**Input**: `data/raw/train.csv`
**Output**: `reports/qc/data_quality_report.json`

### 3. Train Model with CV
```bash
make train
# hoặc
python -m scripts.cli train --model xgboost
```
**Input**: `data/raw/train.csv`, `configs/config.yaml`
**Output**: 
- `saved_models/model.joblib`
- `saved_models/pipeline.joblib`
- `saved_models/metadata.json`
- `saved_models/oof_predictions.csv`
- `saved_models/feature_importance.csv`

### 4. Train Specific Model
```bash
make train-xgb   # XGBoost
make train-lgb   # LightGBM
make train-cat   # CatBoost
```
**Input**: Same as #3
**Output**: Same as #3

### 5. Evaluate Model
```bash
make evaluate
# hoặc
python -m scripts.cli evaluate
```
**Input**: `saved_models/oof_predictions.csv`
**Output**: 
- `reports/eval/evaluation_report.json`
- `reports/figures/oof_scatter.png`
- `reports/figures/oof_residuals.png`

### 6. Generate Predictions
```bash
make predict
# hoặc
python -m scripts.cli predict --input data/raw/test.csv --output outputs/submission.csv
```
**Input**: `data/raw/test.csv`, `saved_models/*`
**Output**: `outputs/submission.csv`

### 7. Build Docker Image
```bash
make docker-build
# hoặc
docker build -f docker/Dockerfile.prod -t bank-predict:latest .
```
**Input**: Dockerfile, src/, saved_models/
**Output**: Docker image `bank-predict:latest`

### 8. Test Docker Inference
```bash
make docker-test
```
**Input**: `docker/example/input/*.csv`
**Output**: `docker/example/output/submission.csv`

### 9. Full Pipeline
```bash
make pipeline
# Runs: qc → train → evaluate
```

### 10. Create Submission
```bash
make submission
# Runs: qc → train → evaluate → predict
```

---

## E. CHIẾN LƯỢC MODEL

### E.1 Model Strategy Roadmap

```
Stage 1: BASELINE
    └── Ridge Regression
    └── XGBoost (default params)
    └── Mục tiêu: Establish baseline RMSE

Stage 2: SINGLE MODEL OPTIMIZATION
    └── XGBoost (tuned)
    └── LightGBM (tuned)
    └── CatBoost (tuned)
    └── Mục tiêu: Find best single model

Stage 3: ENSEMBLE
    └── Weighted Average
    └── Stacking (optional)
    └── Mục tiêu: Squeeze extra performance
```

### E.2 Objective/Transform Checklist cho Regression Amount

| Decision | Options | Recommendation |
|----------|---------|----------------|
| **Target Transform** | None, log1p, sqrt, signed_log1p | `None` (try `log1p` if heavily skewed) |
| **XGBoost Objective** | reg:squarederror, reg:squaredlogerror | `reg:squarederror` |
| **LightGBM Objective** | regression, regression_l1, mape | `regression` (MSE-based) |
| **CatBoost Loss** | RMSE, MAE, MAPE | `RMSE` |
| **Feature Scaling** | StandardScaler, RobustScaler, None | `StandardScaler` for all |
| **Balance Columns** | None, log1p, signed_log1p | `signed_log1p` (handles negative) |

### E.3 RMSE Calculation Scale

**CRITICAL RULE:**
```python
# Nếu train trên original target:
rmse = sqrt(mean((y_true - y_pred)^2))

# Nếu train trên log1p(target):
y_pred_original = expm1(y_pred_transformed)
rmse = sqrt(mean((y_true_original - y_pred_original)^2))
```

**Config setting:**
```yaml
evaluation:
  rmse_scale: "original"  # ALWAYS calculate on original scale
```

### E.4 OOF Predictions Strategy

1. **During CV**: Collect predictions for validation set of each fold
2. **Store**: Save as `oof_predictions.csv` with columns `(y_true, y_pred)`
3. **Usage**: 
   - Final RMSE = RMSE(oof_y_true, oof_y_pred)
   - Can use for stacking/blending

```python
# In trainer.py
oof_predictions = np.zeros(len(y))
for fold, (train_idx, val_idx) in enumerate(folds):
    # ... train ...
    oof_predictions[val_idx] = model.predict(X_val)
```

---

## F. CHUẨN HOÁ ARTIFACT

### F.1 Pipeline Structure

```python
class FeaturePipeline:
    """
    Complete preprocessing pipeline - saveable as single artifact.
    
    Components:
    1. ID/Target column removal
    2. Feature engineering (FeatureEngineer)
    3. Balance column transforms (BalanceTransformer)
    4. Categorical encoding (CategoricalEncoder)
    5. Numeric imputation (NumericImputer)
    6. Scaling (StandardScaler)
    """
    
    def fit(self, X_train):
        """FIT ONLY ON TRAINING DATA"""
        pass
    
    def transform(self, X):
        """Apply fitted transforms"""
        pass
```

### F.2 Artifact Files

| File | Content | Format |
|------|---------|--------|
| `model.joblib` | Trained model object | Joblib pickle |
| `pipeline.joblib` | FeaturePipeline instance | Joblib pickle |
| `metadata.json` | Training metadata | JSON |
| `oof_predictions.csv` | OOF predictions | CSV |
| `feature_importance.csv` | Feature rankings | CSV |

### F.3 Metadata Schema

```json
{
    "model_type": "xgboost",
    "n_splits": 5,
    "n_features": 45,
    "n_samples": 10000,
    "seed": 42,
    "target_transform": null,
    "cv_score_mean": 1234.56,
    "cv_score_std": 45.67,
    "feature_names": ["Age", "Tenure", ...],
    "timestamp": "2026-01-17T18:30:00",
    "config_path": "configs/config.yaml",
    "version": "1.0.0"
}
```

### F.4 Loading for Inference

```python
# Load everything needed for inference
model = joblib.load("saved_models/model.joblib")
pipeline = joblib.load("saved_models/pipeline.joblib")
metadata = json.load("saved_models/metadata.json")

# Apply
X_processed = pipeline.transform(X_raw)
y_pred = model.predict(X_processed)

# Inverse transform if needed
if metadata.get("target_transform") == "log1p":
    y_pred = np.expm1(y_pred)
```

---

## G. QUY TẮC QUẢN TRỊ DỮ LIỆU

### G.1 Raw Data Immutability

```
data/raw/         ← NEVER MODIFY, APPEND ONLY
    ├── train.csv ← Original training data
    ├── test.csv  ← Original test data
    └── dataset.md ← Data dictionary

data/interim/     ← Intermediate, regenerable
data/processed/   ← Final cleaned (optional)
```

**Rules:**
- ❌ Never overwrite files in `data/raw/`
- ❌ Never modify original data in-place
- ✅ New versions get new filenames: `train_v2.csv`
- ✅ All transformations are reproducible from raw

### G.2 .gitignore Rules

```gitignore
# Data (NEVER commit)
data/raw/*.csv
data/raw/*.parquet
data/interim/*
data/processed/*

# Models (NEVER commit - too large)
saved_models/*.joblib
saved_models/*.pkl

# Outputs
outputs/*
reports/qc/*.json
reports/eval/*.json
logs/*.log
```

### G.3 DVC Recommendation (Optional)

```bash
# Initialize DVC
dvc init

# Track data
dvc add data/raw/train.csv

# Track models
dvc add saved_models/model.joblib

# Push to remote (S3, GCS, etc.)
dvc push
```

**Trade-offs:**
| Approach | Pros | Cons |
|----------|------|------|
| No DVC | Simple, no extra tool | Manual data tracking |
| DVC | Version data, reproducible | Extra complexity |
| Git LFS | Git-native | Cost, size limits |

**Recommendation for contest**: Skip DVC, use manual versioning với timestamp.

### G.4 Schema/Validation Rules

```yaml
# In configs/config.yaml
data:
  schema:
    required_columns:
      - Customer_number
      - Age
      - Tenure
      # ... all expected columns
    
    categorical:
      - Client_gender
      - Verify_method
      - EB_register_channel
    
    signed_numeric:  # Columns that CAN be negative
      - Avg_CurrentAccount_Balance
      - Min_CurrentAccount_Balance
      - Avg_Loan_Balance
      # ... all balance columns
```

**Validation checks:**
1. ✅ Required columns present
2. ✅ Data types correct
3. ✅ Missing values within threshold
4. ✅ No unexpected negative values (except signed_numeric)
5. ✅ Outliers flagged (IQR * 3)
6. ✅ ID column unique

---

## H. KẾ HOẠCH MIGRATION

### H.1 Current State Assessment

```
data_raw_temp/                  (Repo clone từ BTC)
├── data/
│   ├── train.csv              → data/raw/train.csv
│   └── dataset.md             → data/raw/dataset.md
├── src/
│   ├── preprocessing.py       → src/features/pipeline.py (refactor)
│   └── train.py               → src/models/trainer.py (refactor)
├── Dockerfile                 → docker/Dockerfile
├── predict.py                 → docker/predict.py
├── requirements.txt           → requirements.txt
└── validate_submission.sh     → scripts/validate_submission.sh
```

### H.2 Move List (đã thực hiện)

| From | To | Status |
|------|-----|--------|
| `data_raw_temp/data/train.csv` | `data/raw/train.csv` | ✅ Done |
| `data_raw_temp/data/dataset.md` | `data/raw/dataset.md` | ✅ Done |
| `data_raw_temp/Dockerfile` | `docker/Dockerfile` | ✅ Done |
| `data_raw_temp/predict.py` | `docker/predict.py` | ✅ Done |
| `data_raw_temp/requirements.txt` | `requirements.txt` | ✅ Done |
| `data_raw_temp/validate_submission.sh` | `scripts/validate_submission.sh` | ✅ Done |
| `data_raw_temp/example/` | `docker/example/` | ✅ Done |

### H.3 Migration Sequence

```
Step 1: Setup structure (DONE)
    └── Create all folders
    └── Create .gitkeep files

Step 2: Move data (DONE)
    └── Copy raw data to data/raw/
    └── Keep original BTC files in docker/

Step 3: Create src package (DONE)
    └── Modular code structure
    └── Proper imports

Step 4: Create configs (DONE)
    └── Centralized config.yaml

Step 5: Create CLI/Makefile (DONE)
    └── Standardized commands

Step 6: Clean up (DONE)
    └── Remove data_raw_temp/
```

### H.4 Backward Compatibility

Để đảm bảo contest submission vẫn hoạt động:

1. **Docker inference**: Giữ nguyên contract `$INPUT_PATH`/`$OUTPUT_PATH`
2. **Output format**: Đúng `Customer_number, Avg_Trans_Amount`
3. **Model loading**: Tương thích với joblib

---

## TRADE-OFFS ANALYSIS

### 1. Configs + CLI vs Notebooks

| Approach | Pros | Cons |
|----------|------|------|
| **Configs + CLI** (chosen) | Reproducible, versionable, production-ready | Slower iteration |
| **Notebooks** | Fast exploration, visual | Not reproducible, messy |

**Decision**: CLI for pipeline, notebooks chỉ để explore.

### 2. MLflow vs Simple Logging

| Approach | Pros | Cons |
|----------|------|------|
| **MLflow** | Rich tracking, UI, model registry | Extra setup, overhead |
| **Simple Logging** (chosen) | Simple, no deps, fast | Manual comparison |

**Decision**: File-based logging cho contest speed. Enable MLflow khi scale.

### 3. DVC vs No DVC

| Approach | Pros | Cons |
|----------|------|------|
| **DVC** | Data versioning, reproducible | Extra tool, learning curve |
| **No DVC** (chosen) | Simple, fast | Manual data tracking |

**Decision**: Skip DVC for contest. Add later for production.

### 4. Package structure vs Flat

| Approach | Pros | Cons |
|----------|------|------|
| **Package (chosen)** | Clean imports, scalable, testable | More files |
| **Flat** | Simple | Messy as grows |

**Decision**: Proper package structure scales to production.

---

## SCALING TO PRODUCTION

Structure này đã sẵn sàng scale:

1. **Add CI/CD**: GitHub Actions cho testing
2. **Add MLflow**: Model registry, experiment tracking
3. **Add DVC**: Data versioning
4. **Add API**: FastAPI wrapper cho inference
5. **Add monitoring**: Prometheus metrics
6. **Add A/B testing**: Feature flags

```
production-ready/
├── .github/workflows/    # CI/CD
├── api/                  # FastAPI app
├── monitoring/           # Prometheus, Grafana
├── terraform/            # Infrastructure
└── k8s/                  # Kubernetes manifests
```

---

## SUMMARY

Cấu trúc này đạt được:

✅ **Reproducible**: Seed, config, locked dependencies
✅ **No Leakage**: Pipeline fit chỉ trên train
✅ **Scalable**: Modular, testable, production-ready
✅ **Contest-optimized**: Fast iteration, clear commands
✅ **Docker-compliant**: Đúng contract $INPUT_PATH/$OUTPUT_PATH
✅ **Version-controlled**: .gitignore proper, artifacts tracked
