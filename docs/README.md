# IDS Project Documentation

## Overview

This is a Time Series Intrusion Detection System built using deep learning and machine learning techniques on the CSE-CIC-IDS2018 dataset.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    IDS Architecture                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────┐           │
│  │ Raw CSV  │───▶│ Preprocessing │───▶│  Features   │           │
│  │  Files   │    │   Pipeline   │    │  Engineering │           │
│  └──────────┘    └──────────────┘    └─────────────┘           │
│                                              │                   │
│                                              ▼                   │
│                         ┌────────────────────────────────┐      │
│                         │     Model Training Pipeline     │      │
│                         ├────────────────────────────────┤      │
│                         │ • Random Forest                │      │
│                         │ • XGBoost                      │      │
│                         │ • LSTM Neural Network          │      │
│                         │ • Isolation Forest             │      │
│                         └────────────────────────────────┘      │
│                                              │                   │
│                                              ▼                   │
│                         ┌────────────────────────────────┐      │
│                         │     Trained Models             │      │
│                         └────────────────────────────────┘      │
│                                              │                   │
│                         ┌────────────────────┴────────────┐     │
│                         │                                 │     │
│                         ▼                                 ▼     │
│              ┌─────────────────┐            ┌──────────────┐   │
│              │    Dashboard    │            │   Prediction  │   │
│              │  (Real-time UI) │            │     API       │   │
│              └─────────────────┘            └──────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Modules

### 1. Preprocessing (`src/preprocessing/`)

- **DataPreprocessor**: Handles raw CSV loading, cleaning, and encoding
- **TimeSeriesFeatureEngineer**: Creates temporal features and LSTM sequences

### 2. Models (`src/models/`)

- **architectures.py**: Neural network definitions (LSTM, Autoencoder)
- **trainer.py**: Unified training pipeline for all models
- **evaluator.py**: Comprehensive evaluation with metrics and plots

### 3. Dashboard (`src/dashboard/`)

- Interactive web interface for attack detection
- Real-time visualization of predictions
- CSV upload for batch processing

### 4. Utils (`src/utils/`)

- Common helper functions
- Visualization utilities
- Logging configuration

## Configuration

All settings are centralized in `config/settings.py`:

```python
from config import PATHS, LSTMConfig, DataConfig

# Access paths
data_dir = PATHS['data']
models_dir = PATHS['models']

# Model configuration
lstm_config = LSTMConfig(
    hidden_units=64,
    num_layers=2,
    dropout_rate=0.2,
    epochs=50
)
```

## API Reference

### Preprocessing

```python
from src.preprocessing import preprocess_data, engineer_time_series_features

# Preprocess raw data
df = preprocess_data(sample_fraction=0.1)

# Create features
df, sequences, labels = engineer_time_series_features()
```

### Training

```python
from src.models import ModelTrainer, train_all_models

# Train all models
metrics = train_all_models()

# Or use the trainer class for more control
trainer = ModelTrainer()
X_train, X_test, y_train, y_test = trainer.load_data()
trainer.train_random_forest(X_train, y_train)
trainer.train_lstm(X_train, y_train)
trainer.save_models()
```

### Evaluation

```python
from src.models import ModelEvaluator

evaluator = ModelEvaluator()
evaluator.load_models()
results = evaluator.evaluate_model('random_forest', X_test, y_test)
evaluator.generate_report()
```

### Dashboard

```python
from src.dashboard import IDSDashboard

dashboard = IDSDashboard()
dashboard.run(port=8050)
```

## Dataset Information

**CSE-CIC-IDS2018** contains network traffic with various attack types:

| Category | Attack Types |
|----------|-------------|
| DoS | Hulk, GoldenEye, Slowloris, slowhttptest |
| DDoS | LOIC-HTTP, LOIC-UDP, HOIC |
| Brute Force | Web, XSS, SSH, FTP |
| Web Attacks | SQL Injection |
| Other | Infiltration, Bot |

## Performance Metrics

Models are evaluated using:
- Accuracy
- Precision, Recall, F1-Score
- ROC-AUC
- Confusion Matrix
