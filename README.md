# 🔐 Time Series Intrusion Detection System

A professional, modular Intrusion Detection System using Time-Series Deep Learning on the CSE-CIC-IDS2018 dataset.

---

## 📁 Project Structure

```
IDS_Project/
├── main.py                 # Main entry point - run commands from here
├── requirements.txt        # Python dependencies
│
├── config/                 # Configuration settings
│   ├── __init__.py
│   └── settings.py         # Centralized configuration
│
├── src/                    # Source code (core modules)
│   ├── __init__.py
│   ├── core/              # Core functionality
│   ├── preprocessing/     # Data cleaning & feature engineering
│   │   ├── data_cleaner.py
│   │   └── feature_engineer.py
│   ├── models/            # Model architectures & training
│   │   ├── architectures.py
│   │   ├── trainer.py
│   │   └── evaluator.py
│   ├── dashboard/         # Web dashboard
│   │   └── app.py
│   └── utils/             # Helper functions
│       ├── helpers.py
│       └── visualization.py
│
├── scripts/               # Standalone executable scripts
│   ├── preprocess_data.py
│   ├── engineer_features.py
│   ├── train_models.py
│   ├── run_dashboard.py
│   ├── run_pipeline.py
│   └── predict.py
│
├── data/                  # Data directory
│   ├── raw_csv/          # Original CSV files
│   ├── processed/        # Cleaned data
│   └── time_series/      # LSTM sequences
│
├── outputs/               # Generated outputs
│   ├── trained_models/   # Saved model files
│   ├── plots/            # Visualization images
│   └── reports/          # Evaluation reports
│
├── notebooks/             # Jupyter notebooks for analysis
├── tests/                 # Unit tests
└── docs/                  # Documentation
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
python main.py pipeline
```

This will:
- Preprocess the raw CSV data
- Generate time series features
- Train all models (Random Forest, XGBoost, LSTM)
- Evaluate and save results

### 3. Start Dashboard

```bash
python main.py dashboard
```

Open http://127.0.0.1:8050 in your browser.

---

## 📋 Available Commands

| Command | Description | Example |
|---------|-------------|---------|
| `preprocess` | Clean and preprocess raw data | `python main.py preprocess --sample-fraction 0.1` |
| `features` | Generate time series features | `python main.py features` |
| `train` | Train all models | `python main.py train` |
| `evaluate` | Evaluate trained models | `python main.py evaluate` |
| `predict` | Predict attacks from CSV | `python main.py predict input.csv -o results.csv` |
| `dashboard` | Start web dashboard | `python main.py dashboard --port 8050` |
| `pipeline` | Run complete pipeline | `python main.py pipeline` |

---

## 📊 Models

| Model | Type | Description |
|-------|------|-------------|
| **Random Forest** | Ensemble | High accuracy, feature importance |
| **XGBoost** | Gradient Boosting | Fast, handles imbalanced data |
| **LSTM** | Deep Learning | Sequential pattern recognition |
| **Isolation Forest** | Anomaly Detection | Unsupervised outlier detection |

### Model Performance

| Model | Accuracy | ROC AUC |
|-------|----------|---------|
| Random Forest | 99.8% | 0.999 |
| XGBoost | 99.7% | 0.998 |
| LSTM | 94.3% | 0.986 |

---

## 🔧 Configuration

Edit `config/settings.py` to customize:

- **Paths**: Data directories, output locations
- **Model Hyperparameters**: LSTM units, learning rate, epochs
- **Processing Parameters**: Chunk size, sample fraction
- **Dashboard Settings**: Host, port, theme

---

## 📈 Features

### Data Preprocessing
- Automatic CSV merging and cleaning
- Missing value handling
- Label encoding for attack types
- Feature scaling

### Time Series Features
- Temporal features (hour, day, cyclical encoding)
- Rolling window statistics
- Lag features
- LSTM sequence generation

### Visualization Dashboard
- Real-time attack detection
- Interactive charts
- CSV upload for batch prediction
- Attack distribution visualization

---

## 🗂️ Dataset

**CSE-CIC-IDS2018** - Canadian Institute for Cybersecurity

| Attack Category | Types |
|-----------------|-------|
| DoS | Hulk, GoldenEye, Slowloris, slowhttptest |
| DDoS | LOIC-HTTP, LOIC-UDP, HOIC |
| Brute Force | Web, XSS, SSH, FTP |
| Injection | SQL Injection |
| Other | Infiltration, Bot |

---

## 🧪 Running Tests

```bash
python -m pytest tests/
```

---

## 📝 Documentation

Detailed documentation is available in the `docs/` folder:
- [API Reference](docs/api.md)
- [Model Training Guide](docs/training.md)
- [Dashboard Guide](docs/dashboard.md)

---

## 👥 Contributors

IDS Project Team - Computer Security Course

---

## 📄 License

This project is for educational purposes.
