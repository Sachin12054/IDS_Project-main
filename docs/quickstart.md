# Quick Start Guide

## Prerequisites

- Python 3.8+
- pip package manager

## Installation

1. **Clone/Download the project**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Project

### Option 1: Complete Pipeline (Recommended)

Run everything with one command:
```bash
python main.py pipeline
```

### Option 2: Step by Step

```bash
# Step 1: Preprocess data
python main.py preprocess

# Step 2: Create features
python main.py features

# Step 3: Train models
python main.py train

# Step 4: Start dashboard
python main.py dashboard
```

### Option 3: Using Scripts Directly

```bash
python scripts/run_pipeline.py
python scripts/run_dashboard.py
```

## Making Predictions

```bash
# Predict attacks from a CSV file
python main.py predict your_data.csv --output results.csv
```

## Dashboard

After starting the dashboard, open http://127.0.0.1:8050 in your browser.

Features:
- Upload CSV files for analysis
- View attack/benign distribution
- See confidence scores
- Interactive visualizations

## Troubleshooting

### Model not found error
Run training first:
```bash
python main.py train
```

### Import errors
Ensure you're in the project root directory and have installed all dependencies.

### Memory issues
Reduce sample fraction:
```bash
python main.py preprocess --sample-fraction 0.05
```
