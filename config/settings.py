"""
IDS Project Configuration Settings
==================================
Centralized configuration for the entire project.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Directory Structure
PATHS = {
    'data': PROJECT_ROOT / 'data',
    'raw_data': PROJECT_ROOT / 'data' / 'raw_csv',
    'processed_data': PROJECT_ROOT / 'data' / 'processed',
    'time_series': PROJECT_ROOT / 'data' / 'time_series',
    'models': PROJECT_ROOT / 'outputs' / 'trained_models',
    'plots': PROJECT_ROOT / 'outputs' / 'plots',
    'reports': PROJECT_ROOT / 'outputs' / 'reports',
    'logs': PROJECT_ROOT / 'outputs' / 'logs',
    'src': PROJECT_ROOT / 'src',
    'tests': PROJECT_ROOT / 'tests',
    'docs': PROJECT_ROOT / 'docs',
}

# Legacy paths for backward compatibility
DATA_DIR = PATHS['data']
RAW_CSV_DIR = PATHS['raw_data']
PROCESSED_DIR = PATHS['processed_data']
TIMESERIES_DIR = PATHS['time_series']
MODELS_DIR = PATHS['models']


# ============================================================================
# DATA PROCESSING CONFIGURATION
# ============================================================================

@dataclass
class DataConfig:
    """Data processing parameters"""
    chunk_size: int = 10000
    sample_fraction: float = 0.1
    time_window: str = "5min"
    random_state: int = 42


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

@dataclass 
class LSTMConfig:
    """LSTM model hyperparameters"""
    sequence_length: int = 30
    hidden_units: int = 64
    num_layers: int = 2
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 50


@dataclass
class RandomForestConfig:
    """Random Forest hyperparameters"""
    n_estimators: int = 100
    max_depth: Optional[int] = 20
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    random_state: int = 42


@dataclass
class XGBoostConfig:
    """XGBoost hyperparameters"""
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.1
    random_state: int = 42


# ============================================================================
# ATTACK LABELS
# ============================================================================

ATTACK_LABELS: Dict[str, int] = {
    "BENIGN": 0,
    "Benign": 0,
    "DoS Hulk": 1,
    "DoS GoldenEye": 2,
    "DoS Slowloris": 3,
    "DoS slowhttptest": 4,
    "DDoS LOIC-HTTP": 5,
    "DDoS LOIC-UDP": 6,
    "DDoS HOIC": 7,
    "Brute Force -Web": 8,
    "Brute Force -XSS": 9,
    "SQL Injection": 10,
    "Infiltration": 11,
    "Bot": 12,
    "SSH-BruteForce": 13,
    "FTP-BruteForce": 14,
}

ATTACK_CATEGORIES: Dict[str, List[str]] = {
    "DoS": ["DoS Hulk", "DoS GoldenEye", "DoS Slowloris", "DoS slowhttptest"],
    "DDoS": ["DDoS LOIC-HTTP", "DDoS LOIC-UDP", "DDoS HOIC"],
    "Brute Force": ["Brute Force -Web", "Brute Force -XSS", "SSH-BruteForce", "FTP-BruteForce"],
    "Injection": ["SQL Injection"],
    "Other": ["Infiltration", "Bot"],
}


# ============================================================================
# FEATURE CONFIGURATION
# ============================================================================

EXCLUDE_COLUMNS: List[str] = [
    'is_attack', 'Label', 'Label_encoded', 'source_file', 
    'Timestamp', 'timestamp', 'Flow_ID', 'Src_IP', 'Dst_IP'
]

TEMPORAL_FEATURES: List[str] = [
    'hour', 'day_of_week', 'is_weekend', 'is_business_hours',
    'hour_sin', 'hour_cos', 'day_sin', 'day_cos'
]


# ============================================================================
# DASHBOARD CONFIGURATION
# ============================================================================

@dataclass
class DashboardConfig:
    """Dashboard settings"""
    host: str = "127.0.0.1"
    port: int = 8050
    debug: bool = True
    theme: str = "darkly"


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        },
        'detailed': {
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        }
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'standard',
            'level': 'INFO'
        },
        'file': {
            'class': 'logging.FileHandler',
            'filename': str(PATHS['logs'] / 'ids_project.log'),
            'formatter': 'detailed',
            'level': 'DEBUG'
        }
    },
    'loggers': {
        '': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': True
        }
    }
}


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def ensure_directories():
    """Create all required directories if they don't exist"""
    for name, path in PATHS.items():
        path.mkdir(parents=True, exist_ok=True)


def get_model_path(model_name: str) -> Path:
    """Get the path for a model file"""
    return PATHS['models'] / model_name


def get_plot_path(plot_name: str) -> Path:
    """Get the path for a plot file"""
    return PATHS['plots'] / plot_name
