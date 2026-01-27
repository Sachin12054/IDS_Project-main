#!/usr/bin/env python
"""
Train Models Script
===================
Train all IDS models (Random Forest, XGBoost, LSTM).

Usage:
    python scripts/train_models.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import train_all_models
from src.utils import setup_logging


def main():
    logger = setup_logging('training')
    
    print("=" * 60)
    print("IDS MODEL TRAINING")
    print("=" * 60)
    
    metrics = train_all_models()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - RESULTS")
    print("=" * 60)
    
    for name, m in metrics.items():
        print(f"\n{name}:")
        print(f"  Accuracy: {m['accuracy']:.4f}")
        print(f"  ROC AUC:  {m['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
