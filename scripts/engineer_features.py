#!/usr/bin/env python
"""
Feature Engineering Script
==========================
Create time series features and LSTM sequences.

Usage:
    python scripts/engineer_features.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import engineer_time_series_features
from src.utils import setup_logging


def main():
    logger = setup_logging('features')
    
    print("=" * 60)
    print("TIME SERIES FEATURE ENGINEERING")
    print("=" * 60)
    
    df, X, y = engineer_time_series_features()
    
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)
    print(f"Features shape: {df.shape}")
    print(f"Sequences shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Attack ratio: {y.mean():.2%}")


if __name__ == "__main__":
    main()
