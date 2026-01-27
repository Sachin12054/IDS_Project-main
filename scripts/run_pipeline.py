#!/usr/bin/env python
"""
Run Complete Pipeline Script
============================
Execute the full IDS pipeline: preprocess -> features -> train -> evaluate.

Usage:
    python scripts/run_pipeline.py [--sample-fraction 0.1] [--skip-preprocessing]
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import preprocess_data, engineer_time_series_features
from src.models import train_all_models
from src.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='Run complete IDS pipeline')
    parser.add_argument('--sample-fraction', type=float, default=0.1)
    parser.add_argument('--skip-preprocessing', action='store_true')
    parser.add_argument('--skip-features', action='store_true')
    args = parser.parse_args()
    
    logger = setup_logging('pipeline')
    start_time = time.time()
    
    print("=" * 70)
    print("   IDS COMPLETE PIPELINE")
    print("=" * 70)
    
    # Step 1: Preprocessing
    if not args.skip_preprocessing:
        print("\n" + "=" * 70)
        print("STEP 1: DATA PREPROCESSING")
        print("=" * 70)
        df = preprocess_data(sample_fraction=args.sample_fraction)
        print(f"Preprocessed: {df.shape}")
    else:
        print("\n[SKIPPED] Data Preprocessing")
    
    # Step 2: Feature Engineering
    if not args.skip_features:
        print("\n" + "=" * 70)
        print("STEP 2: FEATURE ENGINEERING")
        print("=" * 70)
        df, X, y = engineer_time_series_features()
        print(f"Features: {df.shape}, Sequences: {X.shape}")
    else:
        print("\n[SKIPPED] Feature Engineering")
    
    # Step 3: Model Training
    print("\n" + "=" * 70)
    print("STEP 3: MODEL TRAINING")
    print("=" * 70)
    metrics = train_all_models()
    
    # Summary
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("   PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\nTotal time: {elapsed/60:.1f} minutes")
    print("\nModel Results:")
    print("-" * 50)
    
    for name, m in metrics.items():
        print(f"  {name:20s}: Acc={m['accuracy']:.4f}, AUC={m['roc_auc']:.4f}")
    
    print("\n" + "=" * 70)
    print("   Run 'python scripts/run_dashboard.py' to start monitoring")
    print("=" * 70)


if __name__ == "__main__":
    main()
