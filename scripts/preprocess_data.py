#!/usr/bin/env python
"""
Preprocess Data Script
======================
Run the complete data preprocessing pipeline.

Usage:
    python scripts/preprocess_data.py [--sample-fraction 0.1]
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import preprocess_data
from src.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='Preprocess IDS data')
    parser.add_argument(
        '--sample-fraction', 
        type=float, 
        default=0.1,
        help='Fraction of data to sample (default: 0.1)'
    )
    args = parser.parse_args()
    
    logger = setup_logging('preprocess')
    
    print("=" * 60)
    print("IDS DATA PREPROCESSING")
    print("=" * 60)
    
    df = preprocess_data(sample_fraction=args.sample_fraction)
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"Output shape: {df.shape}")
    print(f"Columns: {len(df.columns)}")
    
    if 'is_attack' in df.columns:
        print(f"Attack distribution:")
        print(f"  Benign: {(df['is_attack'] == 0).sum():,}")
        print(f"  Attack: {(df['is_attack'] == 1).sum():,}")


if __name__ == "__main__":
    main()
