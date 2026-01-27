#!/usr/bin/env python
"""
Predict Attacks Script
======================
Make predictions on a CSV file using trained models.

Usage:
    python scripts/predict.py <input.csv> [--output results.csv] [--model lstm]
"""

import argparse
import sys
import os
import pandas as pd
import numpy as np
import torch
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODELS_DIR
from src.models.architectures import SimpleLSTM
from src.utils import setup_logging


def load_model_and_scaler():
    """Load the trained model and scaler."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    
    # Load LSTM
    lstm_path = os.path.join(MODELS_DIR, "lstm_final.pth")
    if os.path.exists(lstm_path) and scaler is not None:
        n_features = len(scaler.feature_names_in_)
        model = SimpleLSTM(input_dim=n_features, hidden=64)
        model.load_state_dict(torch.load(lstm_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()
    else:
        model = None
    
    return model, scaler, device


def predict(df: pd.DataFrame, model, scaler, device) -> pd.DataFrame:
    """Make predictions on a DataFrame."""
    feature_columns = scaler.feature_names_in_ if scaler is not None else None
    
    if feature_columns is not None:
        X = df[[c for c in feature_columns if c in df.columns]].copy()
        for col in feature_columns:
            if col not in X.columns:
                X[col] = 0
        X = X[feature_columns]
    else:
        exclude = ['is_attack', 'Label', 'Label_encoded', 'source_file', 'Timestamp', 'timestamp']
        X = df.select_dtypes(include=[np.number]).drop(columns=[c for c in exclude if c in df.columns], errors='ignore')
    
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    if scaler is not None:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X.values
    
    if model is not None:
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(device)
            outputs = model(X_tensor)
            probs = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probs, dim=1).cpu().numpy()
            confidence = probs[:, 1].cpu().numpy()
    else:
        predictions = np.zeros(len(X))
        confidence = np.zeros(len(X))
    
    df['Prediction'] = ['Attack' if p == 1 else 'Benign' for p in predictions]
    df['Confidence'] = confidence
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Predict attacks from CSV file')
    parser.add_argument('input', help='Input CSV file')
    parser.add_argument('--output', '-o', help='Output CSV file')
    args = parser.parse_args()
    
    logger = setup_logging('predict')
    
    print("=" * 60)
    print("IDS ATTACK PREDICTION")
    print("=" * 60)
    
    # Load model
    print("Loading model...")
    model, scaler, device = load_model_and_scaler()
    
    if model is None:
        print("ERROR: Model not found. Please train the model first.")
        sys.exit(1)
    
    # Load data
    print(f"Loading data from {args.input}...")
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows")
    
    # Predict
    print("Making predictions...")
    df = predict(df, model, scaler, device)
    
    # Summary
    attacks = (df['Prediction'] == 'Attack').sum()
    benign = len(df) - attacks
    
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"Total samples: {len(df)}")
    print(f"Benign:        {benign} ({benign/len(df)*100:.1f}%)")
    print(f"Attacks:       {attacks} ({attacks/len(df)*100:.1f}%)")
    
    # Save results
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nResults saved to {args.output}")
    else:
        print("\nSample predictions:")
        print(df[['Prediction', 'Confidence']].head(10))


if __name__ == "__main__":
    main()
