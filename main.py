#!/usr/bin/env python
"""
IDS Project Main Entry Point
=============================
Main script for running various IDS operations.

Usage:
    python main.py <command> [options]

Commands:
    preprocess  - Run data preprocessing
    features    - Generate time series features
    train       - Train all models
    evaluate    - Evaluate trained models
    predict     - Make predictions on a CSV file
    dashboard   - Start the monitoring dashboard
    pipeline    - Run complete pipeline

Examples:
    python main.py preprocess --sample-fraction 0.1
    python main.py train
    python main.py dashboard --port 8050
    python main.py predict data/test.csv --output results.csv
"""

import argparse
import sys
import os

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def cmd_preprocess(args):
    """Run data preprocessing."""
    from src.preprocessing import preprocess_data
    df = preprocess_data(sample_fraction=args.sample_fraction)
    print(f"Preprocessing complete: {df.shape}")


def cmd_features(args):
    """Generate time series features."""
    from src.preprocessing import engineer_time_series_features
    df, X, y = engineer_time_series_features()
    print(f"Feature engineering complete: {X.shape}")


def cmd_train(args):
    """Train all models."""
    from src.models import train_all_models
    metrics = train_all_models()
    for name, m in metrics.items():
        print(f"{name}: Accuracy={m['accuracy']:.4f}, AUC={m['roc_auc']:.4f}")


def cmd_evaluate(args):
    """Evaluate trained models."""
    import pandas as pd
    import numpy as np
    from config import PROCESSED_DIR
    from src.models import evaluate_all_models
    
    df = pd.read_parquet(os.path.join(PROCESSED_DIR, 'cleaned_features.parquet'))
    exclude = ['is_attack', 'Label', 'Label_encoded', 'source_file', 'Timestamp', 'timestamp']
    feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['int64', 'float64']]
    
    X = df[feature_cols].values
    y = df['is_attack'].values
    
    idx = np.random.choice(len(X), size=min(10000, len(X)), replace=False)
    results = evaluate_all_models(X[idx], y[idx])
    
    for name, m in results.items():
        print(f"{name}: Accuracy={m['accuracy']:.4f}, AUC={m['roc_auc']:.4f}")


def cmd_predict(args):
    """Make predictions on a CSV file."""
    import subprocess
    subprocess.run([sys.executable, 'scripts/predict.py', args.input] + 
                  (['--output', args.output] if args.output else []))


def cmd_dashboard(args):
    """Start the monitoring dashboard."""
    from config import DashboardConfig
    from src.dashboard import IDSDashboard
    
    config = DashboardConfig(host=args.host, port=args.port, debug=args.debug)
    dashboard = IDSDashboard(config)
    print(f"Starting dashboard at http://{args.host}:{args.port}")
    dashboard.run()


def cmd_pipeline(args):
    """Run complete pipeline."""
    import subprocess
    cmd = [sys.executable, 'scripts/run_pipeline.py', f'--sample-fraction={args.sample_fraction}']
    if args.skip_preprocessing:
        cmd.append('--skip-preprocessing')
    if args.skip_features:
        cmd.append('--skip-features')
    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(
        description='IDS Project - Intrusion Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Preprocess command
    p_preprocess = subparsers.add_parser('preprocess', help='Run data preprocessing')
    p_preprocess.add_argument('--sample-fraction', type=float, default=0.1)
    
    # Features command
    p_features = subparsers.add_parser('features', help='Generate time series features')
    
    # Train command
    p_train = subparsers.add_parser('train', help='Train all models')
    
    # Evaluate command
    p_evaluate = subparsers.add_parser('evaluate', help='Evaluate trained models')
    
    # Predict command
    p_predict = subparsers.add_parser('predict', help='Make predictions')
    p_predict.add_argument('input', help='Input CSV file')
    p_predict.add_argument('--output', '-o', help='Output CSV file')
    
    # Dashboard command
    p_dashboard = subparsers.add_parser('dashboard', help='Start monitoring dashboard')
    p_dashboard.add_argument('--port', type=int, default=8050)
    p_dashboard.add_argument('--host', default='127.0.0.1')
    p_dashboard.add_argument('--debug', action='store_true')
    
    # Pipeline command
    p_pipeline = subparsers.add_parser('pipeline', help='Run complete pipeline')
    p_pipeline.add_argument('--sample-fraction', type=float, default=0.1)
    p_pipeline.add_argument('--skip-preprocessing', action='store_true')
    p_pipeline.add_argument('--skip-features', action='store_true')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Execute command
    commands = {
        'preprocess': cmd_preprocess,
        'features': cmd_features,
        'train': cmd_train,
        'evaluate': cmd_evaluate,
        'predict': cmd_predict,
        'dashboard': cmd_dashboard,
        'pipeline': cmd_pipeline,
    }
    
    commands[args.command](args)


if __name__ == "__main__":
    main()
