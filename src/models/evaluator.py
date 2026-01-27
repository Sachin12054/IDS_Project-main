"""
Model Evaluation Module
=======================
Comprehensive evaluation with metrics and visualizations.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import joblib
import json
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score
)
from typing import Dict, List, Optional, Any
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR, PATHS
from src.models.architectures import LSTMClassifier, SimpleLSTM

logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and visualizations.
    """
    
    def __init__(self, models_dir: str = None):
        """
        Initialize the evaluator.
        
        Args:
            models_dir: Directory containing trained models
        """
        self.models_dir = models_dir or str(MODELS_DIR)
        self.output_dir = str(PATHS['reports'])
        self.plots_dir = str(PATHS['plots'])
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
        
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}
        
        logger.info(f"ModelEvaluator initialized. Models: {self.models_dir}")
    
    def load_models(self) -> Dict[str, Any]:
        """
        Load all trained models.
        
        Returns:
            Dictionary of loaded models
        """
        logger.info("Loading models...")
        
        # Random Forest
        rf_path = os.path.join(self.models_dir, "random_forest.pkl")
        if os.path.exists(rf_path):
            self.models['random_forest'] = joblib.load(rf_path)
            logger.info("Loaded Random Forest")
        
        # XGBoost
        xgb_path = os.path.join(self.models_dir, "xgboost.pkl")
        if os.path.exists(xgb_path):
            self.models['xgboost'] = joblib.load(xgb_path)
            logger.info("Loaded XGBoost")
        
        # Isolation Forest
        iso_path = os.path.join(self.models_dir, "isolation_forest.pkl")
        if os.path.exists(iso_path):
            self.models['isolation_forest'] = joblib.load(iso_path)
            logger.info("Loaded Isolation Forest")
        
        # LSTM
        lstm_path = os.path.join(self.models_dir, "lstm_final.pth")
        if os.path.exists(lstm_path):
            # We need to know the input size - load from scaler
            scaler_path = os.path.join(self.models_dir, "scaler.pkl")
            if os.path.exists(scaler_path):
                scaler = joblib.load(scaler_path)
                n_features = len(scaler.feature_names_in_)
            else:
                n_features = 71  # Default
            
            model = SimpleLSTM(input_dim=n_features, hidden=64)
            model.load_state_dict(torch.load(lstm_path, map_location=device, weights_only=True))
            model.to(device)
            model.eval()
            self.models['lstm'] = model
            logger.info("Loaded LSTM")
        
        logger.info(f"Loaded {len(self.models)} models")
        return self.models
    
    def evaluate_model(
        self,
        model_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate a single model.
        
        Args:
            model_name: Name of the model
            X_test: Test features
            y_test: True labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not loaded")
        
        model = self.models[model_name]
        
        # Get predictions
        if model_name == 'lstm':
            model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_test).to(device)
                outputs = model(X_tensor)
                probs = torch.softmax(outputs, dim=1)
                y_pred = torch.argmax(probs, dim=1).cpu().numpy()
                y_proba = probs[:, 1].cpu().numpy()
        elif model_name == 'isolation_forest':
            predictions = model.predict(X_test)
            y_pred = (predictions == -1).astype(int)
            y_proba = -model.score_samples(X_test)
            # Normalize to [0, 1]
            y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min() + 1e-8)
        else:
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        # Calculate metrics
        results = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y_test, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_test, y_proba)) if len(np.unique(y_test)) > 1 else 0,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        self.results[model_name] = results
        logger.info(f"{model_name}: Acc={results['accuracy']:.4f}, AUC={results['roc_auc']:.4f}")
        
        return results
    
    def plot_confusion_matrix(
        self, 
        model_name: str, 
        y_test: np.ndarray, 
        y_pred: np.ndarray,
        save: bool = True
    ):
        """
        Plot confusion matrix.
        
        Args:
            model_name: Name for the plot title
            y_test: True labels
            y_pred: Predicted labels
            save: Whether to save the plot
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Attack'],
            yticklabels=['Benign', 'Attack']
        )
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save:
            path = os.path.join(self.plots_dir, f'{model_name}_confusion_matrix.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {path}")
        
        plt.close()
    
    def plot_roc_curves(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        save: bool = True
    ):
        """
        Plot ROC curves for all models.
        
        Args:
            X_test: Test features
            y_test: True labels
            save: Whether to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        for name, model in self.models.items():
            if name == 'lstm':
                model.eval()
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X_test).to(device)
                    outputs = model(X_tensor)
                    probs = torch.softmax(outputs, dim=1)
                    y_proba = probs[:, 1].cpu().numpy()
            elif name == 'isolation_forest':
                y_proba = -model.score_samples(X_test)
                y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min() + 1e-8)
            else:
                y_proba = model.predict_proba(X_test)[:, 1]
            
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Model Comparison')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save:
            path = os.path.join(self.plots_dir, 'roc_curves_comparison.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved ROC curves to {path}")
        
        plt.close()
    
    def generate_report(self, save: bool = True) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            save: Whether to save the report
            
        Returns:
            Markdown report string
        """
        report = "# IDS Model Evaluation Report\n\n"
        report += "## Summary\n\n"
        
        # Create comparison table
        report += "| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |\n"
        report += "|-------|----------|-----------|--------|----------|----------|\n"
        
        for name, metrics in self.results.items():
            report += f"| {name} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | "
            report += f"{metrics['recall']:.4f} | {metrics['f1_score']:.4f} | {metrics['roc_auc']:.4f} |\n"
        
        report += "\n## Detailed Results\n\n"
        
        for name, metrics in self.results.items():
            report += f"### {name}\n\n"
            report += f"- **Accuracy**: {metrics['accuracy']:.4f}\n"
            report += f"- **Precision**: {metrics['precision']:.4f}\n"
            report += f"- **Recall**: {metrics['recall']:.4f}\n"
            report += f"- **F1 Score**: {metrics['f1_score']:.4f}\n"
            report += f"- **ROC AUC**: {metrics['roc_auc']:.4f}\n\n"
        
        if save:
            report_path = os.path.join(self.output_dir, 'evaluation_report.md')
            with open(report_path, 'w') as f:
                f.write(report)
            logger.info(f"Saved report to {report_path}")
            
            # Also save as JSON
            json_path = os.path.join(self.output_dir, 'model_results.json')
            with open(json_path, 'w') as f:
                json.dump(self.results, f, indent=2)
            logger.info(f"Saved results JSON to {json_path}")
        
        return report


def evaluate_all_models(X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict]:
    """
    Convenience function to evaluate all models.
    
    Args:
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary of evaluation results
    """
    evaluator = ModelEvaluator()
    evaluator.load_models()
    
    for name in evaluator.models:
        evaluator.evaluate_model(name, X_test, y_test)
    
    evaluator.plot_roc_curves(X_test, y_test)
    evaluator.generate_report()
    
    return evaluator.results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Load test data
    from config import PROCESSED_DIR
    df = pd.read_parquet(os.path.join(PROCESSED_DIR, 'cleaned_features.parquet'))
    
    exclude_cols = ['is_attack', 'Label', 'Label_encoded', 'source_file', 'Timestamp', 'timestamp']
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ['int64', 'float64']]
    
    X = df[feature_cols].values
    y = df['is_attack'].values
    
    # Take a sample for evaluation
    np.random.seed(42)
    idx = np.random.choice(len(X), size=min(10000, len(X)), replace=False)
    X_test, y_test = X[idx], y[idx]
    
    results = evaluate_all_models(X_test, y_test)
    
    print("\nEvaluation Complete!")
    for name, metrics in results.items():
        print(f"\n{name}: Accuracy={metrics['accuracy']:.4f}, AUC={metrics['roc_auc']:.4f}")
