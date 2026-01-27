"""
Model Training Module
=====================
Training pipelines for IDS models.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
import joblib
from typing import Dict, Optional, Tuple, Any
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR, PROCESSED_DIR, TIMESERIES_DIR, LSTMConfig, RandomForestConfig
from src.models.architectures import LSTMClassifier, SimpleLSTM

logger = logging.getLogger(__name__)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ModelTrainer:
    """
    Unified model training pipeline.
    
    Supports:
        - Random Forest
        - XGBoost
        - LSTM
        - Isolation Forest (anomaly detection)
    """
    
    def __init__(self, output_dir: str = None):
        """
        Initialize the trainer.
        
        Args:
            output_dir: Directory to save trained models
        """
        self.output_dir = output_dir or str(MODELS_DIR)
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict] = {}
        
        logger.info(f"ModelTrainer initialized. Output: {self.output_dir}")
        logger.info(f"Using device: {device}")
    
    def load_data(
        self, 
        data_type: str = "tabular"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load training data.
        
        Args:
            data_type: 'tabular' for sklearn models, 'sequence' for LSTM
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if data_type == "sequence":
            # Load LSTM sequences
            seq_path = os.path.join(TIMESERIES_DIR, 'lstm_sequences.npz')
            data = np.load(seq_path)
            X, y = data['X'], data['y']
        else:
            # Load tabular data
            df = pd.read_parquet(os.path.join(PROCESSED_DIR, 'cleaned_features.parquet'))
            
            exclude_cols = ['is_attack', 'Label', 'Label_encoded', 'source_file', 'Timestamp', 'timestamp']
            feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ['int64', 'float64']]
            
            X = df[feature_cols].values
            y = df['is_attack'].values if 'is_attack' in df.columns else np.zeros(len(df))
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        logger.info(f"Data loaded: Train {X_train.shape}, Test {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def train_random_forest(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        config: Optional[RandomForestConfig] = None
    ) -> RandomForestClassifier:
        """
        Train a Random Forest classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            config: RandomForestConfig parameters
            
        Returns:
            Trained RandomForestClassifier
        """
        config = config or RandomForestConfig()
        logger.info("Training Random Forest...")
        
        model = RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_split=config.min_samples_split,
            min_samples_leaf=config.min_samples_leaf,
            random_state=config.random_state,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        self.models['random_forest'] = model
        logger.info("Random Forest training complete")
        
        return model
    
    def train_xgboost(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray
    ):
        """
        Train an XGBoost classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained XGBoost model
        """
        try:
            import xgboost as xgb
        except ImportError:
            logger.warning("XGBoost not installed. Skipping.")
            return None
        
        logger.info("Training XGBoost...")
        
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        model.fit(X_train, y_train)
        
        self.models['xgboost'] = model
        logger.info("XGBoost training complete")
        
        return model
    
    def train_lstm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        config: Optional[LSTMConfig] = None
    ) -> LSTMClassifier:
        """
        Train an LSTM classifier.
        
        Args:
            X_train: Training sequences (batch, seq_len, features)
            y_train: Training labels
            X_val: Validation sequences
            y_val: Validation labels
            config: LSTMConfig parameters
            
        Returns:
            Trained LSTM model
        """
        config = config or LSTMConfig()
        logger.info("Training LSTM...")
        
        # Create data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train).unsqueeze(1)
        )
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.batch_size, 
            shuffle=True
        )
        
        if X_val is not None:
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val),
                torch.FloatTensor(y_val).unsqueeze(1)
            )
            val_loader = DataLoader(val_dataset, batch_size=config.batch_size)
        
        # Initialize model
        input_size = X_train.shape[2]
        model = LSTMClassifier(
            input_size=input_size,
            hidden_size=config.hidden_units,
            num_layers=config.num_layers,
            dropout=config.dropout_rate
        ).to(device)
        
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
        
        # Training loop
        best_val_loss = float('inf')
        for epoch in range(config.epochs):
            model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            if X_val is not None:
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        outputs = model(batch_X)
                        val_loss += criterion(outputs, batch_y).item()
                val_loss /= len(val_loader)
                scheduler.step(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(model.state_dict(), os.path.join(self.output_dir, 'lstm_best.pth'))
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{config.epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{config.epochs} - Train Loss: {train_loss:.4f}")
        
        self.models['lstm'] = model
        logger.info("LSTM training complete")
        
        return model
    
    def train_isolation_forest(
        self, 
        X_train: np.ndarray,
        contamination: float = 0.1
    ) -> IsolationForest:
        """
        Train an Isolation Forest for anomaly detection.
        
        Args:
            X_train: Training features (normal traffic only recommended)
            contamination: Expected proportion of outliers
            
        Returns:
            Trained IsolationForest
        """
        logger.info("Training Isolation Forest...")
        
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train)
        
        self.models['isolation_forest'] = model
        logger.info("Isolation Forest training complete")
        
        return model
    
    def evaluate_model(
        self, 
        model_name: str, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate a trained model.
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        if model_name == 'lstm':
            model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_test).to(device)
                outputs = model(X_tensor)
                y_pred = (outputs.cpu().numpy() > 0.5).astype(int).flatten()
                y_proba = outputs.cpu().numpy().flatten()
        elif model_name == 'isolation_forest':
            predictions = model.predict(X_test)
            y_pred = (predictions == -1).astype(int)
            y_proba = -model.score_samples(X_test)
        else:
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        self.metrics[model_name] = metrics
        logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.4f}, AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def save_models(self):
        """Save all trained models."""
        logger.info("Saving models...")
        
        for name, model in self.models.items():
            if name == 'lstm':
                path = os.path.join(self.output_dir, 'lstm_final.pth')
                torch.save(model.state_dict(), path)
            else:
                path = os.path.join(self.output_dir, f'{name}.pkl')
                joblib.dump(model, path)
            logger.info(f"Saved {name} to {path}")
    
    def train_all(self) -> Dict[str, Dict]:
        """
        Train all models and evaluate.
        
        Returns:
            Dictionary of all model metrics
        """
        logger.info("=" * 60)
        logger.info("TRAINING ALL MODELS")
        logger.info("=" * 60)
        
        # Train sklearn models on tabular data
        X_train, X_test, y_train, y_test = self.load_data("tabular")
        
        self.train_random_forest(X_train, y_train)
        self.evaluate_model('random_forest', X_test, y_test)
        
        self.train_xgboost(X_train, y_train)
        if 'xgboost' in self.models:
            self.evaluate_model('xgboost', X_test, y_test)
        
        self.train_isolation_forest(X_train)
        self.evaluate_model('isolation_forest', X_test, y_test)
        
        # Train LSTM on sequence data
        try:
            X_train_seq, X_test_seq, y_train_seq, y_test_seq = self.load_data("sequence")
            self.train_lstm(X_train_seq, y_train_seq, X_test_seq, y_test_seq)
            self.evaluate_model('lstm', X_test_seq, y_test_seq)
        except Exception as e:
            logger.warning(f"LSTM training skipped: {e}")
        
        # Save all models
        self.save_models()
        
        return self.metrics


def train_all_models() -> Dict[str, Dict]:
    """
    Convenience function to train all models.
    
    Returns:
        Dictionary of model metrics
    """
    trainer = ModelTrainer()
    return trainer.train_all()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    metrics = train_all_models()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - RESULTS")
    print("=" * 60)
    for name, m in metrics.items():
        print(f"\n{name}:")
        print(f"  Accuracy: {m['accuracy']:.4f}")
        print(f"  ROC AUC:  {m['roc_auc']:.4f}")
