"""
Time Series Feature Engineering Module
======================================
Creates time-series features and sequences for deep learning models.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple, Optional
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import PROCESSED_DIR, TIMESERIES_DIR, LSTMConfig

logger = logging.getLogger(__name__)


class TimeSeriesFeatureEngineer:
    """
    Time series feature engineering for IDS.
    
    Creates:
        - Temporal features (hour, day, cyclical encoding)
        - Rolling window statistics
        - Lag features
        - LSTM sequences
    """
    
    def __init__(self, config: Optional[LSTMConfig] = None):
        """
        Initialize the feature engineer.
        
        Args:
            config: LSTMConfig with sequence parameters
        """
        self.config = config or LSTMConfig()
        self.scaler = MinMaxScaler()
        
        os.makedirs(TIMESERIES_DIR, exist_ok=True)
        logger.info("TimeSeriesFeatureEngineer initialized")
    
    def load_processed_data(
        self, 
        filename: str = "cleaned_features.parquet",
        sample_size: Optional[int] = 200000
    ) -> pd.DataFrame:
        """
        Load processed data with optional sampling.
        
        Args:
            filename: Name of the parquet file
            sample_size: Maximum number of rows to load
            
        Returns:
            DataFrame with processed data
        """
        data_path = os.path.join(PROCESSED_DIR, filename)
        logger.info(f"Loading data from {data_path}")
        
        df = pd.read_parquet(data_path)
        logger.info(f"Full data shape: {df.shape}")
        
        if sample_size and len(df) > sample_size:
            # Stratified sampling if labels exist
            if 'is_attack' in df.columns:
                attack_ratio = df['is_attack'].mean()
                n_attack = int(sample_size * attack_ratio)
                n_benign = sample_size - n_attack
                
                attack_samples = df[df['is_attack'] == 1].sample(
                    n=min(n_attack, (df['is_attack'] == 1).sum()), 
                    random_state=42
                )
                benign_samples = df[df['is_attack'] == 0].sample(
                    n=min(n_benign, (df['is_attack'] == 0).sum()), 
                    random_state=42
                )
                df = pd.concat([attack_samples, benign_samples]).sort_index()
            else:
                df = df.sample(n=sample_size, random_state=42)
            
            logger.info(f"Sampled data shape: {df.shape}")
        
        return df
    
    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add temporal features based on row order.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with temporal features
        """
        logger.info("Adding temporal features...")
        
        df = df.copy()
        df['timestamp'] = pd.to_datetime('2018-02-14') + pd.to_timedelta(df.index, unit='s')
        
        # Time-based features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        logger.info("Temporal features added")
        return df
    
    def create_rolling_statistics(
        self, 
        df: pd.DataFrame, 
        windows: List[int] = [5, 10],
        n_features: int = 5
    ) -> pd.DataFrame:
        """
        Create rolling window statistics.
        
        Args:
            df: Input DataFrame
            windows: Window sizes for rolling statistics
            n_features: Number of features to compute rolling stats for
            
        Returns:
            DataFrame with rolling statistics
        """
        logger.info("Creating rolling statistics...")
        
        exclude_cols = [
            'is_attack', 'timestamp', 'hour', 'day_of_week', 'is_weekend', 
            'is_business_hours', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 
            'Label_encoded', 'Label', 'source_file'
        ]
        
        feature_cols = [
            col for col in df.columns 
            if col not in exclude_cols and df[col].dtype in ['int64', 'float64']
        ]
        
        # Use top N features
        key_features = feature_cols[:n_features]
        
        new_cols = {}
        for feature in key_features:
            for window in windows:
                new_cols[f'{feature}_rolling_mean_{window}'] = (
                    df[feature].rolling(window=window, min_periods=1).mean()
                )
                new_cols[f'{feature}_rolling_std_{window}'] = (
                    df[feature].rolling(window=window, min_periods=1).std()
                )
        
        # Concat all at once
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        
        # Fill NaN from rolling operations
        df.fillna(0, inplace=True)
        
        logger.info(f"Created {len(new_cols)} rolling features")
        return df
    
    def create_lag_features(
        self, 
        df: pd.DataFrame, 
        lags: List[int] = [1, 3, 5],
        n_features: int = 5
    ) -> pd.DataFrame:
        """
        Create lag features.
        
        Args:
            df: Input DataFrame
            lags: Lag values to create
            n_features: Number of features to create lags for
            
        Returns:
            DataFrame with lag features
        """
        logger.info("Creating lag features...")
        
        exclude_cols = [
            'is_attack', 'timestamp', 'hour', 'day_of_week', 'is_weekend',
            'is_business_hours', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'Label_encoded', 'Label', 'source_file'
        ]
        
        feature_cols = [
            col for col in df.columns 
            if col not in exclude_cols 
            and df[col].dtype in ['int64', 'float64']
            and 'rolling' not in col
        ]
        
        key_features = feature_cols[:n_features]
        
        new_cols = {}
        for feature in key_features:
            for lag in lags:
                new_cols[f'{feature}_lag_{lag}'] = df[feature].shift(lag)
                new_cols[f'{feature}_diff_{lag}'] = df[feature].diff(lag)
        
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        df.fillna(0, inplace=True)
        
        logger.info(f"Created {len(new_cols)} lag features")
        return df
    
    def create_sequences(
        self, 
        df: pd.DataFrame,
        sequence_length: int = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM input.
        
        Args:
            df: Input DataFrame with features
            sequence_length: Length of each sequence
            
        Returns:
            Tuple of (sequences, labels)
        """
        sequence_length = sequence_length or self.config.sequence_length
        logger.info(f"Creating sequences of length {sequence_length}...")
        
        exclude_cols = [
            'is_attack', 'timestamp', 'Label', 'Label_encoded', 'source_file',
            'hour', 'day_of_week', 'is_weekend', 'is_business_hours'
        ]
        
        feature_cols = [
            col for col in df.columns 
            if col not in exclude_cols and df[col].dtype in ['int64', 'float64']
        ]
        
        features = df[feature_cols].values
        labels = df['is_attack'].values if 'is_attack' in df.columns else np.zeros(len(df))
        
        # Scale features
        features = self.scaler.fit_transform(features)
        
        # Create sequences
        X, y = [], []
        for i in range(len(features) - sequence_length):
            X.append(features[i:i + sequence_length])
            y.append(labels[i + sequence_length])
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Created {len(X)} sequences with shape {X.shape}")
        return X, y
    
    def engineer_features(
        self, 
        save: bool = True
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Run the complete feature engineering pipeline.
        
        Args:
            save: Whether to save the output
            
        Returns:
            Tuple of (DataFrame, sequences, labels)
        """
        logger.info("Starting feature engineering pipeline...")
        
        # Load data
        df = self.load_processed_data()
        
        # Add features
        df = self.add_temporal_features(df)
        df = self.create_rolling_statistics(df)
        df = self.create_lag_features(df)
        
        # Create sequences
        X, y = self.create_sequences(df)
        
        if save:
            # Save enhanced DataFrame
            output_path = os.path.join(TIMESERIES_DIR, 'time_series_features.parquet')
            df.to_parquet(output_path, index=False)
            logger.info(f"Saved features to {output_path}")
            
            # Save sequences
            sequences_path = os.path.join(TIMESERIES_DIR, 'lstm_sequences.npz')
            np.savez(sequences_path, X=X, y=y)
            logger.info(f"Saved sequences to {sequences_path}")
        
        logger.info("Feature engineering complete")
        return df, X, y


def engineer_time_series_features() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Convenience function to run feature engineering.
    
    Returns:
        Tuple of (DataFrame, sequences, labels)
    """
    engineer = TimeSeriesFeatureEngineer()
    return engineer.engineer_features()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df, X, y = engineer_time_series_features()
    print(f"\nFeatures shape: {df.shape}")
    print(f"Sequences shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
