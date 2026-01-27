"""
Data Preprocessing Module
=========================
Handles data loading, cleaning, and preprocessing for the IDS project.
"""

import os
import sys
import gc
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from typing import List, Optional, Tuple
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import RAW_CSV_DIR, PROCESSED_DIR, DataConfig, ATTACK_LABELS

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Data preprocessing pipeline for the CSE-CIC-IDS2018 dataset.
    
    Handles:
        - Loading and merging CSV files
        - Column name cleaning
        - Missing value handling
        - Label encoding
        - Feature scaling
    """
    
    def __init__(self, config: Optional[DataConfig] = None):
        """
        Initialize the data preprocessor.
        
        Args:
            config: DataConfig object with processing parameters
        """
        self.config = config or DataConfig()
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        logger.info("DataPreprocessor initialized")
    
    def load_csv_files(
        self, 
        data_path: str = None, 
        sample_fraction: float = None
    ) -> pd.DataFrame:
        """
        Load and merge all CSV files from the data directory.
        
        Args:
            data_path: Path to directory containing CSV files
            sample_fraction: Fraction of data to sample (0-1)
            
        Returns:
            Merged DataFrame
        """
        data_path = data_path or str(RAW_CSV_DIR)
        sample_fraction = sample_fraction or self.config.sample_fraction
        
        csv_files = sorted([f for f in os.listdir(data_path) if f.endswith('.csv')])
        logger.info(f"Found {len(csv_files)} CSV files")
        
        if not csv_files:
            raise ValueError(f"No CSV files found in {data_path}")
        
        processed_chunks = []
        total_rows = 0
        
        for csv_file in csv_files:
            file_path = os.path.join(data_path, csv_file)
            logger.info(f"Processing: {csv_file}")
            
            file_chunks = []
            for chunk in pd.read_csv(file_path, chunksize=self.config.chunk_size, low_memory=True):
                # Remove repeated header rows
                if 'Label' in chunk.columns:
                    chunk = chunk[chunk['Label'] != 'Label']
                
                if len(chunk) > 0:
                    sampled = chunk.sample(frac=sample_fraction, random_state=self.config.random_state)
                    sampled['source_file'] = csv_file
                    file_chunks.append(sampled)
                    total_rows += len(sampled)
            
            if file_chunks:
                file_df = pd.concat(file_chunks, ignore_index=True)
                processed_chunks.append(file_df)
                logger.info(f"  Loaded {len(file_df)} rows from {csv_file}")
                del file_chunks
                gc.collect()
        
        logger.info("Merging all files...")
        merged_df = pd.concat(processed_chunks, ignore_index=True)
        del processed_chunks
        gc.collect()
        
        logger.info(f"Final dataset: {merged_df.shape[0]} rows, {merged_df.shape[1]} columns")
        return merged_df
    
    def clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean column names by removing special characters.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with cleaned column names
        """
        logger.info("Cleaning column names...")
        
        new_columns = {}
        for col in df.columns:
            new_col = (col.strip()
                      .replace(' ', '_')
                      .replace('.', '_')
                      .replace('(', '')
                      .replace(')', '')
                      .replace('/', '_'))
            new_columns[col] = new_col
        
        df.rename(columns=new_columns, inplace=True)
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing and infinite values.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with handled missing values
        """
        logger.info("Handling missing values...")
        
        # Replace infinity with NaN
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Fill numeric NaN with median
        for col in numeric_cols:
            if df[col].isna().any():
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill remaining NaN with mode or 'Unknown'
        for col in df.columns:
            if df[col].isna().any():
                if df[col].dtype == 'object':
                    df[col].fillna('Unknown', inplace=True)
                else:
                    df[col].fillna(0, inplace=True)
        
        logger.info(f"Missing values handled. Remaining NaN: {df.isna().sum().sum()}")
        return df
    
    def encode_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode attack labels to numeric values.
        
        Args:
            df: Input DataFrame with 'Label' column
            
        Returns:
            DataFrame with encoded labels
        """
        logger.info("Encoding labels...")
        
        if 'Label' not in df.columns:
            logger.warning("No 'Label' column found")
            return df
        
        # Create binary attack label
        df['is_attack'] = (~df['Label'].isin(['BENIGN', 'Benign'])).astype(int)
        
        # Create numeric label encoding
        df['Label_encoded'] = df['Label'].map(ATTACK_LABELS)
        df['Label_encoded'].fillna(-1, inplace=True)
        df['Label_encoded'] = df['Label_encoded'].astype(int)
        
        attack_count = df['is_attack'].sum()
        benign_count = len(df) - attack_count
        logger.info(f"Labels encoded: {benign_count} benign, {attack_count} attacks")
        
        return df
    
    def scale_features(
        self, 
        df: pd.DataFrame, 
        exclude_cols: List[str] = None
    ) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        Scale numeric features using StandardScaler.
        
        Args:
            df: Input DataFrame
            exclude_cols: Columns to exclude from scaling
            
        Returns:
            Tuple of (scaled DataFrame, fitted scaler)
        """
        logger.info("Scaling features...")
        
        exclude_cols = exclude_cols or ['is_attack', 'Label', 'Label_encoded', 'source_file', 'Timestamp', 'timestamp']
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c not in exclude_cols]
        
        df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        
        logger.info(f"Scaled {len(feature_cols)} features")
        return df, self.scaler
    
    def preprocess_pipeline(
        self, 
        data_path: str = None, 
        save: bool = True
    ) -> pd.DataFrame:
        """
        Run the complete preprocessing pipeline.
        
        Args:
            data_path: Path to raw CSV files
            save: Whether to save the processed data
            
        Returns:
            Preprocessed DataFrame
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Load data
        df = self.load_csv_files(data_path)
        
        # Clean column names
        df = self.clean_column_names(df)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Remove duplicates
        initial_rows = len(df)
        df.drop_duplicates(inplace=True)
        logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
        
        # Encode labels
        df = self.encode_labels(df)
        
        # Scale features
        df, scaler = self.scale_features(df)
        
        # Save processed data
        if save:
            output_path = os.path.join(PROCESSED_DIR, 'cleaned_features.parquet')
            df.to_parquet(output_path, index=False)
            logger.info(f"Saved processed data to {output_path}")
            
            import joblib
            scaler_path = os.path.join(PROCESSED_DIR, 'scaler.pkl')
            joblib.dump(scaler, scaler_path)
            logger.info(f"Saved scaler to {scaler_path}")
        
        logger.info("Preprocessing pipeline complete")
        return df


def preprocess_data(sample_fraction: float = 0.1) -> pd.DataFrame:
    """
    Convenience function to run preprocessing.
    
    Args:
        sample_fraction: Fraction of data to sample
        
    Returns:
        Preprocessed DataFrame
    """
    config = DataConfig(sample_fraction=sample_fraction)
    preprocessor = DataPreprocessor(config)
    return preprocessor.preprocess_pipeline()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = preprocess_data()
    print(f"\nProcessed data shape: {df.shape}")
