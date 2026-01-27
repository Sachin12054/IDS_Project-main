"""
Model Architectures
===================
Neural network architectures for the IDS project.
"""

import torch
import torch.nn as nn
from typing import Tuple


class LSTMClassifier(nn.Module):
    """
    LSTM-based classifier for intrusion detection.
    
    Architecture:
        - Bidirectional LSTM layers
        - Batch normalization
        - Fully connected layers with dropout
        - Sigmoid output for binary classification
    """
    
    def __init__(
        self, 
        input_size: int, 
        hidden_size: int = 64, 
        num_layers: int = 2, 
        dropout: float = 0.2,
        bidirectional: bool = True
    ):
        """
        Initialize the LSTM classifier.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
        """
        super(LSTMClassifier, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Output layers
        lstm_output_size = hidden_size * self.num_directions
        self.batch_norm = nn.BatchNorm1d(lstm_output_size)
        
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len, features)
            
        Returns:
            Output tensor of shape (batch, 1)
        """
        # LSTM forward
        lstm_out, _ = self.lstm(x)
        
        # Take last time step
        out = lstm_out[:, -1, :]
        
        # Batch norm and FC layers
        out = self.batch_norm(out)
        out = self.fc(out)
        
        return out


class SimpleLSTM(nn.Module):
    """
    Simplified LSTM for quick inference.
    
    Used in the dashboard for real-time predictions.
    """
    
    def __init__(self, input_dim: int, hidden: int = 64):
        """
        Initialize the simple LSTM.
        
        Args:
            input_dim: Number of input features
            hidden: Number of hidden units
        """
        super(SimpleLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_dim, 
            hidden, 
            num_layers=2, 
            batch_first=True, 
            dropout=0.2
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2)  # 2 classes: benign, attack
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, features) or (batch, seq, features)
            
        Returns:
            Output logits of shape (batch, 2)
        """
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # Add sequence dimension
        
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class Autoencoder(nn.Module):
    """
    Autoencoder for anomaly detection.
    
    Learns to reconstruct normal traffic patterns.
    Anomalies have high reconstruction error.
    """
    
    def __init__(
        self, 
        input_dim: int, 
        encoding_dim: int = 32,
        hidden_dims: Tuple[int, ...] = (64, 48)
    ):
        """
        Initialize the autoencoder.
        
        Args:
            input_dim: Number of input features
            encoding_dim: Dimension of the encoding layer
            hidden_dims: Dimensions of hidden layers
        """
        super(Autoencoder, self).__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, dim),
                nn.ReLU(),
                nn.BatchNorm1d(dim)
            ])
            prev_dim = dim
        encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = encoding_dim
        for dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, dim),
                nn.ReLU(),
                nn.BatchNorm1d(dim)
            ])
            prev_dim = dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (reconstructed output, encoding)
        """
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded
    
    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute reconstruction error for anomaly detection.
        
        Args:
            x: Input tensor
            
        Returns:
            MSE reconstruction error per sample
        """
        reconstructed, _ = self.forward(x)
        return torch.mean((x - reconstructed) ** 2, dim=1)
