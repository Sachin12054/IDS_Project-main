"""
Test Model Architectures
"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_lstm_classifier():
    """Test LSTM classifier architecture."""
    from src.models.architectures import LSTMClassifier
    
    model = LSTMClassifier(input_size=10, hidden_size=32, num_layers=2)
    
    # Test forward pass
    batch_size = 4
    seq_len = 30
    features = 10
    
    x = torch.randn(batch_size, seq_len, features)
    output = model(x)
    
    assert output.shape == (batch_size, 1)
    assert torch.all(output >= 0) and torch.all(output <= 1)  # Sigmoid output


def test_simple_lstm():
    """Test SimpleLSTM for inference."""
    from src.models.architectures import SimpleLSTM
    
    model = SimpleLSTM(input_dim=20, hidden=32)
    
    # Test with 2D input (batch, features)
    x_2d = torch.randn(4, 20)
    output = model(x_2d)
    assert output.shape == (4, 2)  # 2 classes
    
    # Test with 3D input (batch, seq, features)
    x_3d = torch.randn(4, 10, 20)
    output = model(x_3d)
    assert output.shape == (4, 2)


def test_autoencoder():
    """Test Autoencoder architecture."""
    from src.models.architectures import Autoencoder
    
    model = Autoencoder(input_dim=50, encoding_dim=16)
    
    x = torch.randn(8, 50)
    reconstructed, encoded = model(x)
    
    assert reconstructed.shape == x.shape
    assert encoded.shape == (8, 16)
    
    # Test reconstruction error
    error = model.reconstruction_error(x)
    assert error.shape == (8,)
