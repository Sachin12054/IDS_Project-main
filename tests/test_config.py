"""
Test Configuration Module
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_config_import():
    """Test that config can be imported."""
    from config import PATHS, PROJECT_ROOT
    assert PROJECT_ROOT.exists()


def test_paths_exist():
    """Test that path configurations are valid."""
    from config import PATHS
    
    # These should be Path objects
    assert hasattr(PATHS['data'], 'exists')
    assert hasattr(PATHS['models'], 'exists')


def test_model_configs():
    """Test model configuration classes."""
    from config import LSTMConfig, RandomForestConfig
    
    lstm = LSTMConfig()
    assert lstm.hidden_units == 64
    assert lstm.num_layers == 2
    
    rf = RandomForestConfig()
    assert rf.n_estimators == 100


def test_attack_labels():
    """Test attack label mapping."""
    from config import ATTACK_LABELS
    
    assert ATTACK_LABELS['BENIGN'] == 0
    assert ATTACK_LABELS['Benign'] == 0
    assert 'DoS Hulk' in ATTACK_LABELS
