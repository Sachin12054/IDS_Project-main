"""
Test Utility Functions
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_format_number():
    """Test number formatting."""
    from src.utils import format_number
    
    assert format_number(1000) == "1,000"
    assert format_number(1234567) == "1,234,567"
    assert format_number(3.14159, decimals=2) == "3.14"


def test_timestamp_str():
    """Test timestamp string generation."""
    from src.utils import timestamp_str
    
    ts = timestamp_str()
    assert len(ts) == 15  # YYYYMMDD_HHMMSS
    assert '_' in ts


def test_clean_dataframe():
    """Test DataFrame cleaning."""
    from src.utils import clean_dataframe
    
    df = pd.DataFrame({
        'a': [1, 2, np.inf, 4],
        'b': [1.0, np.nan, 3.0, 4.0],
        'c': ['x', None, 'z', 'w']
    })
    
    cleaned = clean_dataframe(df)
    
    assert not np.isinf(cleaned['a']).any()
    assert not cleaned['b'].isna().any()
    assert not cleaned['c'].isna().any()


def test_save_load_json(tmp_path):
    """Test JSON save/load."""
    from src.utils import save_json, load_json
    
    data = {'key': 'value', 'number': 42}
    filepath = tmp_path / 'test.json'
    
    save_json(data, str(filepath))
    loaded = load_json(str(filepath))
    
    assert loaded == data
