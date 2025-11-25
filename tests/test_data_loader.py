"""
Unit tests for data_loader module.
"""

import pytest
import pandas as pd
from src.data_loader import NewsDataLoader


def test_news_data_loader_init():
    """Test NewsDataLoader initialization."""
    loader = NewsDataLoader()
    assert loader.data_path is None
    assert loader.data is None
    
    loader_with_path = NewsDataLoader("test.csv")
    assert loader_with_path.data_path == "test.csv"


def test_load_data_no_path():
    """Test that load_data raises error when no path is provided."""
    loader = NewsDataLoader()
    with pytest.raises(ValueError, match="No data path provided"):
        loader.load_data()


def test_get_basic_info_no_data():
    """Test that get_basic_info raises error when no data is loaded."""
    loader = NewsDataLoader()
    with pytest.raises(ValueError, match="No data loaded"):
        loader.get_basic_info()


def test_get_basic_info_with_data():
    """Test get_basic_info with sample data."""
    loader = NewsDataLoader()
    # Create sample data
    sample_data = pd.DataFrame({
        'headline': ['Test headline 1', 'Test headline 2'],
        'publisher': ['Publisher A', 'Publisher B'],
        'date': ['2024-01-01', '2024-01-02']
    })
    loader.data = sample_data
    
    info = loader.get_basic_info()
    
    assert info['num_rows'] == 2
    assert info['num_columns'] == 3
    assert 'headline' in info['columns']
    assert 'publisher' in info['columns']
    assert 'date' in info['columns']
    assert info['memory_usage'] > 0
