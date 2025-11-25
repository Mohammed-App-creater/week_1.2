"""
Unit tests for technical_indicators module.
"""

import pytest
import pandas as pd
import numpy as np
from src.technical_indicators import TechnicalIndicators


@pytest.fixture
def sample_stock_data():
    """Create sample stock data for testing."""
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    np.random.seed(42)
    
    # Generate realistic OHLCV data
    close_prices = 100 + np.cumsum(np.random.randn(100) * 2)
    
    data = pd.DataFrame({
        'Open': close_prices + np.random.randn(100) * 0.5,
        'High': close_prices + np.abs(np.random.randn(100) * 1),
        'Low': close_prices - np.abs(np.random.randn(100) * 1),
        'Close': close_prices,
        'Volume': np.random.randint(1000000, 10000000, 100)
    }, index=dates)
    
    return data


def test_technical_indicators_init(sample_stock_data):
    """Test TechnicalIndicators initialization."""
    ti = TechnicalIndicators(sample_stock_data)
    assert ti.data is not None
    assert len(ti.data) == 100


def test_add_sma(sample_stock_data):
    """Test SMA calculation."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_sma(period=20)
    
    assert 'SMA_20' in result.columns
    assert result['SMA_20'].notna().sum() > 0


def test_add_ema(sample_stock_data):
    """Test EMA calculation."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_ema(period=20)
    
    assert 'EMA_20' in result.columns
    assert result['EMA_20'].notna().sum() > 0


def test_add_rsi(sample_stock_data):
    """Test RSI calculation."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_rsi(period=14)
    
    assert 'RSI_14' in result.columns
    # RSI should be between 0 and 100
    rsi_values = result['RSI_14'].dropna()
    assert (rsi_values >= 0).all() and (rsi_values <= 100).all()


def test_add_macd(sample_stock_data):
    """Test MACD calculation."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_macd()
    
    assert 'MACD' in result.columns
    assert 'MACD_Signal' in result.columns
    assert 'MACD_Hist' in result.columns


def test_add_bollinger_bands(sample_stock_data):
    """Test Bollinger Bands calculation."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_bollinger_bands()
    
    assert 'BB_Upper' in result.columns
    assert 'BB_Middle' in result.columns
    assert 'BB_Lower' in result.columns
    
    # Upper band should be above lower band
    valid_data = result[['BB_Upper', 'BB_Lower']].dropna()
    assert (valid_data['BB_Upper'] > valid_data['BB_Lower']).all()


def test_add_atr(sample_stock_data):
    """Test ATR calculation."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_atr(period=14)
    
    assert 'ATR_14' in result.columns
    # ATR should be positive
    atr_values = result['ATR_14'].dropna()
    assert (atr_values > 0).all()


def test_add_stochastic(sample_stock_data):
    """Test Stochastic oscillator calculation."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_stochastic()
    
    assert 'Stoch_K' in result.columns
    assert 'Stoch_D' in result.columns
    
    # Stochastic should be between 0 and 100
    stoch_k = result['Stoch_K'].dropna()
    assert (stoch_k >= 0).all() and (stoch_k <= 100).all()


def test_add_all_indicators(sample_stock_data):
    """Test adding all indicators at once."""
    ti = TechnicalIndicators(sample_stock_data)
    result = ti.add_all_indicators()
    
    # Check that multiple indicators were added
    expected_indicators = ['SMA_20', 'SMA_50', 'EMA_12', 'RSI_14', 'MACD', 'BB_Upper']
    for indicator in expected_indicators:
        assert indicator in result.columns


def test_invalid_data():
    """Test that invalid data raises error."""
    invalid_data = pd.DataFrame({'A': [1, 2, 3]})
    
    with pytest.raises(ValueError, match="Missing required columns"):
        TechnicalIndicators(invalid_data)
