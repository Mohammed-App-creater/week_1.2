"""
Unit tests for correlation_analyzer module.
"""

import pytest
import pandas as pd
import numpy as np
from src.correlation_analyzer import CorrelationAnalyzer


@pytest.fixture
def sample_news_data():
    """Create sample news data."""
    dates = pd.date_range('2024-01-01', periods=20, freq='D')
    return pd.DataFrame({
        'date': dates,
        'headline': ['News ' + str(i) for i in range(20)],
        'avg_sentiment': np.random.randn(20) * 0.3
    })


@pytest.fixture
def sample_stock_data():
    """Create sample stock data."""
    dates = pd.date_range('2024-01-01', periods=20, freq='D')
    prices = 100 + np.cumsum(np.random.randn(20) * 2)
    
    return pd.DataFrame({
        'Date': dates,
        'Open': prices + np.random.randn(20) * 0.5,
        'High': prices + np.abs(np.random.randn(20)),
        'Low': prices - np.abs(np.random.randn(20)),
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 20)
    })


def test_correlation_analyzer_init(sample_news_data, sample_stock_data):
    """Test CorrelationAnalyzer initialization."""
    ca = CorrelationAnalyzer(sample_news_data, sample_stock_data)
    assert ca.news_df is not None
    assert ca.stock_df is not None


def test_normalize_dates(sample_news_data, sample_stock_data):
    """Test date normalization."""
    ca = CorrelationAnalyzer(sample_news_data, sample_stock_data)
    news_df, stock_df = ca.normalize_dates()
    
    assert 'date_normalized' in news_df.columns
    assert 'date_normalized' in stock_df.columns


def test_calculate_daily_returns(sample_news_data, sample_stock_data):
    """Test daily returns calculation."""
    ca = CorrelationAnalyzer(sample_news_data, sample_stock_data)
    stock_df = ca.calculate_daily_returns()
    
    assert 'daily_return' in stock_df.columns
    assert 'daily_return_pct' in stock_df.columns
    
    # First return should be NaN
    assert pd.isna(stock_df['daily_return'].iloc[0])


def test_merge_datasets(sample_news_data, sample_stock_data):
    """Test dataset merging."""
    ca = CorrelationAnalyzer(sample_news_data, sample_stock_data)
    ca.normalize_dates()
    merged = ca.merge_datasets()
    
    assert merged is not None
    assert len(merged) > 0
    assert 'avg_sentiment' in merged.columns
    assert 'daily_return' in merged.columns


def test_calculate_correlation(sample_news_data, sample_stock_data):
    """Test correlation calculation."""
    ca = CorrelationAnalyzer(sample_news_data, sample_stock_data)
    ca.normalize_dates()
    ca.merge_datasets()
    
    result = ca.calculate_correlation()
    
    assert 'correlation' in result
    assert 'p_value' in result
    assert 'n_samples' in result
    assert 'significant' in result
    assert 'strength' in result
    
    # Correlation should be between -1 and 1
    if not np.isnan(result['correlation']):
        assert -1 <= result['correlation'] <= 1


def test_calculate_lagged_correlation(sample_news_data, sample_stock_data):
    """Test lagged correlation calculation."""
    ca = CorrelationAnalyzer(sample_news_data, sample_stock_data)
    ca.normalize_dates()
    ca.merge_datasets()
    
    lagged = ca.calculate_lagged_correlation(max_lag=3)
    
    assert len(lagged) == 4  # 0, 1, 2, 3 lags
    assert 'lag' in lagged.columns
    assert 'correlation' in lagged.columns
    assert 'p_value' in lagged.columns


def test_interpret_correlation():
    """Test correlation interpretation."""
    ca = CorrelationAnalyzer(pd.DataFrame(), pd.DataFrame())
    
    assert 'strong' in ca._interpret_correlation(0.8)
    assert 'moderate' in ca._interpret_correlation(0.5)
    assert 'weak' in ca._interpret_correlation(0.3)
    assert 'very weak' in ca._interpret_correlation(0.1)
    
    assert 'positive' in ca._interpret_correlation(0.5)
    assert 'negative' in ca._interpret_correlation(-0.5)


def test_get_correlation_summary(sample_news_data, sample_stock_data):
    """Test comprehensive correlation summary."""
    ca = CorrelationAnalyzer(sample_news_data, sample_stock_data)
    ca.normalize_dates()
    ca.merge_datasets()
    
    summary = ca.get_correlation_summary()
    
    assert 'pearson' in summary
    assert 'spearman' in summary
    assert 'lagged_correlations' in summary
    assert 'data_summary' in summary
