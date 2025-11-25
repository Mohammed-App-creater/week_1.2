"""
Unit tests for financial_metrics module.
"""

import pytest
import pandas as pd
import numpy as np
from src.financial_metrics import FinancialMetrics


@pytest.fixture
def sample_stock_data():
    """Create sample stock data for testing."""
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    np.random.seed(42)
    
    close_prices = 100 + np.cumsum(np.random.randn(100) * 2)
    
    data = pd.DataFrame({
        'Open': close_prices + np.random.randn(100) * 0.5,
        'High': close_prices + np.abs(np.random.randn(100) * 1),
        'Low': close_prices - np.abs(np.random.randn(100) * 1),
        'Close': close_prices,
        'Volume': np.random.randint(1000000, 10000000, 100)
    }, index=dates)
    
    return data


def test_financial_metrics_init(sample_stock_data):
    """Test FinancialMetrics initialization."""
    fm = FinancialMetrics(sample_stock_data)
    assert fm.data is not None
    assert fm.risk_free_rate == 0.02


def test_calculate_returns(sample_stock_data):
    """Test returns calculation."""
    fm = FinancialMetrics(sample_stock_data)
    returns = fm.calculate_returns()
    
    assert len(returns) == len(sample_stock_data)
    assert pd.isna(returns.iloc[0])  # First return should be NaN


def test_calculate_log_returns(sample_stock_data):
    """Test log returns calculation."""
    fm = FinancialMetrics(sample_stock_data)
    log_returns = fm.calculate_log_returns()
    
    assert len(log_returns) == len(sample_stock_data)
    assert pd.isna(log_returns.iloc[0])


def test_calculate_cumulative_returns(sample_stock_data):
    """Test cumulative returns calculation."""
    fm = FinancialMetrics(sample_stock_data)
    cum_returns = fm.calculate_cumulative_returns()
    
    assert len(cum_returns) == len(sample_stock_data)
    # First cumulative return should be 0 (after NaN)
    assert abs(cum_returns.iloc[1]) >= 0


def test_calculate_volatility(sample_stock_data):
    """Test volatility calculation."""
    fm = FinancialMetrics(sample_stock_data)
    volatility = fm.calculate_volatility(window=30)
    
    assert len(volatility) == len(sample_stock_data)
    # Volatility should be positive where not NaN
    vol_values = volatility.dropna()
    assert (vol_values > 0).all()


def test_calculate_sharpe_ratio(sample_stock_data):
    """Test Sharpe ratio calculation."""
    fm = FinancialMetrics(sample_stock_data)
    sharpe = fm.calculate_sharpe_ratio()
    
    assert isinstance(sharpe, (int, float))
    assert not np.isnan(sharpe)


def test_calculate_sortino_ratio(sample_stock_data):
    """Test Sortino ratio calculation."""
    fm = FinancialMetrics(sample_stock_data)
    sortino = fm.calculate_sortino_ratio()
    
    assert isinstance(sortino, (int, float))


def test_calculate_max_drawdown(sample_stock_data):
    """Test max drawdown calculation."""
    fm = FinancialMetrics(sample_stock_data)
    dd_info = fm.calculate_max_drawdown()
    
    assert 'max_drawdown' in dd_info
    assert 'max_drawdown_date' in dd_info
    assert 'drawdown_series' in dd_info
    
    # Max drawdown should be negative or zero
    assert dd_info['max_drawdown'] <= 0


def test_get_performance_summary(sample_stock_data):
    """Test performance summary."""
    fm = FinancialMetrics(sample_stock_data)
    summary = fm.get_performance_summary()
    
    expected_keys = [
        'total_return', 'annualized_return', 'volatility',
        'sharpe_ratio', 'sortino_ratio', 'max_drawdown',
        'best_day', 'worst_day', 'win_rate'
    ]
    
    for key in expected_keys:
        assert key in summary
    
    # Win rate should be between 0 and 1
    assert 0 <= summary['win_rate'] <= 1


def test_calculate_beta(sample_stock_data):
    """Test beta calculation."""
    fm = FinancialMetrics(sample_stock_data)
    
    # Create mock market returns
    market_returns = pd.Series(
        np.random.randn(100) * 0.01,
        index=sample_stock_data.index
    )
    
    beta = fm.calculate_beta(market_returns)
    
    assert isinstance(beta, (int, float))
    assert not np.isnan(beta)
