"""
Financial metrics module for portfolio analysis.
"""

import pandas as pd
import numpy as np
from typing import Optional


class FinancialMetrics:
    """Calculate financial metrics and performance indicators."""
    
    def __init__(self, data: pd.DataFrame, risk_free_rate: float = 0.02):
        """
        Initialize the financial metrics calculator.
        
        Args:
            data: DataFrame with stock price data
            risk_free_rate: Annual risk-free rate (default: 2%)
        """
        self.data = data.copy()
        self.risk_free_rate = risk_free_rate
    
    def calculate_returns(self, column: str = 'Close') -> pd.Series:
        """
        Calculate daily returns.
        
        Args:
            column: Column to calculate returns on
            
        Returns:
            Series with daily returns
        """
        return self.data[column].pct_change()
    
    def calculate_log_returns(self, column: str = 'Close') -> pd.Series:
        """
        Calculate logarithmic returns.
        
        Args:
            column: Column to calculate log returns on
            
        Returns:
            Series with log returns
        """
        return np.log(self.data[column] / self.data[column].shift(1))
    
    def calculate_cumulative_returns(self, column: str = 'Close') -> pd.Series:
        """
        Calculate cumulative returns.
        
        Args:
            column: Column to calculate cumulative returns on
            
        Returns:
            Series with cumulative returns
        """
        returns = self.calculate_returns(column)
        return (1 + returns).cumprod() - 1
    
    def calculate_volatility(
        self, 
        column: str = 'Close', 
        window: int = 30,
        annualize: bool = True
    ) -> pd.Series:
        """
        Calculate rolling volatility.
        
        Args:
            column: Column to calculate volatility on
            window: Rolling window size
            annualize: Whether to annualize volatility
            
        Returns:
            Series with volatility
        """
        returns = self.calculate_returns(column)
        volatility = returns.rolling(window=window).std()
        
        if annualize:
            volatility = volatility * np.sqrt(252)  # Assuming 252 trading days
        
        return volatility
    
    def calculate_sharpe_ratio(
        self, 
        column: str = 'Close',
        window: Optional[int] = None
    ) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            column: Column to calculate Sharpe ratio on
            window: Optional rolling window (if None, calculates for entire period)
            
        Returns:
            Sharpe ratio (or Series if window is specified)
        """
        returns = self.calculate_returns(column)
        
        if window:
            excess_returns = returns - (self.risk_free_rate / 252)
            sharpe = (excess_returns.rolling(window=window).mean() / 
                     returns.rolling(window=window).std()) * np.sqrt(252)
            return sharpe
        else:
            excess_return = returns.mean() - (self.risk_free_rate / 252)
            return (excess_return / returns.std()) * np.sqrt(252)
    
    def calculate_sortino_ratio(
        self, 
        column: str = 'Close',
        target_return: float = 0.0
    ) -> float:
        """
        Calculate Sortino ratio (focuses on downside volatility).
        
        Args:
            column: Column to calculate Sortino ratio on
            target_return: Target return threshold
            
        Returns:
            Sortino ratio
        """
        returns = self.calculate_returns(column)
        excess_return = returns.mean() - target_return
        
        # Calculate downside deviation
        downside_returns = returns[returns < target_return]
        downside_std = downside_returns.std()
        
        if downside_std == 0:
            return np.inf
        
        return (excess_return / downside_std) * np.sqrt(252)
    
    def calculate_max_drawdown(self, column: str = 'Close') -> dict:
        """
        Calculate maximum drawdown.
        
        Args:
            column: Column to calculate max drawdown on
            
        Returns:
            Dictionary with max drawdown info
        """
        cumulative = (1 + self.calculate_returns(column)).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        max_dd = drawdown.min()
        max_dd_date = drawdown.idxmin()
        
        return {
            'max_drawdown': max_dd,
            'max_drawdown_date': max_dd_date,
            'drawdown_series': drawdown
        }
    
    def calculate_beta(
        self, 
        market_returns: pd.Series,
        column: str = 'Close'
    ) -> float:
        """
        Calculate beta relative to market.
        
        Args:
            market_returns: Market returns series
            column: Column to calculate beta on
            
        Returns:
            Beta value
        """
        stock_returns = self.calculate_returns(column)
        
        # Align the series
        aligned_data = pd.DataFrame({
            'stock': stock_returns,
            'market': market_returns
        }).dropna()
        
        covariance = aligned_data['stock'].cov(aligned_data['market'])
        market_variance = aligned_data['market'].var()
        
        return covariance / market_variance
    
    def calculate_alpha(
        self,
        market_returns: pd.Series,
        column: str = 'Close'
    ) -> float:
        """
        Calculate alpha (excess return over market).
        
        Args:
            market_returns: Market returns series
            column: Column to calculate alpha on
            
        Returns:
            Alpha value (annualized)
        """
        stock_returns = self.calculate_returns(column)
        beta = self.calculate_beta(market_returns, column)
        
        # Align the series
        aligned_data = pd.DataFrame({
            'stock': stock_returns,
            'market': market_returns
        }).dropna()
        
        stock_mean_return = aligned_data['stock'].mean() * 252
        market_mean_return = aligned_data['market'].mean() * 252
        
        alpha = stock_mean_return - (self.risk_free_rate + beta * (market_mean_return - self.risk_free_rate))
        
        return alpha
    
    def get_performance_summary(self, column: str = 'Close') -> dict:
        """
        Get comprehensive performance summary.
        
        Args:
            column: Column to analyze
            
        Returns:
            Dictionary with performance metrics
        """
        returns = self.calculate_returns(column)
        cumulative_return = self.calculate_cumulative_returns(column).iloc[-1]
        max_dd_info = self.calculate_max_drawdown(column)
        
        return {
            'total_return': cumulative_return,
            'annualized_return': (1 + cumulative_return) ** (252 / len(returns)) - 1,
            'volatility': returns.std() * np.sqrt(252),
            'sharpe_ratio': self.calculate_sharpe_ratio(column),
            'sortino_ratio': self.calculate_sortino_ratio(column),
            'max_drawdown': max_dd_info['max_drawdown'],
            'max_drawdown_date': max_dd_info['max_drawdown_date'],
            'best_day': returns.max(),
            'worst_day': returns.min(),
            'positive_days': (returns > 0).sum(),
            'negative_days': (returns < 0).sum(),
            'win_rate': (returns > 0).sum() / len(returns)
        }
