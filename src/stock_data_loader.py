"""
Stock data loader module for financial analysis.
"""

import pandas as pd
import yfinance as yf
from typing import Optional, List
from datetime import datetime, timedelta


class StockDataLoader:
    """Load and prepare stock price data for analysis."""
    
    def __init__(self, ticker: str):
        """
        Initialize the stock data loader.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'TSLA')
        """
        self.ticker = ticker
        self.data = None
    
    def load_data(
        self, 
        start_date: Optional[str] = None, 
        end_date: Optional[str] = None,
        period: str = "1y"
    ) -> pd.DataFrame:
        """
        Load stock data from Yahoo Finance.
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            period: Period to download (e.g., '1d', '5d', '1mo', '1y', 'max')
            
        Returns:
            DataFrame with OHLCV data
        """
        if start_date and end_date:
            self.data = yf.download(self.ticker, start=start_date, end=end_date, progress=False)
        else:
            self.data = yf.download(self.ticker, period=period, progress=False)
        
        # Ensure column names are standardized
        if not self.data.empty:
            self.data.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        
        return self.data
    
    def load_from_csv(self, file_path: str) -> pd.DataFrame:
        """
        Load stock data from CSV file.
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            DataFrame with stock data
        """
        self.data = pd.read_csv(file_path, index_col=0, parse_dates=True)
        return self.data
    
    def validate_data(self) -> dict:
        """
        Validate that data has required columns.
        
        Returns:
            Dictionary with validation results
        """
        if self.data is None:
            return {"valid": False, "message": "No data loaded"}
        
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in self.data.columns]
        
        if missing_columns:
            return {
                "valid": False, 
                "message": f"Missing columns: {missing_columns}"
            }
        
        return {
            "valid": True,
            "message": "Data is valid",
            "rows": len(self.data),
            "date_range": f"{self.data.index[0]} to {self.data.index[-1]}"
        }
    
    def clean_data(self) -> pd.DataFrame:
        """
        Clean data by handling missing values and duplicates.
        
        Returns:
            Cleaned DataFrame
        """
        if self.data is None:
            raise ValueError("No data loaded")
        
        # Remove duplicates
        self.data = self.data[~self.data.index.duplicated(keep='first')]
        
        # Forward fill missing values
        self.data = self.data.fillna(method='ffill')
        
        # Drop any remaining NaN values
        self.data = self.data.dropna()
        
        return self.data
    
    def get_summary_stats(self) -> pd.DataFrame:
        """
        Get summary statistics for the stock data.
        
        Returns:
            DataFrame with summary statistics
        """
        if self.data is None:
            raise ValueError("No data loaded")
        
        return self.data[['Open', 'High', 'Low', 'Close', 'Volume']].describe()
