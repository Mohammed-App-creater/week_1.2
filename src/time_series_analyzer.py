"""
Time series analysis module for financial news.
"""

import pandas as pd
from typing import Dict, Optional
from datetime import datetime


class TimeSeriesAnalyzer:
    """Analyze temporal patterns in financial news."""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the time series analyzer.
        
        Args:
            data: DataFrame containing news data
        """
        self.data = data
    
    def parse_dates(self, date_column: str, date_format: Optional[str] = None) -> pd.Series:
        """
        Parse date column to datetime.
        
        Args:
            date_column: Name of the column containing dates
            date_format: Optional date format string
            
        Returns:
            Series with parsed dates
        """
        if date_column not in self.data.columns:
            raise ValueError(f"Column '{date_column}' not found in data")
        
        if date_format:
            return pd.to_datetime(self.data[date_column], format=date_format)
        else:
            return pd.to_datetime(self.data[date_column])
    
    def get_publication_frequency(self, date_column: str, freq: str = 'D') -> pd.Series:
        """
        Get publication frequency over time.
        
        Args:
            date_column: Name of the column containing dates
            freq: Frequency string ('D' for daily, 'W' for weekly, 'M' for monthly)
            
        Returns:
            Series with publication counts per time period
        """
        dates = self.parse_dates(date_column)
        return dates.dt.to_period(freq).value_counts().sort_index()
    
    def analyze_publication_times(self, date_column: str) -> Dict:
        """
        Analyze what times of day articles are published.
        
        Args:
            date_column: Name of the column containing dates
            
        Returns:
            Dictionary with time-based statistics
        """
        dates = self.parse_dates(date_column)
        
        return {
            'hour_distribution': dates.dt.hour.value_counts().sort_index().to_dict(),
            'most_common_hour': dates.dt.hour.mode()[0] if len(dates.dt.hour.mode()) > 0 else None,
            'weekday_distribution': dates.dt.dayofweek.value_counts().sort_index().to_dict()
        }
    
    def detect_spikes(self, date_column: str, threshold: float = 2.0) -> pd.DataFrame:
        """
        Detect spikes in publication frequency.
        
        Args:
            date_column: Name of the column containing dates
            threshold: Number of standard deviations above mean to consider a spike
            
        Returns:
            DataFrame with dates that have publication spikes
        """
        daily_counts = self.get_publication_frequency(date_column, freq='D')
        
        mean_count = daily_counts.mean()
        std_count = daily_counts.std()
        spike_threshold = mean_count + (threshold * std_count)
        
        spikes = daily_counts[daily_counts > spike_threshold]
        
        return pd.DataFrame({
            'date': spikes.index.astype(str),
            'article_count': spikes.values,
            'threshold': spike_threshold
        })
