"""
Data loader module for financial news data.
"""

import pandas as pd
from typing import Optional
from pathlib import Path


class NewsDataLoader:
    """Load and preprocess financial news data."""
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the data file
        """
        self.data_path = data_path
        self.data = None
    
    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            file_path: Path to CSV file. If None, uses self.data_path
            
        Returns:
            DataFrame containing the loaded data
        """
        path = file_path or self.data_path
        if path is None:
            raise ValueError("No data path provided")
        
        self.data = pd.read_csv(path)
        return self.data
    
    def get_basic_info(self) -> dict:
        """
        Get basic information about the loaded data.
        
        Returns:
            Dictionary with basic data statistics
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        return {
            "num_rows": len(self.data),
            "num_columns": len(self.data.columns),
            "columns": list(self.data.columns),
            "memory_usage": self.data.memory_usage(deep=True).sum()
        }
