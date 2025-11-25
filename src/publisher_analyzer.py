"""
Publisher analysis module for financial news.
"""

import pandas as pd
from typing import Dict, List
import re


class PublisherAnalyzer:
    """Analyze publisher patterns in financial news."""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the publisher analyzer.
        
        Args:
            data: DataFrame containing news data
        """
        self.data = data
    
    def count_articles_by_publisher(self, publisher_column: str = 'publisher') -> pd.Series:
        """
        Count number of articles per publisher.
        
        Args:
            publisher_column: Name of the column containing publisher info
            
        Returns:
            Series with article counts per publisher
        """
        if publisher_column not in self.data.columns:
            raise ValueError(f"Column '{publisher_column}' not found in data")
        
        return self.data[publisher_column].value_counts()
    
    def get_top_publishers(self, publisher_column: str = 'publisher', top_n: int = 10) -> pd.Series:
        """
        Get top N publishers by article count.
        
        Args:
            publisher_column: Name of the column containing publisher info
            top_n: Number of top publishers to return
            
        Returns:
            Series with top publishers and their counts
        """
        counts = self.count_articles_by_publisher(publisher_column)
        return counts.head(top_n)
    
    def extract_email_domains(self, publisher_column: str = 'publisher') -> List[str]:
        """
        Extract unique domains from email addresses in publisher column.
        
        Args:
            publisher_column: Name of the column containing publisher info
            
        Returns:
            List of unique domains
        """
        if publisher_column not in self.data.columns:
            raise ValueError(f"Column '{publisher_column}' not found in data")
        
        domains = []
        email_pattern = r'@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})'
        
        for publisher in self.data[publisher_column].dropna():
            matches = re.findall(email_pattern, str(publisher))
            domains.extend(matches)
        
        return list(set(domains))
    
    def get_publisher_statistics(self, publisher_column: str = 'publisher') -> Dict:
        """
        Get comprehensive publisher statistics.
        
        Args:
            publisher_column: Name of the column containing publisher info
            
        Returns:
            Dictionary with publisher statistics
        """
        counts = self.count_articles_by_publisher(publisher_column)
        
        return {
            'total_publishers': len(counts),
            'total_articles': counts.sum(),
            'avg_articles_per_publisher': counts.mean(),
            'median_articles_per_publisher': counts.median(),
            'top_publisher': counts.index[0] if len(counts) > 0 else None,
            'top_publisher_count': counts.iloc[0] if len(counts) > 0 else 0
        }
