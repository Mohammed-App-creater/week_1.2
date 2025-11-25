"""
Text analysis module for financial news.
"""

import pandas as pd
from typing import List, Dict
from collections import Counter
import re


class TextAnalyzer:
    """Analyze text content of financial news."""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the text analyzer.
        
        Args:
            data: DataFrame containing news data
        """
        self.data = data
    
    def calculate_headline_length(self, headline_column: str = 'headline') -> pd.Series:
        """
        Calculate the length of headlines.
        
        Args:
            headline_column: Name of the column containing headlines
            
        Returns:
            Series with headline lengths
        """
        if headline_column not in self.data.columns:
            raise ValueError(f"Column '{headline_column}' not found in data")
        
        return self.data[headline_column].str.len()
    
    def get_length_statistics(self, headline_column: str = 'headline') -> Dict:
        """
        Get statistical summary of headline lengths.
        
        Args:
            headline_column: Name of the column containing headlines
            
        Returns:
            Dictionary with length statistics
        """
        lengths = self.calculate_headline_length(headline_column)
        
        return {
            'mean': lengths.mean(),
            'median': lengths.median(),
            'std': lengths.std(),
            'min': lengths.min(),
            'max': lengths.max()
        }
    
    def extract_keywords(self, text_column: str, top_n: int = 20) -> List[tuple]:
        """
        Extract most common keywords from text.
        
        Args:
            text_column: Name of the column containing text
            top_n: Number of top keywords to return
            
        Returns:
            List of (keyword, count) tuples
        """
        if text_column not in self.data.columns:
            raise ValueError(f"Column '{text_column}' not found in data")
        
        # Combine all text
        all_text = ' '.join(self.data[text_column].dropna().astype(str))
        
        # Simple tokenization (can be improved with NLP libraries)
        words = re.findall(r'\b[a-zA-Z]{3,}\b', all_text.lower())
        
        # Remove common stop words
        stop_words = {'the', 'and', 'for', 'with', 'this', 'that', 'from', 'are', 'was', 'were'}
        words = [w for w in words if w not in stop_words]
        
        # Count and return top keywords
        word_counts = Counter(words)
        return word_counts.most_common(top_n)
