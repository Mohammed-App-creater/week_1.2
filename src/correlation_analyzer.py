"""
Correlation analysis module for news sentiment and stock movements.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')


class CorrelationAnalyzer:
    """Analyze correlation between news sentiment and stock movements."""
    
    def __init__(self, news_df: pd.DataFrame, stock_df: pd.DataFrame):
        """
        Initialize correlation analyzer.
        
        Args:
            news_df: DataFrame with news data and sentiment scores
            stock_df: DataFrame with stock price data
        """
        self.news_df = news_df.copy()
        self.stock_df = stock_df.copy()
        self.merged_df = None
    
    def normalize_dates(
        self,
        news_date_col: str = 'date',
        stock_date_col: str = 'Date'
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Normalize dates in both datasets.
        
        Args:
            news_date_col: Date column in news DataFrame
            stock_date_col: Date column in stock DataFrame
            
        Returns:
            Tuple of (news_df, stock_df) with normalized dates
        """
        # Convert to datetime
        self.news_df[news_date_col] = pd.to_datetime(self.news_df[news_date_col])
        
        if stock_date_col in self.stock_df.columns:
            self.stock_df[stock_date_col] = pd.to_datetime(self.stock_df[stock_date_col])
        else:
            # Date might be in index
            self.stock_df.index = pd.to_datetime(self.stock_df.index)
            self.stock_df = self.stock_df.reset_index()
            self.stock_df.rename(columns={'index': stock_date_col}, inplace=True)
        
        # Normalize to date only (remove time)
        self.news_df['date_normalized'] = self.news_df[news_date_col].dt.date
        self.stock_df['date_normalized'] = self.stock_df[stock_date_col].dt.date
        
        return self.news_df, self.stock_df
    
    def calculate_daily_returns(
        self,
        price_column: str = 'Close'
    ) -> pd.DataFrame:
        """
        Calculate daily stock returns.
        
        Args:
            price_column: Column containing closing prices
            
        Returns:
            DataFrame with daily returns
        """
        self.stock_df['daily_return'] = self.stock_df[price_column].pct_change()
        self.stock_df['daily_return_pct'] = self.stock_df['daily_return'] * 100
        
        return self.stock_df
    
    def merge_datasets(
        self,
        news_sentiment_col: str = 'avg_sentiment',
        how: str = 'inner'
    ) -> pd.DataFrame:
        """
        Merge news sentiment with stock returns by date.
        
        Args:
            news_sentiment_col: Column with sentiment scores
            how: Type of merge ('inner', 'left', 'outer')
            
        Returns:
            Merged DataFrame
        """
        # Ensure daily returns are calculated
        if 'daily_return' not in self.stock_df.columns:
            self.calculate_daily_returns()
        
        # Merge on normalized date
        self.merged_df = pd.merge(
            self.news_df,
            self.stock_df,
            on='date_normalized',
            how=how,
            suffixes=('_news', '_stock')
        )
        
        return self.merged_df
    
    def calculate_correlation(
        self,
        sentiment_col: str = 'avg_sentiment',
        return_col: str = 'daily_return',
        method: str = 'pearson'
    ) -> Dict:
        """
        Calculate correlation between sentiment and returns.
        
        Args:
            sentiment_col: Column with sentiment scores
            return_col: Column with stock returns
            method: Correlation method ('pearson', 'spearman', 'kendall')
            
        Returns:
            Dictionary with correlation results
        """
        if self.merged_df is None:
            self.merge_datasets()
        
        # Remove NaN values
        clean_df = self.merged_df[[sentiment_col, return_col]].dropna()
        
        if len(clean_df) < 2:
            return {
                'correlation': np.nan,
                'p_value': np.nan,
                'n_samples': 0,
                'method': method,
                'significant': False
            }
        
        # Calculate correlation
        if method == 'pearson':
            corr, p_value = stats.pearsonr(clean_df[sentiment_col], clean_df[return_col])
        elif method == 'spearman':
            corr, p_value = stats.spearmanr(clean_df[sentiment_col], clean_df[return_col])
        elif method == 'kendall':
            corr, p_value = stats.kendalltau(clean_df[sentiment_col], clean_df[return_col])
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return {
            'correlation': corr,
            'p_value': p_value,
            'n_samples': len(clean_df),
            'method': method,
            'significant': p_value < 0.05,
            'strength': self._interpret_correlation(corr)
        }
    
    def _interpret_correlation(self, corr: float) -> str:
        """
        Interpret correlation strength.
        
        Args:
            corr: Correlation coefficient
            
        Returns:
            Interpretation string
        """
        abs_corr = abs(corr)
        
        if abs_corr >= 0.7:
            strength = "strong"
        elif abs_corr >= 0.4:
            strength = "moderate"
        elif abs_corr >= 0.2:
            strength = "weak"
        else:
            strength = "very weak"
        
        direction = "positive" if corr > 0 else "negative"
        
        return f"{strength} {direction}"
    
    def calculate_lagged_correlation(
        self,
        sentiment_col: str = 'avg_sentiment',
        return_col: str = 'daily_return',
        max_lag: int = 5,
        method: str = 'pearson'
    ) -> pd.DataFrame:
        """
        Calculate correlation with different time lags.
        Tests if sentiment predicts future returns.
        
        Args:
            sentiment_col: Column with sentiment scores
            return_col: Column with stock returns
            max_lag: Maximum number of days to lag
            method: Correlation method
            
        Returns:
            DataFrame with lag correlations
        """
        if self.merged_df is None:
            self.merge_datasets()
        
        results = []
        
        for lag in range(0, max_lag + 1):
            # Shift returns by lag days
            lagged_returns = self.merged_df[return_col].shift(-lag)
            
            # Calculate correlation
            clean_data = pd.DataFrame({
                'sentiment': self.merged_df[sentiment_col],
                'returns': lagged_returns
            }).dropna()
            
            if len(clean_data) >= 2:
                if method == 'pearson':
                    corr, p_value = stats.pearsonr(
                        clean_data['sentiment'], 
                        clean_data['returns']
                    )
                elif method == 'spearman':
                    corr, p_value = stats.spearmanr(
                        clean_data['sentiment'], 
                        clean_data['returns']
                    )
                else:
                    corr, p_value = np.nan, np.nan
                
                results.append({
                    'lag': lag,
                    'correlation': corr,
                    'p_value': p_value,
                    'n_samples': len(clean_data),
                    'significant': p_value < 0.05 if not np.isnan(p_value) else False
                })
        
        return pd.DataFrame(results)
    
    def analyze_by_sentiment_category(
        self,
        sentiment_label_col: str = 'sentiment_label',
        return_col: str = 'daily_return'
    ) -> Dict:
        """
        Analyze returns by sentiment category.
        
        Args:
            sentiment_label_col: Column with sentiment labels
            return_col: Column with returns
            
        Returns:
            Dictionary with analysis by category
        """
        if self.merged_df is None:
            self.merge_datasets()
        
        results = {}
        
        for sentiment in ['positive', 'negative', 'neutral']:
            subset = self.merged_df[
                self.merged_df[sentiment_label_col] == sentiment
            ][return_col].dropna()
            
            if len(subset) > 0:
                results[sentiment] = {
                    'mean_return': subset.mean(),
                    'median_return': subset.median(),
                    'std_return': subset.std(),
                    'count': len(subset),
                    'positive_days': (subset > 0).sum(),
                    'negative_days': (subset < 0).sum()
                }
        
        return results
    
    def get_correlation_summary(
        self,
        sentiment_col: str = 'avg_sentiment',
        return_col: str = 'daily_return'
    ) -> Dict:
        """
        Get comprehensive correlation summary.
        
        Args:
            sentiment_col: Column with sentiment scores
            return_col: Column with returns
            
        Returns:
            Dictionary with comprehensive results
        """
        # Calculate different correlation methods
        pearson = self.calculate_correlation(sentiment_col, return_col, 'pearson')
        spearman = self.calculate_correlation(sentiment_col, return_col, 'spearman')
        
        # Lagged correlations
        lagged = self.calculate_lagged_correlation(sentiment_col, return_col, max_lag=3)
        
        # Category analysis
        if 'sentiment_label' in self.merged_df.columns:
            category_analysis = self.analyze_by_sentiment_category()
        else:
            category_analysis = None
        
        return {
            'pearson': pearson,
            'spearman': spearman,
            'lagged_correlations': lagged.to_dict('records'),
            'best_lag': lagged.loc[lagged['correlation'].abs().idxmax(), 'lag'] if len(lagged) > 0 else 0,
            'category_analysis': category_analysis,
            'data_summary': {
                'total_days': len(self.merged_df),
                'date_range': f"{self.merged_df['date_normalized'].min()} to {self.merged_df['date_normalized'].max()}"
            }
        }
