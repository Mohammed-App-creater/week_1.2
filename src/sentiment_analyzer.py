"""
Sentiment analysis module for financial news.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from textblob import TextBlob
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False


class SentimentAnalyzer:
    """Analyze sentiment of financial news headlines and articles."""
    
    def __init__(self, method: str = 'vader'):
        """
        Initialize sentiment analyzer.
        
        Args:
            method: Sentiment analysis method ('vader', 'textblob', 'both')
        """
        self.method = method.lower()
        
        if self.method in ['vader', 'both'] and VADER_AVAILABLE:
            self.vader = SentimentIntensityAnalyzer()
        elif self.method in ['vader', 'both'] and not VADER_AVAILABLE:
            print("Warning: VADER not available, falling back to TextBlob")
            self.method = 'textblob'
    
    def analyze_sentiment_vader(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using VADER (Valence Aware Dictionary and sEntiment Reasoner).
        VADER is specifically tuned for social media and financial text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        if not VADER_AVAILABLE:
            raise ValueError("VADER not available")
        
        scores = self.vader.polarity_scores(text)
        
        return {
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu'],
            'compound': scores['compound'],  # Overall sentiment (-1 to 1)
            'label': self._get_sentiment_label(scores['compound'])
        }
    
    def analyze_sentiment_textblob(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using TextBlob.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity  # -1 to 1
        subjectivity = blob.sentiment.subjectivity  # 0 to 1
        
        return {
            'polarity': polarity,
            'subjectivity': subjectivity,
            'compound': polarity,  # Use polarity as compound score
            'label': self._get_sentiment_label(polarity)
        }
    
    def _get_sentiment_label(self, compound_score: float) -> str:
        """
        Convert compound score to sentiment label.
        
        Args:
            compound_score: Compound sentiment score
            
        Returns:
            Sentiment label
        """
        if compound_score >= 0.05:
            return 'positive'
        elif compound_score <= -0.05:
            return 'negative'
        else:
            return 'neutral'
    
    def analyze_text(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of text using configured method.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        if pd.isna(text) or text == '':
            return {
                'compound': 0.0,
                'label': 'neutral',
                'positive': 0.0,
                'negative': 0.0,
                'neutral': 1.0
            }
        
        if self.method == 'vader':
            return self.analyze_sentiment_vader(str(text))
        elif self.method == 'textblob':
            return self.analyze_sentiment_textblob(str(text))
        elif self.method == 'both':
            vader_scores = self.analyze_sentiment_vader(str(text))
            textblob_scores = self.analyze_sentiment_textblob(str(text))
            
            # Average the compound scores
            avg_compound = (vader_scores['compound'] + textblob_scores['compound']) / 2
            
            return {
                'compound': avg_compound,
                'label': self._get_sentiment_label(avg_compound),
                'vader_compound': vader_scores['compound'],
                'textblob_polarity': textblob_scores['polarity']
            }
    
    def analyze_dataframe(
        self, 
        df: pd.DataFrame, 
        text_column: str = 'headline'
    ) -> pd.DataFrame:
        """
        Analyze sentiment for all texts in a DataFrame.
        
        Args:
            df: DataFrame with text data
            text_column: Column containing text to analyze
            
        Returns:
            DataFrame with sentiment scores added
        """
        df = df.copy()
        
        # Analyze sentiment for each text
        sentiments = df[text_column].apply(self.analyze_text)
        
        # Extract sentiment components
        df['sentiment_score'] = sentiments.apply(lambda x: x['compound'])
        df['sentiment_label'] = sentiments.apply(lambda x: x['label'])
        
        if self.method == 'vader' or self.method == 'both':
            df['sentiment_positive'] = sentiments.apply(lambda x: x.get('positive', 0))
            df['sentiment_negative'] = sentiments.apply(lambda x: x.get('negative', 0))
            df['sentiment_neutral'] = sentiments.apply(lambda x: x.get('neutral', 0))
        
        return df
    
    def get_daily_sentiment(
        self,
        df: pd.DataFrame,
        date_column: str = 'date',
        sentiment_column: str = 'sentiment_score'
    ) -> pd.DataFrame:
        """
        Aggregate sentiment scores by day.
        
        Args:
            df: DataFrame with sentiment scores
            date_column: Column containing dates
            sentiment_column: Column containing sentiment scores
            
        Returns:
            DataFrame with daily aggregated sentiment
        """
        # Ensure date column is datetime
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Group by date and calculate statistics
        daily_sentiment = df.groupby(df[date_column].dt.date).agg({
            sentiment_column: ['mean', 'std', 'count', 'min', 'max']
        }).reset_index()
        
        daily_sentiment.columns = [
            'date', 'avg_sentiment', 'std_sentiment', 
            'article_count', 'min_sentiment', 'max_sentiment'
        ]
        
        daily_sentiment['date'] = pd.to_datetime(daily_sentiment['date'])
        
        return daily_sentiment
    
    def get_sentiment_distribution(self, df: pd.DataFrame) -> Dict:
        """
        Get distribution of sentiment labels.
        
        Args:
            df: DataFrame with sentiment_label column
            
        Returns:
            Dictionary with sentiment distribution
        """
        if 'sentiment_label' not in df.columns:
            raise ValueError("DataFrame must have 'sentiment_label' column")
        
        distribution = df['sentiment_label'].value_counts()
        total = len(df)
        
        return {
            'positive': distribution.get('positive', 0),
            'negative': distribution.get('negative', 0),
            'neutral': distribution.get('neutral', 0),
            'positive_pct': (distribution.get('positive', 0) / total) * 100,
            'negative_pct': (distribution.get('negative', 0) / total) * 100,
            'neutral_pct': (distribution.get('neutral', 0) / total) * 100
        }
