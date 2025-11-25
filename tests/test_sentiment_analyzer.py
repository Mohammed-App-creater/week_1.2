"""
Unit tests for sentiment_analyzer module.
"""

import pytest
import pandas as pd
from src.sentiment_analyzer import SentimentAnalyzer


@pytest.fixture
def sample_headlines():
    """Create sample headlines for testing."""
    return pd.DataFrame({
        'headline': [
            'Stock price surges to record high on strong earnings',
            'Company faces major losses amid market downturn',
            'Quarterly report shows steady performance',
            'FDA approves new drug, shares jump',
            'Scandal rocks company, stock plummets'
        ],
        'date': pd.date_range('2024-01-01', periods=5, freq='D')
    })


def test_sentiment_analyzer_init():
    """Test SentimentAnalyzer initialization."""
    sa = SentimentAnalyzer(method='textblob')
    assert sa.method == 'textblob'


def test_analyze_sentiment_textblob():
    """Test TextBlob sentiment analysis."""
    sa = SentimentAnalyzer(method='textblob')
    
    # Positive text
    result = sa.analyze_text('This is great news! Stock prices are soaring!')
    assert result['label'] in ['positive', 'neutral', 'negative']
    assert 'compound' in result
    assert -1 <= result['compound'] <= 1


def test_analyze_text_empty():
    """Test sentiment analysis with empty text."""
    sa = SentimentAnalyzer(method='textblob')
    result = sa.analyze_text('')
    
    assert result['compound'] == 0.0
    assert result['label'] == 'neutral'


def test_analyze_dataframe(sample_headlines):
    """Test sentiment analysis on DataFrame."""
    sa = SentimentAnalyzer(method='textblob')
    result = sa.analyze_dataframe(sample_headlines, text_column='headline')
    
    assert 'sentiment_score' in result.columns
    assert 'sentiment_label' in result.columns
    assert len(result) == len(sample_headlines)
    
    # Check that all labels are valid
    assert result['sentiment_label'].isin(['positive', 'negative', 'neutral']).all()


def test_get_daily_sentiment(sample_headlines):
    """Test daily sentiment aggregation."""
    sa = SentimentAnalyzer(method='textblob')
    df_with_sentiment = sa.analyze_dataframe(sample_headlines, text_column='headline')
    
    daily = sa.get_daily_sentiment(df_with_sentiment, date_column='date')
    
    assert 'avg_sentiment' in daily.columns
    assert 'article_count' in daily.columns
    assert len(daily) <= len(sample_headlines)


def test_get_sentiment_distribution(sample_headlines):
    """Test sentiment distribution calculation."""
    sa = SentimentAnalyzer(method='textblob')
    df_with_sentiment = sa.analyze_dataframe(sample_headlines, text_column='headline')
    
    distribution = sa.get_sentiment_distribution(df_with_sentiment)
    
    assert 'positive' in distribution
    assert 'negative' in distribution
    assert 'neutral' in distribution
    assert 'positive_pct' in distribution
    
    # Percentages should sum to 100
    total_pct = (distribution['positive_pct'] + 
                distribution['negative_pct'] + 
                distribution['neutral_pct'])
    assert abs(total_pct - 100) < 0.01


def test_sentiment_label_assignment():
    """Test sentiment label assignment."""
    sa = SentimentAnalyzer(method='textblob')
    
    # Test positive
    assert sa._get_sentiment_label(0.5) == 'positive'
    
    # Test negative
    assert sa._get_sentiment_label(-0.5) == 'negative'
    
    # Test neutral
    assert sa._get_sentiment_label(0.0) == 'neutral'
