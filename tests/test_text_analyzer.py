"""
Unit tests for text_analyzer module.
"""

import pytest
import pandas as pd
from src.text_analyzer import TextAnalyzer


@pytest.fixture
def sample_news_data():
    """Create sample news data for testing."""
    return pd.DataFrame({
        'headline': [
            'FDA approves new drug for treatment',
            'Stock price target raised by analysts',
            'Company announces quarterly earnings',
            'Market shows strong performance today'
        ],
        'publisher': ['Publisher A', 'Publisher B', 'Publisher A', 'Publisher C']
    })


def test_text_analyzer_init(sample_news_data):
    """Test TextAnalyzer initialization."""
    analyzer = TextAnalyzer(sample_news_data)
    assert analyzer.data is not None
    assert len(analyzer.data) == 4


def test_calculate_headline_length(sample_news_data):
    """Test headline length calculation."""
    analyzer = TextAnalyzer(sample_news_data)
    lengths = analyzer.calculate_headline_length()
    
    assert len(lengths) == 4
    assert lengths.iloc[0] == len('FDA approves new drug for treatment')
    assert all(lengths > 0)


def test_calculate_headline_length_invalid_column(sample_news_data):
    """Test that calculate_headline_length raises error for invalid column."""
    analyzer = TextAnalyzer(sample_news_data)
    with pytest.raises(ValueError, match="Column 'invalid' not found"):
        analyzer.calculate_headline_length('invalid')


def test_get_length_statistics(sample_news_data):
    """Test length statistics calculation."""
    analyzer = TextAnalyzer(sample_news_data)
    stats = analyzer.get_length_statistics()
    
    assert 'mean' in stats
    assert 'median' in stats
    assert 'std' in stats
    assert 'min' in stats
    assert 'max' in stats
    assert stats['mean'] > 0
    assert stats['min'] <= stats['median'] <= stats['max']


def test_extract_keywords(sample_news_data):
    """Test keyword extraction."""
    analyzer = TextAnalyzer(sample_news_data)
    keywords = analyzer.extract_keywords('headline', top_n=5)
    
    assert isinstance(keywords, list)
    assert len(keywords) <= 5
    # Each keyword should be a tuple of (word, count)
    for word, count in keywords:
        assert isinstance(word, str)
        assert isinstance(count, int)
        assert count > 0


def test_extract_keywords_invalid_column(sample_news_data):
    """Test that extract_keywords raises error for invalid column."""
    analyzer = TextAnalyzer(sample_news_data)
    with pytest.raises(ValueError, match="Column 'invalid' not found"):
        analyzer.extract_keywords('invalid')
