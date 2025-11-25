# Task 3: Sentiment-Stock Correlation - Learning Resources

## Sentiment Analysis

### VADER Sentiment Analysis
- **Paper**: "VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text"
  - Reference: https://ojs.aaai.org/index.php/ICWSM/article/view/14550
- **GitHub**: https://github.com/cjhutto/vaderSentiment
- **Best for**: Social media, financial news, short texts
- **Advantages**: 
  - Specifically tuned for social media and financial text
  - Handles emoticons, slang, and intensifiers
  - No training required

### TextBlob
- **Documentation**: https://textblob.readthedocs.io/
- **Reference**: https://www.analyticsvidhya.com/blog/2018/02/natural-language-processing-for-beginners-using-textblob/
- **Best for**: General purpose sentiment analysis
- **Advantages**:
  - Simple API
  - Returns polarity and subjectivity
  - Good for beginners

### Advanced Sentiment Analysis
- **FinBERT**: Financial sentiment analysis using BERT
  - Paper: https://arxiv.org/abs/1908.10063
  - Hugging Face: https://huggingface.co/ProsusAI/finbert
- **Twitter-roBERTa**: Sentiment analysis for social media
  - Hugging Face: https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment

## Correlation Analysis

### Pearson Correlation
- **Reference**: https://www.investopedia.com/terms/p/pearsoncoefficient.asp
- **Use**: Measures linear relationship between variables
- **Range**: -1 to 1
- **Interpretation**:
  - 1: Perfect positive correlation
  - 0: No correlation
  - -1: Perfect negative correlation

### Spearman Correlation
- **Reference**: https://www.investopedia.com/terms/s/spearmans-rank-correlation-coefficient.asp
- **Use**: Measures monotonic relationship (non-linear)
- **Advantage**: Robust to outliers
- **When to use**: Non-normal distributions

### Statistical Significance
- **P-value**: https://www.investopedia.com/terms/p/p-value.asp
- **Interpretation**:
  - p < 0.05: Statistically significant
  - p < 0.01: Highly significant
  - p > 0.05: Not significant

## News-Stock Relationship Research

### Academic Papers
1. **"Quantifying Trading Behavior in Financial Markets Using Google Trends"**
   - Reference: https://www.nature.com/articles/srep01684
   
2. **"Twitter mood predicts the stock market"**
   - Reference: https://arxiv.org/abs/1010.3003
   
3. **"The Role of Media in Finance"**
   - Reference: https://www.nber.org/papers/w17647

### Key Findings from Research
- News sentiment can predict short-term price movements
- Lag effects: Sentiment may impact prices 1-3 days later
- Volume increases with news intensity
- Negative news has stronger impact than positive news

## Time Series Concepts

### Lag Analysis
- **Reference**: https://otexts.com/fpp2/lag-plots.html
- **Purpose**: Test if past sentiment predicts future returns
- **Typical lags**: 0-5 days for news impact

### Granger Causality
- **Reference**: https://www.investopedia.com/terms/g/granger-causality-test.asp
- **Purpose**: Test if one time series helps predict another
- **Application**: Does sentiment "Granger-cause" returns?

## Data Alignment Challenges

### Trading Days vs Calendar Days
- Stock markets closed on weekends and holidays
- News published 24/7
- **Solution**: Align news to next trading day

### Timezone Handling
- News timestamps may be in different timezones
- Market hours vary by exchange
- **Library**: `pytz` for timezone conversion

### Publication Timing
- News before market open affects opening price
- News during trading affects intraday prices
- News after close affects next day

## Visualization Best Practices

### Scatter Plots
- Show relationship between two variables
- Add trend line to visualize correlation
- Color code by time period or category

### Time Series Plots
- Dual-axis plots for different scales
- Highlight significant events
- Use shading for positive/negative regions

### Correlation Heatmaps
- Show multiple correlations at once
- Use diverging color scale (red-white-blue)
- Annotate with correlation values

## Python Libraries

### Sentiment Analysis
```python
# VADER
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# TextBlob
from textblob import TextBlob

# FinBERT
from transformers import AutoTokenizer, AutoModelForSequenceClassification
```

### Statistical Analysis
```python
# Scipy for correlations
from scipy import stats

# Statsmodels for advanced analysis
import statsmodels.api as sm
```

### Data Manipulation
```python
# Pandas for data handling
import pandas as pd

# Numpy for numerical operations
import numpy as np
```

## Interpretation Guidelines

### Correlation Strength
| Correlation | Strength |
|-------------|----------|
| 0.0 - 0.2 | Very weak |
| 0.2 - 0.4 | Weak |
| 0.4 - 0.7 | Moderate |
| 0.7 - 0.9 | Strong |
| 0.9 - 1.0 | Very strong |

### Practical Significance
- Statistical significance ≠ practical significance
- Small correlations can be significant with large samples
- Consider effect size, not just p-value

### Causation vs Correlation
- **Remember**: Correlation does not imply causation
- News sentiment and stock returns may both be driven by underlying events
- Use causal inference methods for stronger claims

## Common Pitfalls

### 1. Look-Ahead Bias
- Don't use future information to predict past
- Ensure news timestamp is before stock price

### 2. Survivorship Bias
- Include delisted stocks in historical analysis
- Don't only analyze successful companies

### 3. Data Snooping
- Don't test too many hypotheses on same data
- Use train/test split for validation

### 4. Spurious Correlations
- Random correlations can appear significant
- Validate findings on out-of-sample data

## Advanced Topics

### Event Studies
- **Reference**: https://www.investopedia.com/terms/e/eventstudy.asp
- Analyze stock reaction to specific news events
- Calculate abnormal returns

### Sentiment Aggregation
- **Simple average**: Equal weight to all articles
- **Weighted average**: Weight by source credibility
- **Recency weighting**: Recent news matters more

### Multi-Asset Analysis
- Analyze sentiment impact across multiple stocks
- Sector-level sentiment analysis
- Market-wide sentiment indicators

## Tools and Platforms

### News Data Sources
- **Bloomberg Terminal**: Professional news feed
- **Reuters**: Financial news API
- **Alpha Vantage**: Free news sentiment API
- **NewsAPI**: General news aggregator

### Alternative Data
- **Twitter**: Social media sentiment
- **Reddit**: r/wallstreetbets sentiment
- **Google Trends**: Search interest

## Practical Applications

### Trading Strategies
1. **Sentiment-based signals**: Buy on positive sentiment
2. **Contrarian approach**: Fade extreme sentiment
3. **Momentum**: Follow sentiment trends

### Risk Management
- Monitor negative sentiment for early warnings
- Diversify based on sentiment correlation
- Adjust position sizes based on sentiment volatility

### Portfolio Construction
- Sentiment as a factor in multi-factor models
- Sentiment-neutral portfolios
- Long positive sentiment, short negative sentiment

## Validation Techniques

### Backtesting
- Test strategy on historical data
- Account for transaction costs
- Use realistic execution assumptions

### Cross-Validation
- Time series cross-validation
- Walk-forward analysis
- Out-of-sample testing

### Robustness Checks
- Test across different time periods
- Test across different stocks/sectors
- Test with different sentiment methods

## Ethical Considerations

### Market Manipulation
- Be aware of fake news and manipulation
- Verify news sources
- Consider source credibility

### Information Asymmetry
- Retail vs institutional access to news
- Speed of information dissemination
- Fair use of sentiment data

## Further Reading

### Books
1. **"Advances in Financial Machine Learning"** by Marcos López de Prado
2. **"Quantitative Trading"** by Ernest Chan
3. **"Machine Learning for Asset Managers"** by Marcos López de Prado

### Online Courses
- **Coursera**: "Natural Language Processing" by deeplearning.ai
- **Udacity**: "AI for Trading"
- **DataCamp**: "Sentiment Analysis in Python"

### Blogs and Resources
- **QuantStart**: https://www.quantstart.com/
- **Towards Data Science**: Medium publication
- **arXiv**: Latest research papers

## Summary

Key takeaways for sentiment-stock correlation analysis:
1. Use appropriate sentiment analysis method for your data
2. Properly align dates between news and stock data
3. Test for statistical significance
4. Consider lag effects
5. Visualize relationships clearly
6. Be aware of common pitfalls
7. Validate findings rigorously
8. Remember correlation ≠ causation
