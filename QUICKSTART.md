# Quick Start Guide - Using Your Data

## Dataset Overview

You now have **1,407,328 analyst ratings** loaded in `data/raw_analyst_ratings.csv`

**Columns:**
- `headline` - News headline text
- `url` - Article URL  
- `publisher` - Publisher name
- `date` - Publication date (2009-02-14 to 2020-06-11)
- `stock` - Stock ticker symbol

## Quick Start

### 1. Load the Data

```python
from scripts.load_data import load_analyst_ratings

# Load full dataset (1.4M rows)
df = load_analyst_ratings()

# Or load a sample for testing
df_sample = load_analyst_ratings(nrows=10000)
```

### 2. Run EDA Analysis (Task 1)

Open `notebooks/financial_news_eda.ipynb` and replace the sample data loading code with:

```python
from scripts.load_data import load_analyst_ratings

# Load data
df = load_analyst_ratings(nrows=50000)  # Start with 50k for faster processing

# The rest of the notebook will work as-is!
```

### 3. Run Sentiment Analysis (Task 3)

For correlation analysis, you'll need to:

```python
from scripts.load_data import load_analyst_ratings, get_stock_data
from src.stock_data_loader import StockDataLoader

# 1. Load news for a specific stock
news_df = load_analyst_ratings()
aapl_news = get_stock_data(news_df, 'AAPL')

# 2. Load stock prices
stock_loader = StockDataLoader('AAPL')
stock_df = stock_loader.load_data(start_date='2009-01-01', end_date='2020-06-30')

# 3. Run correlation analysis (see correlation_analysis.ipynb)
```

## Recommended Stocks to Analyze

Based on the data, these stocks have the most analyst ratings:

1. **AAPL** (Apple) - Most coverage
2. **TSLA** (Tesla) - High volatility, good for analysis
3. **GOOGL** (Google) - Tech sector
4. **AMZN** (Amazon) - E-commerce
5. **MSFT** (Microsoft) - Enterprise tech

## Next Steps

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install vaderSentiment
   ```

2. **Test data loading:**
   ```bash
   python scripts/load_data.py
   ```

3. **Start Jupyter:**
   ```bash
   jupyter notebook
   ```

4. **Run notebooks in order:**
   - `financial_news_eda.ipynb` - Explore the data
   - `quantitative_analysis.ipynb` - Technical indicators
   - `correlation_analysis.ipynb` - Sentiment vs stock returns

## Tips

- Start with a subset (`nrows=10000`) for faster testing
- Choose one stock for detailed analysis
- Ensure date ranges overlap between news and stock data
- The dataset is large (327 MB) - be patient with loading
