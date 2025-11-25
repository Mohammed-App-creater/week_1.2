# Data Loading and Analysis Scripts

This directory contains utility scripts for loading and preprocessing the analyst ratings data.

## Available Scripts

### load_data.py
Load and prepare the raw_analyst_ratings dataset.

**Usage:**
```python
from scripts.load_data import load_analyst_ratings, get_stock_data

# Load full dataset
df = load_analyst_ratings()

# Load subset (for testing)
df_sample = load_analyst_ratings(nrows=10000)

# Filter for specific stock
aapl_data = get_stock_data(df, 'AAPL')
```

**Functions:**
- `load_analyst_ratings(file_path, nrows)` - Load dataset with cleaning
- `get_stock_data(df, stock_ticker)` - Filter for specific stock
- `get_data_summary(df)` - Get dataset statistics

## Dataset Information

**File:** `data/raw_analyst_ratings.csv`
**Size:** ~327 MB
**Rows:** 1,407,328 analyst ratings
**Columns:**
- `headline` - News headline text
- `url` - Article URL
- `publisher` - Publisher name
- `date` - Publication date
- `stock` - Stock ticker symbol

**Date Range:** 2009-02-14 to 2020-06-11

## Quick Start

```bash
# Run the script to see dataset summary
python scripts/load_data.py
```
