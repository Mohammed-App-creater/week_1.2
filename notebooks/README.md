# Notebooks

This directory contains Jupyter notebooks for exploratory data analysis (EDA) of financial news data.

## Notebooks Overview

### 1. `eda_descriptive_stats.ipynb`
- Basic statistics for textual lengths
- Article count per publisher
- Publication date trends

### 2. `eda_text_analysis.ipynb`
- Topic modeling using NLP
- Keyword extraction
- Common phrase identification

### 3. `eda_time_series.ipynb`
- Publication frequency analysis
- Spike detection
- Publishing time patterns

### 4. `eda_publisher_analysis.ipynb`
- Publisher contribution analysis
- News type differentiation
- Domain extraction

## Usage

1. Start Jupyter:
   ```bash
   jupyter notebook
   ```

2. Open the desired notebook and run cells sequentially

3. Ensure data files are in the correct location (refer to each notebook's data loading section)

## Notes
- All notebooks assume data is preprocessed and available
- Install all requirements from `requirements.txt` before running
- Some analyses may require additional NLP model downloads
