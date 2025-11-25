"""
Load and prepare the raw_analyst_ratings dataset.
"""

import pandas as pd
import os


def load_analyst_ratings(file_path='data/raw_analyst_ratings.csv', nrows=None):
    """
    Load the analyst ratings dataset.
    
    Args:
        file_path: Path to the CSV file
        nrows: Number of rows to load (None for all)
        
    Returns:
        DataFrame with analyst ratings
    """
    print(f"Loading data from {file_path}...")
    
    df = pd.read_csv(file_path, nrows=nrows)
    
    # Drop the unnamed index column
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
    
    # Convert date to datetime and remove timezone info for consistency
    df['date'] = pd.to_datetime(df['date'], errors='coerce', utc=True)
    df['date'] = df['date'].dt.tz_localize(None)  # Remove timezone info
    
    # Remove rows with missing dates
    df = df.dropna(subset=['date'])
    
    print(f"✅ Loaded {len(df):,} analyst ratings")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"   Unique stocks: {df['stock'].nunique()}")
    print(f"   Unique publishers: {df['publisher'].nunique()}")
    
    return df


def get_stock_data(df, stock_ticker):
    """
    Filter data for a specific stock.
    
    Args:
        df: Full dataset
        stock_ticker: Stock symbol (e.g., 'AAPL', 'TSLA')
        
    Returns:
        DataFrame filtered for the stock
    """
    stock_df = df[df['stock'] == stock_ticker].copy()
    print(f"Found {len(stock_df):,} ratings for {stock_ticker}")
    return stock_df


def get_data_summary(df):
    """
    Get summary statistics of the dataset.
    
    Args:
        df: Dataset
        
    Returns:
        Dictionary with summary stats
    """
    return {
        'total_ratings': len(df),
        'unique_stocks': df['stock'].nunique(),
        'unique_publishers': df['publisher'].nunique(),
        'date_range': (df['date'].min(), df['date'].max()),
        'missing_headlines': df['headline'].isnull().sum(),
        'missing_publishers': df['publisher'].isnull().sum(),
        'top_stocks': df['stock'].value_counts().head(10).to_dict(),
        'top_publishers': df['publisher'].value_counts().head(10).to_dict()
    }


if __name__ == "__main__":
    # Example usage
    df = load_analyst_ratings()
    summary = get_data_summary(df)
    
    print("\n📊 Dataset Summary:")
    print(f"   Total ratings: {summary['total_ratings']:,}")
    print(f"   Unique stocks: {summary['unique_stocks']}")
    print(f"   Unique publishers: {summary['unique_publishers']}")
    print(f"\n   Top 5 stocks by rating count:")
    for stock, count in list(summary['top_stocks'].items())[:5]:
        print(f"      {stock}: {count:,}")
