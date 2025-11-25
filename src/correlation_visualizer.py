"""
Visualization module for correlation analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional


class CorrelationVisualizer:
    """Create visualizations for correlation analysis."""
    
    def __init__(self, merged_df: pd.DataFrame):
        """
        Initialize visualizer.
        
        Args:
            merged_df: Merged DataFrame with sentiment and returns
        """
        self.df = merged_df
        sns.set_style('whitegrid')
    
    def plot_sentiment_vs_returns(
        self,
        sentiment_col: str = 'avg_sentiment',
        return_col: str = 'daily_return',
        figsize: tuple = (12, 6)
    ):
        """
        Create scatter plot of sentiment vs returns.
        
        Args:
            sentiment_col: Column with sentiment scores
            return_col: Column with returns
            figsize: Figure size
        """
        clean_df = self.df[[sentiment_col, return_col]].dropna()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Scatter plot
        ax.scatter(clean_df[sentiment_col], clean_df[return_col] * 100, 
                  alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        # Add trend line
        z = np.polyfit(clean_df[sentiment_col], clean_df[return_col] * 100, 1)
        p = np.poly1d(z)
        ax.plot(clean_df[sentiment_col], p(clean_df[sentiment_col]), 
               "r--", alpha=0.8, linewidth=2, label='Trend Line')
        
        # Calculate correlation
        corr = clean_df[sentiment_col].corr(clean_df[return_col])
        
        ax.set_xlabel('Sentiment Score', fontsize=12)
        ax.set_ylabel('Daily Return (%)', fontsize=12)
        ax.set_title(f'Sentiment vs Stock Returns (Correlation: {corr:.3f})', 
                    fontsize=14, fontweight='bold')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_time_series_comparison(
        self,
        sentiment_col: str = 'avg_sentiment',
        return_col: str = 'daily_return',
        date_col: str = 'date_normalized',
        figsize: tuple = (14, 8)
    ):
        """
        Plot sentiment and returns over time.
        
        Args:
            sentiment_col: Column with sentiment scores
            return_col: Column with returns
            date_col: Column with dates
            figsize: Figure size
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # Sentiment over time
        ax1.plot(self.df[date_col], self.df[sentiment_col], 
                linewidth=2, color='blue', label='Sentiment Score')
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
        ax1.fill_between(self.df[date_col], self.df[sentiment_col], 0, 
                         where=(self.df[sentiment_col] > 0), alpha=0.3, color='green')
        ax1.fill_between(self.df[date_col], self.df[sentiment_col], 0, 
                         where=(self.df[sentiment_col] < 0), alpha=0.3, color='red')
        ax1.set_ylabel('Sentiment Score', fontsize=12)
        ax1.set_title('News Sentiment Over Time', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Returns over time
        ax2.plot(self.df[date_col], self.df[return_col] * 100, 
                linewidth=2, color='purple', label='Daily Return')
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
        ax2.fill_between(self.df[date_col], self.df[return_col] * 100, 0, 
                         where=(self.df[return_col] > 0), alpha=0.3, color='green')
        ax2.fill_between(self.df[date_col], self.df[return_col] * 100, 0, 
                         where=(self.df[return_col] < 0), alpha=0.3, color='red')
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Daily Return (%)', fontsize=12)
        ax2.set_title('Stock Returns Over Time', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_lagged_correlations(
        self,
        lagged_df: pd.DataFrame,
        figsize: tuple = (12, 6)
    ):
        """
        Plot correlation at different lags.
        
        Args:
            lagged_df: DataFrame with lagged correlation results
            figsize: Figure size
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Bar plot
        colors = ['green' if c > 0 else 'red' for c in lagged_df['correlation']]
        ax.bar(lagged_df['lag'], lagged_df['correlation'], color=colors, 
              alpha=0.7, edgecolor='black')
        
        # Mark significant correlations
        significant = lagged_df[lagged_df['significant']]
        ax.scatter(significant['lag'], significant['correlation'], 
                  color='gold', s=200, marker='*', zorder=5, 
                  label='Significant (p<0.05)')
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_xlabel('Lag (days)', fontsize=12)
        ax.set_ylabel('Correlation Coefficient', fontsize=12)
        ax.set_title('Sentiment-Return Correlation at Different Lags', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(lagged_df['lag'])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.show()
    
    def plot_sentiment_distribution(
        self,
        sentiment_col: str = 'avg_sentiment',
        figsize: tuple = (14, 5)
    ):
        """
        Plot distribution of sentiment scores.
        
        Args:
            sentiment_col: Column with sentiment scores
            figsize: Figure size
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        ax1.hist(self.df[sentiment_col].dropna(), bins=30, 
                edgecolor='black', alpha=0.7, color='steelblue')
        ax1.axvline(self.df[sentiment_col].mean(), color='red', 
                   linestyle='--', linewidth=2, label=f"Mean: {self.df[sentiment_col].mean():.3f}")
        ax1.set_xlabel('Sentiment Score', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Distribution of Sentiment Scores', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot by sentiment label if available
        if 'sentiment_label' in self.df.columns and 'daily_return' in self.df.columns:
            sentiment_data = [
                self.df[self.df['sentiment_label'] == label]['daily_return'].dropna() * 100
                for label in ['negative', 'neutral', 'positive']
            ]
            
            bp = ax2.boxplot(sentiment_data, labels=['Negative', 'Neutral', 'Positive'],
                            patch_artist=True)
            
            colors = ['#ff9999', '#ffcc99', '#99ff99']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
            
            ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
            ax2.set_ylabel('Daily Return (%)', fontsize=12)
            ax2.set_title('Returns by Sentiment Category', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.show()
    
    def create_interactive_dashboard(
        self,
        sentiment_col: str = 'avg_sentiment',
        return_col: str = 'daily_return',
        date_col: str = 'date_normalized'
    ):
        """
        Create interactive dashboard with Plotly.
        
        Args:
            sentiment_col: Column with sentiment scores
            return_col: Column with returns
            date_col: Column with dates
        """
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Sentiment Over Time',
                'Returns Over Time',
                'Sentiment vs Returns',
                'Sentiment Distribution',
                'Returns Distribution',
                'Correlation Heatmap'
            ),
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "histogram"}],
                [{"type": "histogram"}, {"type": "heatmap"}]
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Sentiment over time
        fig.add_trace(
            go.Scatter(x=self.df[date_col], y=self.df[sentiment_col],
                      mode='lines', name='Sentiment',
                      line=dict(color='blue', width=2)),
            row=1, col=1
        )
        
        # Returns over time
        fig.add_trace(
            go.Scatter(x=self.df[date_col], y=self.df[return_col] * 100,
                      mode='lines', name='Returns',
                      line=dict(color='purple', width=2)),
            row=1, col=2
        )
        
        # Sentiment vs Returns scatter
        clean_df = self.df[[sentiment_col, return_col]].dropna()
        fig.add_trace(
            go.Scatter(x=clean_df[sentiment_col], y=clean_df[return_col] * 100,
                      mode='markers', name='Data Points',
                      marker=dict(size=8, opacity=0.6)),
            row=2, col=1
        )
        
        # Sentiment distribution
        fig.add_trace(
            go.Histogram(x=self.df[sentiment_col], name='Sentiment Dist',
                        marker_color='steelblue', nbinsx=30),
            row=2, col=2
        )
        
        # Returns distribution
        fig.add_trace(
            go.Histogram(x=self.df[return_col] * 100, name='Returns Dist',
                        marker_color='purple', nbinsx=30),
            row=3, col=1
        )
        
        # Correlation heatmap
        corr_matrix = self.df[[sentiment_col, return_col]].corr()
        fig.add_trace(
            go.Heatmap(z=corr_matrix.values,
                      x=corr_matrix.columns,
                      y=corr_matrix.columns,
                      colorscale='RdBu',
                      zmid=0,
                      text=corr_matrix.values,
                      texttemplate='%{text:.3f}',
                      textfont={"size": 16}),
            row=3, col=2
        )
        
        fig.update_layout(
            height=1200,
            showlegend=False,
            title_text="Sentiment-Returns Correlation Analysis Dashboard",
            title_font_size=20
        )
        
        fig.show()
        
        return fig
