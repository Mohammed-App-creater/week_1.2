"""
Visualization module for stock analysis.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, List


class StockVisualizer:
    """Create visualizations for stock analysis."""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the visualizer.
        
        Args:
            data: DataFrame with stock data and indicators
        """
        self.data = data
        sns.set_style('whitegrid')
    
    def plot_price_with_ma(
        self,
        ma_periods: List[int] = [20, 50],
        figsize: tuple = (14, 7)
    ):
        """
        Plot price with moving averages.
        
        Args:
            ma_periods: List of MA periods to plot
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        plt.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2)
        
        for period in ma_periods:
            if f'SMA_{period}' in self.data.columns:
                plt.plot(self.data.index, self.data[f'SMA_{period}'], 
                        label=f'SMA {period}', alpha=0.7)
            if f'EMA_{period}' in self.data.columns:
                plt.plot(self.data.index, self.data[f'EMA_{period}'], 
                        label=f'EMA {period}', alpha=0.7, linestyle='--')
        
        plt.title('Stock Price with Moving Averages', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price ($)', fontsize=12)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_rsi(self, period: int = 14, figsize: tuple = (14, 5)):
        """
        Plot RSI indicator.
        
        Args:
            period: RSI period
            figsize: Figure size
        """
        rsi_col = f'RSI_{period}'
        if rsi_col not in self.data.columns:
            print(f"RSI_{period} not found in data")
            return
        
        plt.figure(figsize=figsize)
        plt.plot(self.data.index, self.data[rsi_col], label=f'RSI {period}', 
                color='purple', linewidth=2)
        plt.axhline(y=70, color='r', linestyle='--', label='Overbought (70)')
        plt.axhline(y=30, color='g', linestyle='--', label='Oversold (30)')
        plt.fill_between(self.data.index, 30, 70, alpha=0.1)
        
        plt.title(f'Relative Strength Index (RSI {period})', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('RSI', fontsize=12)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_macd(self, figsize: tuple = (14, 7)):
        """
        Plot MACD indicator.
        
        Args:
            figsize: Figure size
        """
        if 'MACD' not in self.data.columns:
            print("MACD not found in data")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # Price plot
        ax1.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2)
        ax1.set_title('Stock Price', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # MACD plot
        ax2.plot(self.data.index, self.data['MACD'], label='MACD', linewidth=2)
        ax2.plot(self.data.index, self.data['MACD_Signal'], label='Signal', linewidth=2)
        ax2.bar(self.data.index, self.data['MACD_Hist'], label='Histogram', alpha=0.3)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_title('MACD', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('MACD', fontsize=12)
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_bollinger_bands(self, figsize: tuple = (14, 7)):
        """
        Plot Bollinger Bands.
        
        Args:
            figsize: Figure size
        """
        if 'BB_Upper' not in self.data.columns:
            print("Bollinger Bands not found in data")
            return
        
        plt.figure(figsize=figsize)
        plt.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2)
        plt.plot(self.data.index, self.data['BB_Upper'], label='Upper Band', 
                linestyle='--', alpha=0.7)
        plt.plot(self.data.index, self.data['BB_Middle'], label='Middle Band', 
                linestyle='--', alpha=0.7)
        plt.plot(self.data.index, self.data['BB_Lower'], label='Lower Band', 
                linestyle='--', alpha=0.7)
        plt.fill_between(self.data.index, self.data['BB_Lower'], self.data['BB_Upper'], 
                        alpha=0.1)
        
        plt.title('Bollinger Bands', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price ($)', fontsize=12)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_volume(self, figsize: tuple = (14, 5)):
        """
        Plot trading volume.
        
        Args:
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        colors = ['g' if self.data['Close'].iloc[i] >= self.data['Open'].iloc[i] 
                 else 'r' for i in range(len(self.data))]
        plt.bar(self.data.index, self.data['Volume'], color=colors, alpha=0.6)
        
        plt.title('Trading Volume', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Volume', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def create_interactive_dashboard(self, ticker: str = "Stock"):
        """
        Create interactive dashboard with Plotly.
        
        Args:
            ticker: Stock ticker symbol for title
        """
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(
                f'{ticker} Price with Moving Averages',
                'RSI',
                'MACD',
                'Volume'
            ),
            row_heights=[0.4, 0.2, 0.2, 0.2]
        )
        
        # Price and MAs
        fig.add_trace(
            go.Scatter(x=self.data.index, y=self.data['Close'], 
                      name='Close', line=dict(color='blue', width=2)),
            row=1, col=1
        )
        
        if 'SMA_20' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['SMA_20'], 
                          name='SMA 20', line=dict(color='orange', width=1)),
                row=1, col=1
            )
        
        if 'SMA_50' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['SMA_50'], 
                          name='SMA 50', line=dict(color='red', width=1)),
                row=1, col=1
            )
        
        # RSI
        if 'RSI_14' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['RSI_14'], 
                          name='RSI', line=dict(color='purple', width=2)),
                row=2, col=1
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
        # MACD
        if 'MACD' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['MACD'], 
                          name='MACD', line=dict(color='blue', width=2)),
                row=3, col=1
            )
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['MACD_Signal'], 
                          name='Signal', line=dict(color='orange', width=2)),
                row=3, col=1
            )
            fig.add_trace(
                go.Bar(x=self.data.index, y=self.data['MACD_Hist'], 
                      name='Histogram', marker_color='gray'),
                row=3, col=1
            )
        
        # Volume
        colors = ['green' if self.data['Close'].iloc[i] >= self.data['Open'].iloc[i] 
                 else 'red' for i in range(len(self.data))]
        fig.add_trace(
            go.Bar(x=self.data.index, y=self.data['Volume'], 
                  name='Volume', marker_color=colors),
            row=4, col=1
        )
        
        fig.update_layout(
            height=1000,
            showlegend=True,
            title_text=f"{ticker} Technical Analysis Dashboard",
            title_font_size=20
        )
        
        fig.update_xaxes(title_text="Date", row=4, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="RSI", row=2, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1)
        fig.update_yaxes(title_text="Volume", row=4, col=1)
        
        fig.show()
        
        return fig
