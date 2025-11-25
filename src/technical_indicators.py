"""
Technical indicators module using TA-Lib.
"""

import pandas as pd
import numpy as np
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    print("Warning: TA-Lib not available. Install with: pip install TA-Lib")


class TechnicalIndicators:
    """Calculate technical indicators for stock analysis."""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the technical indicators calculator.
        
        Args:
            data: DataFrame with OHLCV data
        """
        self.data = data.copy()
        self._validate_data()
    
    def _validate_data(self):
        """Validate that required columns exist."""
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing = [col for col in required if col not in self.data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    
    def add_sma(self, period: int = 20, column: str = 'Close') -> pd.DataFrame:
        """
        Add Simple Moving Average.
        
        Args:
            period: Period for SMA calculation
            column: Column to calculate SMA on
            
        Returns:
            DataFrame with SMA column added
        """
        if TALIB_AVAILABLE:
            self.data[f'SMA_{period}'] = talib.SMA(self.data[column], timeperiod=period)
        else:
            self.data[f'SMA_{period}'] = self.data[column].rolling(window=period).mean()
        return self.data
    
    def add_ema(self, period: int = 20, column: str = 'Close') -> pd.DataFrame:
        """
        Add Exponential Moving Average.
        
        Args:
            period: Period for EMA calculation
            column: Column to calculate EMA on
            
        Returns:
            DataFrame with EMA column added
        """
        if TALIB_AVAILABLE:
            self.data[f'EMA_{period}'] = talib.EMA(self.data[column], timeperiod=period)
        else:
            self.data[f'EMA_{period}'] = self.data[column].ewm(span=period, adjust=False).mean()
        return self.data
    
    def add_rsi(self, period: int = 14, column: str = 'Close') -> pd.DataFrame:
        """
        Add Relative Strength Index.
        
        Args:
            period: Period for RSI calculation
            column: Column to calculate RSI on
            
        Returns:
            DataFrame with RSI column added
        """
        if TALIB_AVAILABLE:
            self.data[f'RSI_{period}'] = talib.RSI(self.data[column], timeperiod=period)
        else:
            # Manual RSI calculation
            delta = self.data[column].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            self.data[f'RSI_{period}'] = 100 - (100 / (1 + rs))
        return self.data
    
    def add_macd(
        self, 
        fast_period: int = 12, 
        slow_period: int = 26, 
        signal_period: int = 9,
        column: str = 'Close'
    ) -> pd.DataFrame:
        """
        Add MACD (Moving Average Convergence Divergence).
        
        Args:
            fast_period: Fast EMA period
            slow_period: Slow EMA period
            signal_period: Signal line period
            column: Column to calculate MACD on
            
        Returns:
            DataFrame with MACD, Signal, and Histogram columns added
        """
        if TALIB_AVAILABLE:
            macd, signal, hist = talib.MACD(
                self.data[column],
                fastperiod=fast_period,
                slowperiod=slow_period,
                signalperiod=signal_period
            )
            self.data['MACD'] = macd
            self.data['MACD_Signal'] = signal
            self.data['MACD_Hist'] = hist
        else:
            # Manual MACD calculation
            ema_fast = self.data[column].ewm(span=fast_period, adjust=False).mean()
            ema_slow = self.data[column].ewm(span=slow_period, adjust=False).mean()
            self.data['MACD'] = ema_fast - ema_slow
            self.data['MACD_Signal'] = self.data['MACD'].ewm(span=signal_period, adjust=False).mean()
            self.data['MACD_Hist'] = self.data['MACD'] - self.data['MACD_Signal']
        return self.data
    
    def add_bollinger_bands(
        self, 
        period: int = 20, 
        std_dev: int = 2,
        column: str = 'Close'
    ) -> pd.DataFrame:
        """
        Add Bollinger Bands.
        
        Args:
            period: Period for moving average
            std_dev: Number of standard deviations
            column: Column to calculate Bollinger Bands on
            
        Returns:
            DataFrame with Bollinger Bands columns added
        """
        if TALIB_AVAILABLE:
            upper, middle, lower = talib.BBANDS(
                self.data[column],
                timeperiod=period,
                nbdevup=std_dev,
                nbdevdn=std_dev
            )
            self.data['BB_Upper'] = upper
            self.data['BB_Middle'] = middle
            self.data['BB_Lower'] = lower
        else:
            # Manual Bollinger Bands calculation
            sma = self.data[column].rolling(window=period).mean()
            std = self.data[column].rolling(window=period).std()
            self.data['BB_Upper'] = sma + (std * std_dev)
            self.data['BB_Middle'] = sma
            self.data['BB_Lower'] = sma - (std * std_dev)
        return self.data
    
    def add_atr(self, period: int = 14) -> pd.DataFrame:
        """
        Add Average True Range.
        
        Args:
            period: Period for ATR calculation
            
        Returns:
            DataFrame with ATR column added
        """
        if TALIB_AVAILABLE:
            self.data[f'ATR_{period}'] = talib.ATR(
                self.data['High'],
                self.data['Low'],
                self.data['Close'],
                timeperiod=period
            )
        else:
            # Manual ATR calculation
            high_low = self.data['High'] - self.data['Low']
            high_close = np.abs(self.data['High'] - self.data['Close'].shift())
            low_close = np.abs(self.data['Low'] - self.data['Close'].shift())
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            self.data[f'ATR_{period}'] = tr.rolling(window=period).mean()
        return self.data
    
    def add_stochastic(
        self, 
        k_period: int = 14, 
        d_period: int = 3
    ) -> pd.DataFrame:
        """
        Add Stochastic Oscillator.
        
        Args:
            k_period: Period for %K
            d_period: Period for %D
            
        Returns:
            DataFrame with Stochastic columns added
        """
        if TALIB_AVAILABLE:
            slowk, slowd = talib.STOCH(
                self.data['High'],
                self.data['Low'],
                self.data['Close'],
                fastk_period=k_period,
                slowk_period=d_period,
                slowd_period=d_period
            )
            self.data['Stoch_K'] = slowk
            self.data['Stoch_D'] = slowd
        else:
            # Manual Stochastic calculation
            low_min = self.data['Low'].rolling(window=k_period).min()
            high_max = self.data['High'].rolling(window=k_period).max()
            self.data['Stoch_K'] = 100 * (self.data['Close'] - low_min) / (high_max - low_min)
            self.data['Stoch_D'] = self.data['Stoch_K'].rolling(window=d_period).mean()
        return self.data
    
    def add_all_indicators(self) -> pd.DataFrame:
        """
        Add all common technical indicators.
        
        Returns:
            DataFrame with all indicators added
        """
        self.add_sma(20)
        self.add_sma(50)
        self.add_ema(12)
        self.add_ema(26)
        self.add_rsi(14)
        self.add_macd()
        self.add_bollinger_bands()
        self.add_atr()
        self.add_stochastic()
        return self.data
    
    def get_data(self) -> pd.DataFrame:
        """Get the data with calculated indicators."""
        return self.data
