import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def compute_rsi(series, window=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window).mean()
    loss = -delta.where(delta < 0, 0).rolling(window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def add_technical_features(df):
    df = df.copy()

    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    open_ = df['Open'].astype(float)
    close_ = df['Close'].astype(float)
    high_ = df['High'].astype(float)
    low_ = df['Low'].astype(float)
    volume_ = df['Volume'].astype(float)

   
    df['MA20'] = close_.rolling(20).mean()
    df['MA50'] = close_.rolling(50).mean()
 
    df['RSI'] = compute_rsi(close_)

   
    df['Volume_Change'] = volume_.pct_change()

   
    df['Sideways_Market'] = (
        (df['RSI'].between(40, 60)) &
        ((close_ - df['MA20']).abs() / df['MA20'] < 0.02)
    ).astype(int)

   
    price_range = (high_ - low_).replace(0, np.nan)

    body_ratio = (close_ - open_).abs() / price_range
    upper_wick_ratio = (high_ - np.maximum(open_, close_)) / price_range
    lower_wick_ratio = (np.minimum(open_, close_) - low_) / price_range

  
    df['Body_Ratio'] = body_ratio * df['Sideways_Market']
    df['Upper_Wick_Ratio'] = upper_wick_ratio * df['Sideways_Market']
    df['Lower_Wick_Ratio'] = lower_wick_ratio * df['Sideways_Market']

   
    df['Bullish_Candle'] = (close_ > open_).astype(int)

   
    df['Daily_Return'] = close_.pct_change()
    df['Volatility'] = df['Daily_Return'].rolling(20).std()

   
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    return df


def prepare_lstm_data(df, window=60):
    features = [
        'Close',
        'MA20',
        'MA50',
        'RSI',
        'Volume_Change',
        'Volatility',
        'Body_Ratio',
        'Upper_Wick_Ratio',
        'Lower_Wick_Ratio',
        'Bullish_Candle'
    ]

    data = df[features].values

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    X, y = [], []

    if len(df) < window + 10:
      raise ValueError("Not enough data for LSTM windowing")


    for i in range(window, len(scaled_data)):
        X.append(scaled_data[i - window:i])
        y.append(scaled_data[i, 0])  
    return np.array(X), np.array(y), scaler
