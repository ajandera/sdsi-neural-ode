"""Bitcoin Behavioral Sentiment Dataset Preparation (Leakage-Free).

Fixes two critical issues from the original version:
  1. Drops the final row whose next-day Close is NaN BEFORE casting Target_Next_Day
     to int (previously NaN > Close evaluated to False -> spurious label 0).
  2. Fits MinMaxScaler strictly on the chronological training split (default 80%)
     and applies transform-only to the holdout test split (eliminating look-ahead
     data leakage across the 2018-2026 horizon).
"""

from datetime import datetime
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


def get_bitcoin_data(start_date: str, end_date: str) -> pd.DataFrame:
    print("Fetching Market Data...")
    btc = yf.download("BTC-USD", start=start_date, end=end_date, multi_level_index=False)
    return btc


def get_sentiment_data(limit: int = 0) -> pd.DataFrame:
    print("Fetching Fear & Greed Sentiment...")
    url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
    response = requests.get(url, timeout=30).json()

    df = pd.DataFrame(response["data"])
    df["timestamp"] = pd.to_datetime(pd.to_numeric(df["timestamp"]), unit="s")
    df["fng_value"] = df["value"].astype(float)

    df = df[["timestamp", "fng_value", "value_classification"]]
    df.set_index("timestamp", inplace=True)
    df.index.name = "Date"
    return df.sort_index()


def preprocess_for_training(df: pd.DataFrame, train_ratio: float = 0.8):
    """Feature engineering + strictly chronological train/test scaling (no leakage)."""
    print("Preprocessing and Feature Engineering (chronological, leakage-free)...")
    df = df.sort_index().copy()

    # Next-day price movement target; preserve NaN on final day so dropna() removes it
    next_close = df["Close"].shift(-1)
    df["Target_Next_Day"] = np.where(
        next_close.notna(), (next_close > df["Close"]).astype(float), np.nan
    )

    # Logarithmic Returns
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))

    # 14-day Relative Strength Index (RSI)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    df["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    df.dropna(inplace=True)
    df["Target_Next_Day"] = df["Target_Next_Day"].astype(int)

    # Chronological split BEFORE fitting scaler (prevents future look-ahead leakage)
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    features = ["Close", "Volume", "fng_value", "Log_Return", "RSI"]
    scaler = MinMaxScaler()
    train_df[features] = scaler.fit_transform(train_df[features])
    test_df[features] = scaler.transform(test_df[features])

    return train_df, test_df, scaler


if __name__ == "__main__":
    START = "2018-01-01"
    END = datetime.now().strftime("%Y-%m-%d")
    market_df = get_bitcoin_data(START, END)
    sentiment_df = get_sentiment_data()
    combined_df = market_df.merge(sentiment_df, on="Date", how="inner")
    train_df, test_df, _ = preprocess_for_training(combined_df, train_ratio=0.8)
    train_df.to_csv("bitcoin_behavioral_train.csv")
    test_df.to_csv("bitcoin_behavioral_test.csv")
    print(f"Saved leakage-free splits: train={len(train_df)}, test={len(test_df)}")
