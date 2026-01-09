import numpy as np
import pandas as pd

def compute_features(df, vol_window=10):
    """
    Converts raw prices into returns + volatility.
    This defines the market STATE.
    """
    df = df.copy()

    # Log prices
    df["log_price"] = np.log(df["Close"])

    # Log returns
    df["return"] = df["log_price"].diff()

    # Rolling volatility
    df["vol"] = df["return"].rolling(vol_window).std()

    # Drop NaNs from diff & rolling
    df = df.dropna().reset_index(drop=True)

    return df
