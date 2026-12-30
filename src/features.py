"""Trailing features and the separately dated, tradable target."""

import numpy as np
import pandas as pd

from .data_loader import STOCKS

FEATURES = ["Momentum", "Volatility", "MeanReversion", "VolumeSignal"]
HOLD = 5


def create_features(df, ticker):
    df = df.copy()
    if "Date" not in df:
        df = df.reset_index(names="Date")
    if not df.Date.is_monotonic_increasing or not df.Date.is_unique:
        raise ValueError("Expected one row per session in chronological order")
    df["Ticker"] = ticker
    df["Returns"] = df.Close.pct_change(fill_method=None)
    df["Momentum"] = df.Returns.rolling(20).sum()
    df["Volatility"] = df.Returns.rolling(20).std()
    df["MeanReversion"] = df.Close / df.Close.rolling(20).mean() - 1
    df["VolumeSignal"] = df.Volume / df.Volume.rolling(20).mean().replace(0, np.nan)

    # A signal after today's close can first trade at tomorrow's close.
    df["Entry"] = df.Date.shift(-1)
    df["Exit"] = df.Date.shift(-(HOLD + 1))
    df["ForwardReturn"] = df.Close.shift(-(HOLD + 1)) / df.Close.shift(-1) - 1
    return df


def build_panel(bars):
    frames = [create_features(bars[t], t) for t in STOCKS]
    panel = pd.concat(frames, ignore_index=True)
    # The loader rejects missing bars. Only the common end of the sample
    # lacks outcomes. Eligibility within a date depends on features alone.
    last_signal = bars["SPY"].index[-HOLD - 2]
    panel = panel.loc[panel.Date <= last_signal].dropna(subset=FEATURES)
    if not np.isfinite(panel.ForwardReturn).all():
        raise ValueError("Missing outcome inside the sample")
    return panel.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def finalize(df, bounds):
    """Apply training quantiles to either split, then log the two ratios/scales."""
    x = df[FEATURES].clip(bounds.iloc[0], bounds.iloc[1], axis=1)
    for col in ["Volatility", "VolumeSignal"]:
        x[col] = np.log(x[col].clip(lower=1e-12))
    return x


def fold_features(train, test):
    bounds = train[FEATURES].quantile([0.01, 0.99])
    return finalize(train, bounds), finalize(test, bounds)
