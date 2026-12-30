"""Explicit downloads and validation for the fixed research sample."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
START, END = "2010-01-01", "2026-01-01"  # exclusive end
sectors = {
    "tech": ["AAPL", "MSFT", "GOOGL", "META", "NVDA"],
    "finance": ["JPM", "GS", "BAC", "WFC"],
    "consumer": ["AMZN", "WMT", "COST", "TGT"],
    "healthcare": ["JNJ", "PFE", "UNH", "MRNA"],
    "energy": ["XOM", "CVX"],
}
STOCKS = [ticker for group in sectors.values() for ticker in group]


def clean_bars(df, ticker):
    """Accept flat columns or a single yfinance (Price, Ticker) frame."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if set(df.columns.get_level_values(1)) != {ticker}:
            raise ValueError(f"{ticker}: unexpected ticker in cache")
        df.columns = df.columns.get_level_values(0)
    if "Adj Close" in df:
        df["Close"] = df["Adj Close"]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    df = df.loc[(df.index >= START) & (df.index < END), ["Close", "Volume"]].sort_index()
    if df.empty or not df.index.is_unique:
        raise ValueError(f"{ticker}: empty or duplicate dates")
    if not np.isfinite(df.values).all() or (df.Close <= 0).any() or (df.Volume < 0).any():
        raise ValueError(f"{ticker}: invalid prices or volume")
    return df


def load_data(folder=RAW):
    bars = {}
    for ticker in ["SPY", *STOCKS]:
        path = folder / f"{ticker}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.name}. Run python -m src.data_loader")
        bars[ticker] = clean_bars(pd.read_parquet(path), ticker)

    calendar = bars["SPY"].index
    if (len(calendar) != 4024 or calendar[0] != pd.Timestamp("2010-01-04")
            or calendar[-1] != pd.Timestamp("2025-12-31")):
        raise ValueError("Incomplete SPY history for 2010-2025")
    for ticker in STOCKS:
        # Allow later listings, never compress a missing session into a one-day return.
        dates = bars[ticker].index
        first = {"META": "2012-05-18", "MRNA": "2018-12-07"}.get(ticker, "2010-01-04")
        if not dates.equals(calendar[calendar >= first]):
            raise ValueError(f"{ticker}: unexpected date range or gap in history")
    return bars


def download_missing(folder=RAW):
    folder.mkdir(parents=True, exist_ok=True)
    for ticker in ["SPY", *STOCKS]:
        path = folder / f"{ticker}.parquet"
        if path.exists():
            continue
        import yfinance as yf

        print(f"Downloading {ticker}...")
        raw = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
        clean_bars(raw, ticker).to_parquet(path)
    return load_data(folder)


if __name__ == "__main__":
    bars = download_missing()
    print(f"{len(bars)} series checked, {len(bars['SPY'])} sessions")
