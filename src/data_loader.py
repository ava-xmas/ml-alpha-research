import yfinance as yf
import pandas as pd
import pathlib as pl
import pyarrow as pa

sectors = {
    "tech": ["AAPL", "MSFT", "GOOGL", "META", "NVDA"],
    "finance": ["JPM", "GS", "BAC", "WFC"],
    "consumer": ["AMZN", "WMT", "COST", "TGT"],
    "healthcare": ["JNJ", "PFE", "UNH", "MRNA"],
    "energy": ["XOM", "CVX"],
    "index": ["SPY", "QQQ"]
}

def fetch_stock_data(ticker):
    print(f"Downloading {ticker}...")
    return yf.download(ticker, start= "2010-01-01")

for (key, val) in sectors.items():
    for ticker in val:
        filename = f"data/raw/{ticker}.parquet"
        
        if pl.Path(filename).exists():
            continue
        data = fetch_stock_data(ticker)
        data.to_parquet(filename)