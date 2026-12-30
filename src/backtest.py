"""A single book rebalanced every five sessions and marked at daily closes."""

import numpy as np
import pandas as pd

from .features import HOLD

BASE_BPS = 5
COSTS = (0, 1, BASE_BPS, 10, 20)


def target_weights(scores, n=5):
    if n < 1 or len(scores) < 2 * n or not np.isfinite(scores).all():
        raise ValueError("Need finite scores for two disjoint legs")
    # Stable sort after ticker order makes boundary ties reproducible.
    ranked = scores.sort_index().sort_values(kind="stable")
    weights = pd.Series(0.0, index=scores.index)
    weights.loc[ranked.index[:n]] = -0.5 / n
    weights.loc[ranked.index[-n:]] = 0.5 / n
    return weights


def schedule(predictions, score, calendar, n=5):
    """Use one continuous grid across refits. Do not select on realised returns."""
    dates = pd.DatetimeIndex(predictions.Date.unique()).sort_values()
    if dates.empty or predictions.duplicated(["Date", "Ticker"]).any():
        raise ValueError("Expected one forecast per eligible ticker and date")
    start = calendar.get_loc(dates[0])
    if not dates.equals(calendar[start:len(calendar) - HOLD - 1]):
        raise ValueError("Expected consecutive signal dates with full holding periods")
    signals = dates[::HOLD]
    targets = {}
    for date, block in predictions.loc[predictions.Date.isin(signals)].groupby("Date"):
        i = calendar.get_loc(date)
        entry, exit_date = calendar[i + 1], calendar[i + HOLD + 1]
        if not block.Entry.eq(entry).all() or not block.Exit.eq(exit_date).all():
            raise ValueError("Label dates disagree with the trading calendar")
        targets[entry] = target_weights(block.set_index("Ticker")[score], n)
    return pd.DataFrame(targets).T.fillna(0.0), exit_date


def run_backtest(prices, targets, end, bps=BASE_BPS):
    """Self-financing trades at adjusted closes, sized on pre-trade NAV.

    Positions are signed dollars. Price moves change the book before the next
    trade. Cash earns zero, including short proceeds. Liquidate on the last day.
    """
    if not 0 <= bps < 10000 or targets.empty:
        raise ValueError("Invalid costs or targets")
    if not targets.index.is_unique or not targets.index.is_monotonic_increasing:
        raise ValueError("Expected unique chronological trades")
    px = prices.loc[targets.index[0]:end, targets.columns]
    if end not in px.index or targets.index[-1] >= end or not targets.index.isin(px.index).all():
        raise ValueError("Unmatched trade dates")
    if not np.isfinite(targets.values).all():
        raise ValueError("Invalid weights")

    # Missing prices before an IPO are fine only while the position is zero.
    trades = dict(zip(targets.index, targets.to_numpy()))
    trades[end] = np.zeros(len(targets.columns))
    positions = np.zeros(len(targets.columns))
    nav = 1.0
    rows = []
    values = px.to_numpy()
    for i, date in enumerate(px.index):
        held = positions != 0
        if i:
            positions_before = positions.sum()
            positions[held] *= values[i, held] / values[i - 1, held]
            nav += positions.sum() - positions_before
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError("Missing mark or non-positive NAV")
        traded = fee = 0.0
        if date in trades:
            desired = nav * trades[date]
            traded = np.abs(desired - positions).sum() / nav
            fee = nav * traded * bps / 10000
            nav -= fee
            if nav <= 0:
                raise ValueError("Costs exceed capital")
            positions = desired
        marks = values[i, positions != 0]
        if not np.isfinite(marks).all() or (marks <= 0).any():
            raise ValueError("Missing or invalid held price")
        rows.append((nav, traded, fee, np.abs(positions).sum() / nav, positions.sum() / nav))

    book = pd.DataFrame(rows, index=px.index, columns=["NAV", "Traded", "Fee", "Gross", "Net"])
    # Entry is the base close, not an extra elapsed day. Include its fee
    # in the first close-to-close observation for return statistics.
    book["Return"] = book.NAV.pct_change(fill_method=None)
    book.iloc[1, book.columns.get_loc("Return")] = book.NAV.iloc[1] - 1
    book["Drawdown"] = book.NAV / book.NAV.cummax().clip(lower=1.0) - 1
    return book


def compute_metrics(book):
    daily = book.Return.iloc[1:]
    vol = daily.std() * np.sqrt(252)
    return {
        "CAGR": book.NAV.iloc[-1] ** (252 / len(daily)) - 1,
        "Vol": vol,
        "Sharpe": daily.mean() * 252 / vol if vol > 0 else np.nan,
        "Max DD": book.Drawdown.min(),
        "Traded/yr": book.Traded.sum() * 252 / len(daily),
    }
