"""Integration checks using synthetic data and the small published tables."""

import numpy as np
import pandas as pd

from src.models import SCORES
from src.report import RESULTS, evaluate, results_table


def test_benchmark_matches_exact_dates_and_every_strategy_uses_the_same_book():
    dates = pd.bdate_range("2021-12-21", periods=15)
    bars = {"SPY": pd.DataFrame({"Close": np.arange(100, 115)}, index=dates)}
    rows = []
    for j, ticker in enumerate("ABCDEFGHIJ"):
        bars[ticker] = pd.DataFrame({"Close": np.full(15, 50.0)}, index=dates)
        for i in range(9):
            rows.append({"Date": dates[i], "Entry": dates[i + 1], "Exit": dates[i + 6],
                         "Ticker": ticker, "ForwardReturn": 0, **dict.fromkeys(SCORES, j)})
    summary, costs, annual, books = evaluate(pd.DataFrame(rows), bars)
    spy = books["SPY"]
    assert spy.index.equals(dates[1:12])
    np.testing.assert_allclose(spy.NAV, np.arange(101, 112) / 101)
    for name in SCORES:
        assert books[name].index.equals(spy.index)
        assert summary.loc[name, "CAGR"] < 0
        assert np.isclose((1 + annual[name]).prod(), books[name].NAV.iloc[-1])
    assert (costs.loc[costs.bps == 0, "CAGR"] == 0).all()


def test_published_table_matches_sensitivity():
    summary = pd.read_csv(RESULTS / "summary.csv", index_col=0)
    costs = pd.read_csv(RESULTS / "costs.csv")
    offsets = pd.read_csv(RESULTS / "offsets.csv", index_col=0)
    assert len(results_table(summary).splitlines()) == len(summary) + 2
    np.testing.assert_allclose(costs.loc[costs.bps == 5, "CAGR"], summary.loc[SCORES, "CAGR"])
    np.testing.assert_allclose(offsets.loc[0, SCORES], summary.loc[SCORES, "CAGR"])
