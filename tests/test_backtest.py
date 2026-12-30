"""Small books with hand-computable outcomes. No downloads needed."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import compute_metrics, run_backtest, schedule, target_weights


def example():
    dates = pd.bdate_range("2020-12-24", periods=12)
    rows = [(dates[i], name, dates[i + 1], dates[i + 6], score)
            for i in range(6) for name, score in [("A", 1), ("B", -1)]]
    signals = pd.DataFrame(rows, columns=["Date", "Ticker", "Entry", "Exit", "score"])
    # Large pre-entry gain, then a 20% rise over the first hold. Flat short.
    px = pd.DataFrame({"A": [10, 100, 90, 110, 100, 100, 120, 120, 120, 120, 120, 120],
                       "B": 100}, index=dates)
    return px, signals


def test_next_close_five_sessions_and_no_year_reset():
    px, signals = example()
    w, end = schedule(signals, "score", px.index, n=1)
    assert w.index.tolist() == list(px.index[[1, 6]])
    assert end == px.index[11]
    book = run_backtest(px, w, end, bps=0)
    assert len(book.Return.dropna()) == 10
    assert book.NAV.iloc[1] == pytest.approx(0.95)
    assert book.NAV.iloc[-1] == pytest.approx(1.10)
    assert book.Drawdown.min() == pytest.approx(-0.05)
    assert (1 + book.Return.dropna()).prod() == pytest.approx(1.10)


def test_drift_costs_money_even_with_the_same_names():
    px, signals = example()
    w, end = schedule(signals, "score", px.index, n=1)
    book = run_backtest(px, w, end, bps=0)
    # At 1.10 NAV, move (+0.60, -0.50) to (+0.55, -0.55).
    assert book.Traded.iloc[5] == pytest.approx(0.10 / 1.10)
    assert book.Net.iloc[5] == pytest.approx(0)
    assert book.Gross.iloc[5] == pytest.approx(1)
    assert book.Gross.iloc[-1] == 0


def test_flip_charges_both_sides_and_liquidation():
    px, signals = example()
    w, end = schedule(signals, "score", px.index, n=1)
    w.iloc[1] *= -1
    book = run_backtest(px * 0 + 100, w, end, bps=100)
    # Enter $1, reverse $1 into $0.99, liquidate $0.99.
    assert book.Fee.sum() == pytest.approx(0.0398)
    assert book.NAV.iloc[-1] == pytest.approx(0.9602)
    assert (1 + book.Return.dropna()).prod() == pytest.approx(0.9602)
    assert book.Traded.iloc[1:5].sum() == 0


def test_labels_cannot_choose_positions():
    px, signals = example()
    w, _ = schedule(signals, "score", px.index, 1)
    signals["ForwardReturn"] = np.nan
    pd.testing.assert_frame_equal(w, schedule(signals, "score", px.index, 1)[0])


def test_calendar_and_marks_cannot_silently_skip_dates():
    px, signals = example()
    with pytest.raises(ValueError):
        schedule(signals.drop([2, 3]), "score", px.index, 1)
    w, end = schedule(signals, "score", px.index, 1)
    px.iloc[3, 0] = np.nan
    with pytest.raises(ValueError):
        run_backtest(px, w, end)
    signals.loc[0, "Exit"] = px.index[5]
    with pytest.raises(ValueError):
        schedule(signals, "score", px.index, 1)


def test_ties_weights_and_breadth():
    s = pd.Series([1.0] * 11, index=list("ABCDEFGHIJK"))
    w = target_weights(s)
    pd.testing.assert_series_equal(w, target_weights(s[::-1]).sort_index())
    assert (w == 0.1).sum() == (w == -0.1).sum() == 5
    assert w.sum() == pytest.approx(0)
    with pytest.raises(ValueError):
        target_weights(s.iloc[:9])


def buy_hold(returns):
    prices = pd.DataFrame({"A": np.r_[1, (1 + np.asarray(returns)).cumprod()]})
    return run_backtest(prices, pd.DataFrame({"A": [1.0]}), prices.index[-1], 0)


@pytest.mark.parametrize("daily,expected", [
    ([0.1, -0.2, 0.1], -0.2), ([-0.2, 0.4], -0.2), ([0.01] * 5, 0),
])
def test_drawdown_includes_starting_capital(daily, expected):
    assert compute_metrics(buy_hold(daily))["Max DD"] == pytest.approx(expected)


def test_annualization_and_sample_standard_deviation():
    r = np.tile([0.01, -0.005], 126)
    metrics = compute_metrics(buy_hold(r))
    assert metrics["CAGR"] == pytest.approx((1.01 * 0.995) ** 126 - 1)
    assert metrics["Vol"] == pytest.approx(np.std(r, ddof=1) * np.sqrt(252))
    assert metrics["Sharpe"] == pytest.approx(0.0025 * 252 / metrics["Vol"])
    assert metrics["Traded/yr"] == pytest.approx(2)


@pytest.mark.parametrize("drift", [0.001, -0.001, 0.0])
def test_sharpe_sign(drift):
    daily = np.tile([0.01, -0.01], 100) + drift
    sharpe = compute_metrics(buy_hold(daily))["Sharpe"]
    assert np.sign(sharpe) == np.sign(drift) if drift else abs(sharpe) < 1e-10


def test_flat_nav_has_no_sharpe():
    assert np.isnan(compute_metrics(buy_hold([0, 0, 0]))["Sharpe"])
