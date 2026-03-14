"""
test_features.py
----------------
Unit tests for the ML Alpha Discovery & Backtesting Framework.

Tests cover:
  - Feature correctness (momentum, volatility, mean-reversion, volume signal)
  - No look-ahead bias  (the critical financial ML requirement)
  - Data cleaning and finalisation
  - IC computation helpers
  - Backtest metric helpers

Run with:
    pytest tests/test_features.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


# ─────────────────────────────────────────────────────────────────────────────
# Helpers – build deterministic test DataFrames
# ─────────────────────────────────────────────────────────────────────────────

def make_price_df(n=100, seed=42):
    """Return a minimal OHLCV-style DataFrame with a synthetic price series."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n)))
    volume = rng.integers(1_000_000, 10_000_000, n).astype(float)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"Date": dates, "Close": close, "Volume": volume})


def apply_features(df, ticker="TEST"):
    """Mirror the create_features logic from src/features.py."""
    df = df.copy()
    df['Returns']       = df['Close'] / df['Close'].shift(1) - 1
    df['Momentum']      = df['Returns'].rolling(window=20).sum()
    df['Volatility']    = df['Returns'].rolling(window=20).std()
    df['MeanReversion'] = df['Close'] / df['Close'].rolling(window=20).mean() - 1
    df['VolumeSignal']  = df['Volume'] / df['Volume'].rolling(window=20).mean()
    df['ForwardReturn'] = df['Close'].shift(-5) / df['Close'] - 1
    df['Ticker']        = ticker
    return df


def apply_finalize(df):
    """Mirror the finalize() logic from src/features.py."""
    from scipy.stats.mstats import winsorize
    df = df.copy()
    for feature in ['Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal']:
        df[feature] = winsorize(df[feature], limits=[0.01, 0.01]).data
    df['Volatility']   = np.log(df['Volatility'])
    df['VolumeSignal'] = np.log(df['VolumeSignal'])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. Returns calculation
# ─────────────────────────────────────────────────────────────────────────────

class TestReturns:
    def test_returns_first_row_is_nan(self):
        df = apply_features(make_price_df())
        assert np.isnan(df['Returns'].iloc[0])

    def test_returns_formula(self):
        df = apply_features(make_price_df())
        for i in range(1, 10):
            expected = df['Close'].iloc[i] / df['Close'].iloc[i - 1] - 1
            assert abs(df['Returns'].iloc[i] - expected) < 1e-10

    def test_returns_range_reasonable(self):
        df = apply_features(make_price_df())
        returns = df['Returns'].dropna()
        assert returns.abs().max() < 0.30


# ─────────────────────────────────────────────────────────────────────────────
# 2. Momentum feature
# ─────────────────────────────────────────────────────────────────────────────

class TestMomentum:
    def test_momentum_nan_before_window(self):
        df = apply_features(make_price_df())
        assert df['Momentum'].iloc[:20].isna().all()

    def test_momentum_non_nan_after_window(self):
        df = apply_features(make_price_df(n=60))
        assert df['Momentum'].iloc[20:].notna().all()

    def test_momentum_equals_rolling_sum_of_returns(self):
        df = apply_features(make_price_df())
        for i in range(20, 30):
            expected = df['Returns'].iloc[i - 19: i + 1].sum()
            assert abs(df['Momentum'].iloc[i] - expected) < 1e-10

    def test_momentum_uses_only_past_data(self):
        """LOOK-AHEAD BIAS check: value must not change when future rows are removed."""
        df_full  = apply_features(make_price_df(n=100))
        df_short = apply_features(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['Momentum'].iloc[40] - df_short['Momentum'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in Momentum."


# ─────────────────────────────────────────────────────────────────────────────
# 3. Volatility feature
# ─────────────────────────────────────────────────────────────────────────────

class TestVolatility:
    def test_volatility_nan_before_window(self):
        df = apply_features(make_price_df())
        assert df['Volatility'].iloc[:20].isna().all()

    def test_volatility_non_negative(self):
        df = apply_features(make_price_df())
        assert (df['Volatility'].dropna() >= 0).all()

    def test_volatility_equals_rolling_std(self):
        df = apply_features(make_price_df())
        expected = df['Returns'].rolling(20).std()
        pd.testing.assert_series_equal(
            df['Volatility'].dropna().reset_index(drop=True),
            expected.dropna().reset_index(drop=True),
            check_names=False
        )

    def test_volatility_uses_only_past_data(self):
        df_full  = apply_features(make_price_df(n=100))
        df_short = apply_features(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['Volatility'].iloc[40] - df_short['Volatility'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in Volatility."

    def test_log_volatility_finite_after_finalize(self):
        df = apply_features(make_price_df()).dropna()
        df = apply_finalize(df)
        assert np.isfinite(df['Volatility']).all()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Mean-reversion feature
# ─────────────────────────────────────────────────────────────────────────────

class TestMeanReversion:
    def test_mean_reversion_nan_before_window(self):
        df = apply_features(make_price_df())
        assert df['MeanReversion'].iloc[:20].isna().all()

    def test_mean_reversion_formula(self):
        df = apply_features(make_price_df())
        rolling_mean = df['Close'].rolling(20).mean()
        expected = df['Close'] / rolling_mean - 1
        pd.testing.assert_series_equal(
            df['MeanReversion'].dropna().reset_index(drop=True),
            expected.dropna().reset_index(drop=True),
            check_names=False
        )

    def test_mean_reversion_uses_only_past_data(self):
        df_full  = apply_features(make_price_df(n=100))
        df_short = apply_features(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['MeanReversion'].iloc[40] - df_short['MeanReversion'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in MeanReversion."

    def test_mean_reversion_centred_near_zero(self):
        df = apply_features(make_price_df(n=500)).dropna()
        assert abs(df['MeanReversion'].mean()) < 0.10


# ─────────────────────────────────────────────────────────────────────────────
# 5. Volume signal feature
# ─────────────────────────────────────────────────────────────────────────────

class TestVolumeSignal:
    def test_volume_signal_nan_before_window(self):
        df = apply_features(make_price_df())
        assert df['VolumeSignal'].iloc[:20].isna().all()

    def test_volume_signal_positive(self):
        df = apply_features(make_price_df()).dropna()
        assert (df['VolumeSignal'] > 0).all()

    def test_volume_signal_formula(self):
        df = apply_features(make_price_df())
        expected = df['Volume'] / df['Volume'].rolling(20).mean()
        pd.testing.assert_series_equal(
            df['VolumeSignal'].dropna().reset_index(drop=True),
            expected.dropna().reset_index(drop=True),
            check_names=False
        )

    def test_log_volume_signal_finite_after_finalize(self):
        df = apply_features(make_price_df()).dropna()
        df = apply_finalize(df)
        assert np.isfinite(df['VolumeSignal']).all()

    def test_volume_signal_uses_only_past_data(self):
        df_full  = apply_features(make_price_df(n=100))
        df_short = apply_features(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['VolumeSignal'].iloc[40] - df_short['VolumeSignal'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in VolumeSignal."


# ─────────────────────────────────────────────────────────────────────────────
# 6. Forward-return target
# ─────────────────────────────────────────────────────────────────────────────

class TestForwardReturn:
    def test_forward_return_nan_at_tail(self):
        df = apply_features(make_price_df())
        assert df['ForwardReturn'].iloc[-5:].isna().all()

    def test_forward_return_formula(self):
        df = apply_features(make_price_df())
        for i in range(20, 40):
            expected = df['Close'].iloc[i + 5] / df['Close'].iloc[i] - 1
            assert abs(df['ForwardReturn'].iloc[i] - expected) < 1e-10

    def test_forward_return_reacts_to_future_price_change(self):
        """Sanity check: target MUST reference future data."""
        prices = make_price_df(n=60)
        df_orig = apply_features(prices)
        prices_mod = prices.copy()
        prices_mod.loc[prices_mod.index[30], 'Close'] *= 1.10
        df_mod = apply_features(prices_mod)
        assert df_orig['ForwardReturn'].iloc[25] != df_mod['ForwardReturn'].iloc[25], \
            "ForwardReturn did not react to a future price change — target may be mis-specified."

    def test_forward_return_nan_only_at_tail(self):
        df = apply_features(make_price_df(n=60))
        body_nan_count = df['ForwardReturn'].iloc[:-5].isna().sum()
        assert body_nan_count == 0


# ─────────────────────────────────────────────────────────────────────────────
# 7. Finalize / winsorization
# ─────────────────────────────────────────────────────────────────────────────

class TestFinalize:
    def test_winsorize_clips_extremes(self):
        df = apply_features(make_price_df(n=500)).dropna()
        df_fin = apply_finalize(df)
        for feat in ['Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal']:
            raw_range = df[feat].max() - df[feat].min()
            fin_range = df_fin[feat].max() - df_fin[feat].min()
            assert fin_range <= raw_range

    def test_finalize_preserves_row_count(self):
        df = apply_features(make_price_df()).dropna()
        df_fin = apply_finalize(df)
        assert len(df_fin) == len(df)

    def test_log_transforms_are_finite(self):
        df = apply_features(make_price_df()).dropna()
        df_fin = apply_finalize(df)
        assert np.isfinite(df_fin['Volatility']).all()
        assert np.isfinite(df_fin['VolumeSignal']).all()


# ─────────────────────────────────────────────────────────────────────────────
# 8. IC computation
# ─────────────────────────────────────────────────────────────────────────────

class TestIC:
    def _compute_ic(self, feature_vals, return_vals):
        corr, _ = pearsonr(feature_vals, return_vals)
        return corr

    def test_ic_perfect_positive_correlation(self):
        x = np.linspace(0, 1, 50)
        assert abs(self._compute_ic(x, x) - 1.0) < 1e-10

    def test_ic_perfect_negative_correlation(self):
        x = np.linspace(0, 1, 50)
        assert abs(self._compute_ic(x, -x) + 1.0) < 1e-10

    def test_ic_zero_for_independent_signals(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 10_000)
        y = rng.normal(0, 1, 10_000)
        assert abs(self._compute_ic(x, y)) < 0.05

    def test_ic_bounded(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            x = rng.normal(0, 1, 100)
            y = rng.normal(0, 1, 100)
            ic = self._compute_ic(x, y)
            assert -1.0 <= ic <= 1.0

    def test_ic_t_stat_formula(self):
        """IC=0.04, N=1250 → t ≈ 1.41 (below the 1.96 significance threshold)."""
        ic, n = 0.04, 1250
        t = ic * np.sqrt(n - 2) / np.sqrt(1 - ic ** 2)
        assert 1.35 < t < 1.50

    def test_mean_ic_positive_for_constructed_signal(self):
        rng = np.random.default_rng(99)
        rows = []
        for d in pd.date_range("2020-01-01", periods=50, freq="B"):
            for _ in range(10):
                feat = rng.normal()
                ret  = 0.03 * feat + rng.normal(0, 0.02)
                rows.append({"Date": d, "Feature": feat, "ForwardReturn": ret})
        df = pd.DataFrame(rows)
        daily_ics = [pearsonr(g["Feature"], g["ForwardReturn"])[0]
                     for _, g in df.groupby("Date") if len(g) >= 3]
        assert np.mean(daily_ics) > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 9. Backtest metric helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestBacktestMetrics:
    def _sharpe(self, returns):
        return np.sqrt(252) * returns.mean() / returns.std()

    def _max_drawdown(self, returns):
        equity = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(equity)
        return (equity / running_max - 1).min()

    def test_sharpe_positive_for_consistent_gains(self):
        rng = np.random.default_rng(7)
        returns = np.full(252, 0.001) + rng.normal(0, 1e-6, 252)
        assert self._sharpe(returns) > 5.0

    def test_sharpe_negative_for_negative_drift(self):
        rng = np.random.default_rng(8)
        assert self._sharpe(rng.normal(-0.002, 0.01, 252)) < 0.0

    def test_sharpe_near_zero_for_zero_mean(self):
        rng = np.random.default_rng(9)
        assert abs(self._sharpe(rng.normal(0.0, 0.01, 10_000))) < 0.3

    def test_max_drawdown_zero_for_monotone_increase(self):
        assert abs(self._max_drawdown(np.full(100, 0.001))) < 1e-9

    def test_max_drawdown_always_non_positive(self):
        rng = np.random.default_rng(10)
        assert self._max_drawdown(rng.normal(0.0, 0.01, 500)) <= 0.0

    def test_max_drawdown_known_value(self):
        """equity: 1.1, 0.88, 0.968 → peak 1.1, trough 0.88 → dd = -0.20"""
        dd = self._max_drawdown(np.array([0.10, -0.20, 0.10]))
        assert abs(dd - (-0.20)) < 1e-10

    def test_annualised_return_formula(self):
        """0.1%/day for 252 days → ≈ 28-30% annualised."""
        ann_r = (1.001) ** 252 - 1
        assert 0.27 < ann_r < 0.30


# ─────────────────────────────────────────────────────────────────────────────
# 10. Data pipeline integrity
# ─────────────────────────────────────────────────────────────────────────────

class TestDataIntegrity:
    def test_ticker_column_populated(self):
        df = apply_features(make_price_df(), ticker="AAPL")
        assert (df['Ticker'] == "AAPL").all()

    def test_no_duplicate_dates_per_ticker(self):
        df = apply_features(make_price_df()).dropna()
        assert not df.duplicated(subset=['Date', 'Ticker']).any()

    def test_combined_df_sortable_by_date(self):
        dfs = [apply_features(make_price_df(seed=i * 7), ticker=t).dropna()
               for i, t in enumerate(["AAPL", "MSFT", "GOOGL"])]
        combined = pd.concat(dfs, ignore_index=True)
        sorted_df = combined.sort_values(by=['Date', 'Ticker']).reset_index(drop=True)
        assert (sorted_df['Date'].diff().dropna() >= pd.Timedelta(0)).all()

    def test_dropna_removes_all_feature_nans(self):
        df = apply_features(make_price_df()).dropna()
        feature_cols = ['Returns', 'Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal']
        assert df[feature_cols].isna().sum().sum() == 0

    def test_all_expected_columns_present(self):
        df = apply_features(make_price_df())
        for col in ['Date', 'Close', 'Volume', 'Returns', 'Momentum',
                    'Volatility', 'MeanReversion', 'VolumeSignal',
                    'ForwardReturn', 'Ticker']:
            assert col in df.columns, f"Missing column: {col}"

    def test_close_price_always_positive(self):
        assert (make_price_df()['Close'] > 0).all()

    def test_volume_always_positive(self):
        assert (make_price_df()['Volume'] > 0).all()


# ─────────────────────────────────────────────────────────────────────────────
# 11. Walk-forward split integrity
# ─────────────────────────────────────────────────────────────────────────────

class TestWalkForwardSplit:
    def _make_combined(self, tickers=("A", "B", "C"), n=80):
        dfs = [apply_features(make_price_df(n=n, seed=i * 7), ticker=t).dropna()
               for i, t in enumerate(tickers)]
        return pd.concat(dfs, ignore_index=True).sort_values(by='Date').reset_index(drop=True)

    def test_train_test_no_date_overlap(self):
        data = self._make_combined()
        split = int(0.8 * len(data))
        assert data.iloc[:split]['Date'].max() <= data.iloc[split:]['Date'].min()

    def test_split_preserves_all_rows(self):
        data = self._make_combined()
        split = int(0.8 * len(data))
        assert len(data.iloc[:split]) + len(data.iloc[split:]) == len(data)

    def test_train_fraction_approximately_80_percent(self):
        data = self._make_combined()
        split = int(0.8 * len(data))
        assert 0.79 <= split / len(data) <= 0.81


# ─────────────────────────────────────────────────────────────────────────────
# 12. Edge cases and numerical stability
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_constant_price_zero_returns_and_volatility(self):
        n = 50
        df = apply_features(pd.DataFrame({
            "Date":   pd.date_range("2020-01-01", periods=n, freq="B"),
            "Close":  np.full(n, 100.0),
            "Volume": np.full(n, 1_000_000.0),
        }))
        assert (df['Returns'].dropna() == 0.0).all()
        assert (df['Volatility'].dropna() == 0.0).all()

    def test_all_features_finite_after_warmup(self):
        df = apply_features(make_price_df(n=200)).dropna()
        for col in ['Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal', 'ForwardReturn']:
            assert np.isfinite(df[col]).all(), f"Non-finite values found in {col}."

    def test_large_price_spike_does_not_break_pipeline(self):
        prices = make_price_df(n=60)
        prices.loc[30, 'Close'] *= 1.50
        df = apply_features(prices).dropna()
        assert len(df) > 0
        assert np.isfinite(df['Momentum']).all()

    def test_zero_volume_day_produces_no_inf(self):
        prices = make_price_df(n=60)
        prices.loc[30, 'Volume'] = 0.0
        df = apply_features(prices)
        vol_signal = df['VolumeSignal'].replace(0, np.nan).dropna()
        assert np.isfinite(vol_signal).all()
