"""Formula and causality checks for the production features."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES, create_features, fold_features
from src.models import daily_ic


features_for_test = partial(create_features, ticker="TEST")


def make_price_df(n=100, seed=42):
    """Return a minimal OHLCV-style DataFrame with a synthetic price series."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n)))
    volume = rng.integers(1_000_000, 10_000_000, n).astype(float)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"Date": dates, "Close": close, "Volume": volume})


class TestReturns:
    def test_returns_first_row_is_nan(self):
        df = features_for_test(make_price_df())
        assert np.isnan(df['Returns'].iloc[0])

    def test_returns_formula(self):
        df = features_for_test(make_price_df())
        for i in range(1, 10):
            expected = df['Close'].iloc[i] / df['Close'].iloc[i - 1] - 1
            assert abs(df['Returns'].iloc[i] - expected) < 1e-10

    def test_returns_range_reasonable(self):
        df = features_for_test(make_price_df())
        returns = df['Returns'].dropna()
        assert returns.abs().max() < 0.30


class TestMomentum:
    def test_momentum_nan_before_window(self):
        df = features_for_test(make_price_df())
        assert df['Momentum'].iloc[:20].isna().all()

    def test_momentum_non_nan_after_window(self):
        df = features_for_test(make_price_df(n=60))
        assert df['Momentum'].iloc[20:].notna().all()

    def test_momentum_equals_rolling_sum_of_returns(self):
        df = features_for_test(make_price_df())
        for i in range(20, 30):
            expected = df['Returns'].iloc[i - 19: i + 1].sum()
            assert abs(df['Momentum'].iloc[i] - expected) < 1e-10

    def test_momentum_uses_only_past_data(self):
        """LOOK-AHEAD BIAS check: value must not change when future rows are removed."""
        df_full  = features_for_test(make_price_df(n=100))
        df_short = features_for_test(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['Momentum'].iloc[40] - df_short['Momentum'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in Momentum."


class TestVolatility:
    def test_volatility_nan_before_window(self):
        df = features_for_test(make_price_df())
        assert df['Volatility'].iloc[:20].isna().all()

    def test_volatility_non_negative(self):
        df = features_for_test(make_price_df())
        assert (df['Volatility'].dropna() >= 0).all()

    def test_volatility_equals_rolling_std(self):
        df = features_for_test(make_price_df())
        expected = df['Returns'].rolling(20).std()
        pd.testing.assert_series_equal(
            df['Volatility'].dropna().reset_index(drop=True),
            expected.dropna().reset_index(drop=True),
            check_names=False
        )

    def test_volatility_uses_only_past_data(self):
        df_full  = features_for_test(make_price_df(n=100))
        df_short = features_for_test(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['Volatility'].iloc[40] - df_short['Volatility'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in Volatility."

    def test_log_volatility_finite_after_finalize(self):
        df = features_for_test(make_price_df()).dropna()
        df = fold_features(df, df)[0]
        assert np.isfinite(df['Volatility']).all()


class TestMeanReversion:
    def test_mean_reversion_nan_before_window(self):
        df = features_for_test(make_price_df())
        assert df['MeanReversion'].iloc[:19].isna().all()

    def test_mean_reversion_formula(self):
        df = features_for_test(make_price_df())
        rolling_mean = df['Close'].rolling(20).mean()
        expected = df['Close'] / rolling_mean - 1
        pd.testing.assert_series_equal(
            df['MeanReversion'].dropna().reset_index(drop=True),
            expected.dropna().reset_index(drop=True),
            check_names=False
        )

    def test_mean_reversion_uses_only_past_data(self):
        df_full  = features_for_test(make_price_df(n=100))
        df_short = features_for_test(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['MeanReversion'].iloc[40] - df_short['MeanReversion'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in MeanReversion."

    def test_mean_reversion_centred_near_zero(self):
        df = features_for_test(make_price_df(n=500)).dropna()
        assert abs(df['MeanReversion'].mean()) < 0.10


class TestVolumeSignal:
    def test_volume_signal_nan_before_window(self):
        df = features_for_test(make_price_df())
        assert df['VolumeSignal'].iloc[:19].isna().all()

    def test_volume_signal_positive(self):
        df = features_for_test(make_price_df()).dropna()
        assert (df['VolumeSignal'] > 0).all()

    def test_volume_signal_formula(self):
        df = features_for_test(make_price_df())
        expected = df['Volume'] / df['Volume'].rolling(20).mean()
        pd.testing.assert_series_equal(
            df['VolumeSignal'].dropna().reset_index(drop=True),
            expected.dropna().reset_index(drop=True),
            check_names=False
        )

    def test_log_volume_signal_finite_after_finalize(self):
        df = features_for_test(make_price_df()).dropna()
        df = fold_features(df, df)[0]
        assert np.isfinite(df['VolumeSignal']).all()

    def test_volume_signal_uses_only_past_data(self):
        df_full  = features_for_test(make_price_df(n=100))
        df_short = features_for_test(make_price_df(n=100).iloc[:50].copy())
        assert abs(df_full['VolumeSignal'].iloc[40] - df_short['VolumeSignal'].iloc[40]) < 1e-10, \
            "LOOK-AHEAD BIAS detected in VolumeSignal."


class TestForwardReturn:
    def test_forward_return_nan_at_tail(self):
        df = features_for_test(make_price_df())
        assert df['ForwardReturn'].iloc[-6:].isna().all()

    def test_forward_return_formula(self):
        df = features_for_test(make_price_df())
        for i in range(20, 40):
            expected = df['Close'].iloc[i + 6] / df['Close'].iloc[i + 1] - 1
            assert abs(df['ForwardReturn'].iloc[i] - expected) < 1e-10

    def test_forward_return_reacts_to_future_price_change(self):
        """Sanity check: target MUST reference future data."""
        prices = make_price_df(n=60)
        df_orig = features_for_test(prices)
        prices_mod = prices.copy()
        prices_mod.loc[prices_mod.index[30], 'Close'] *= 1.10
        df_mod = features_for_test(prices_mod)
        assert df_orig['ForwardReturn'].iloc[24] != df_mod['ForwardReturn'].iloc[24], \
            "ForwardReturn did not react to a future price change — target may be mis-specified."

    def test_forward_return_nan_only_at_tail(self):
        df = features_for_test(make_price_df(n=60))
        body_nan_count = df['ForwardReturn'].iloc[:-6].isna().sum()
        assert body_nan_count == 0


class TestFinalize:
    def test_winsorize_clips_extremes(self):
        df = features_for_test(make_price_df(n=500)).dropna()
        df_fin = fold_features(df, df)[0]
        for feat in FEATURES:
            lo, hi = df[feat].quantile([0.01, 0.99])
            if feat in ["Volatility", "VolumeSignal"]:
                lo, hi = np.log([lo, hi])
            assert df_fin[feat].min() == pytest.approx(lo)
            assert df_fin[feat].max() == pytest.approx(hi)

    def test_finalize_preserves_row_count(self):
        df = features_for_test(make_price_df()).dropna()
        df_fin = fold_features(df, df)[0]
        assert len(df_fin) == len(df)

    def test_log_transforms_are_finite(self):
        df = features_for_test(make_price_df()).dropna()
        df_fin = fold_features(df, df)[0]
        assert np.isfinite(df_fin['Volatility']).all()
        assert np.isfinite(df_fin['VolumeSignal']).all()


class TestIC:
    def _compute_ic(self, feature_vals, return_vals):
        frame = pd.DataFrame({"Date": 1, "score": feature_vals, "ForwardReturn": return_vals})
        return daily_ic(frame, "score").iloc[0]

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

    def test_mean_ic_positive_for_constructed_signal(self):
        rng = np.random.default_rng(99)
        rows = []
        for d in pd.date_range("2020-01-01", periods=50, freq="B"):
            for _ in range(10):
                feat = rng.normal()
                ret  = 0.03 * feat + rng.normal(0, 0.02)
                rows.append({"Date": d, "Feature": feat, "ForwardReturn": ret})
        df = pd.DataFrame(rows)
        assert daily_ic(df, "Feature").mean() > 0


class TestDataIntegrity:
    def test_ticker_column_populated(self):
        df = features_for_test(make_price_df(), ticker="AAPL")
        assert (df['Ticker'] == "AAPL").all()

    def test_no_duplicate_dates_per_ticker(self):
        df = features_for_test(make_price_df()).dropna()
        assert not df.duplicated(subset=['Date', 'Ticker']).any()

    def test_combined_df_sortable_by_date(self):
        dfs = [features_for_test(make_price_df(seed=i * 7), ticker=t).dropna()
               for i, t in enumerate(["AAPL", "MSFT", "GOOGL"])]
        combined = pd.concat(dfs, ignore_index=True)
        sorted_df = combined.sort_values(by=['Date', 'Ticker']).reset_index(drop=True)
        assert (sorted_df['Date'].diff().dropna() >= pd.Timedelta(0)).all()

    def test_dropna_removes_all_feature_nans(self):
        df = features_for_test(make_price_df()).dropna()
        feature_cols = ['Returns', 'Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal']
        assert df[feature_cols].isna().sum().sum() == 0

    def test_all_expected_columns_present(self):
        df = features_for_test(make_price_df())
        for col in ['Date', 'Close', 'Volume', 'Returns', 'Momentum',
                    'Volatility', 'MeanReversion', 'VolumeSignal',
                    'ForwardReturn', 'Ticker']:
            assert col in df.columns, f"Missing column: {col}"

class TestEdgeCases:
    def test_constant_price_zero_returns_and_volatility(self):
        n = 50
        df = features_for_test(pd.DataFrame({
            "Date":   pd.date_range("2020-01-01", periods=n, freq="B"),
            "Close":  np.full(n, 100.0),
            "Volume": np.full(n, 1_000_000.0),
        }))
        assert (df['Returns'].dropna() == 0.0).all()
        assert (df['Volatility'].dropna() == 0.0).all()

    def test_all_features_finite_after_warmup(self):
        df = features_for_test(make_price_df(n=200)).dropna()
        for col in ['Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal', 'ForwardReturn']:
            assert np.isfinite(df[col]).all(), f"Non-finite values found in {col}."

    def test_large_price_spike_does_not_break_pipeline(self):
        prices = make_price_df(n=60)
        prices.loc[30, 'Close'] *= 1.50
        df = features_for_test(prices).dropna()
        assert len(df) > 0
        assert np.isfinite(df['Momentum']).all()

    def test_zero_volume_day_produces_no_inf(self):
        prices = make_price_df(n=60)
        prices.loc[30, 'Volume'] = 0.0
        df = features_for_test(prices)
        vol_signal = df['VolumeSignal'].replace(0, np.nan).dropna()
        assert np.isfinite(vol_signal).all()
