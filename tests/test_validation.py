import numpy as np
import pandas as pd
import pytest

from src.data_loader import clean_bars, load_data
from src.features import create_features, fold_features
from src.models import daily_ic, hac_se, walk_forward, fit_predict, LEARNED


def sample():
    dates = pd.bdate_range("2014-08-01", "2016-01-25")
    rng = np.random.default_rng(42)
    frames = []
    for t in "ABC":
        df = pd.DataFrame({"Close": rng.lognormal(4, 0.1, len(dates)),
                           "Volume": rng.integers(1, 100, len(dates))}, index=dates)
        frames.append(create_features(df, t).dropna())
    return pd.concat(frames, ignore_index=True)


def test_dates_stay_together_and_labels_are_observed():
    panel = sample()
    splits = list(walk_forward(panel, 2015))
    assert len(splits) == 2
    assert len(splits[1][1]) > len(splits[0][1])
    for year, train, test in splits:
        assert train.Exit.max() < test.Date.min()
        assert test.Date.dt.year.eq(year).all()
        assert test.groupby("Date").size().eq(3).all()
        assert train.groupby("Date").size().eq(3).all()
        prior = panel[panel.Date < test.Date.min()]
        assert prior.Date.nunique() - train.Date.nunique() == 6
    assert sum(len(s[2]) for s in splits) == panel.Date.dt.year.ge(2015).sum()


def test_test_extremes_cannot_change_train_transform():
    _, train, test = next(walk_forward(sample(), 2015))
    before, _ = fold_features(train, test)
    after, extreme = fold_features(train, test.assign(Momentum=1e6))
    pd.testing.assert_frame_equal(before, after)
    np.testing.assert_allclose(extreme.Momentum, train.Momentum.quantile(0.99))


def test_predictions_invariant_to_unavailable_labels():
    panel = sample()
    changed = panel.copy()
    changed.loc[changed.Exit >= "2016-01-01", "ForwardReturn"] = 999
    original, _ = fit_predict(panel, 2016)
    other, _ = fit_predict(changed, 2016)
    pd.testing.assert_frame_equal(original[LEARNED], other[LEARNED])


def test_correlations_by_date_not_pooled():
    frame = pd.DataFrame({"Date": [1, 1, 1, 2, 2, 2], "x": [1, 2, 3, 8, 8, 8],
                          "ForwardReturn": [0, 1, 100, 8, 9, 10]})
    assert daily_ic(frame, "x", rank=True)[1] == pytest.approx(1)
    assert daily_ic(frame, "x")[1] < 0.9
    assert np.isnan(daily_ic(frame, "x")[2])


def test_hac_bartlett_lag_one():
    # Demeaned products sum to 4 at lag zero and 1 at lag one.
    assert hac_se(pd.Series([-1, -1, 1, 1]), 1) == pytest.approx(np.sqrt(5) / 4)


def test_missing_benchmark_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="SPY"):
        load_data(tmp_path)


def test_bad_prices_and_duplicate_dates_are_rejected():
    bars = pd.DataFrame({"Close": [1, 0], "Volume": [100, 100]},
                        index=pd.bdate_range("2012-01-03", periods=2))
    with pytest.raises(ValueError):
        clean_bars(bars, "A")
    with pytest.raises(ValueError):
        clean_bars(pd.concat([bars.iloc[:1]] * 2), "A")
