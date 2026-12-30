"""Expanding annual fits and cross-sectional forecast diagnostics."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .features import fold_features

FIRST_TEST = 2016
LEARNED = ["Linear Regression", "Random Forest", "XGBoost"]
SCORES = LEARNED + ["Momentum", "Reversal"]


def make_models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=50, random_state=42, n_jobs=1
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror", n_estimators=300, learning_rate=0.05,
            max_depth=3, subsample=0.8, colsample_bytree=0.8, random_state=42,
            tree_method="hist", n_jobs=1
        ),
    }


def walk_forward(panel, first_year=FIRST_TEST):
    if panel.duplicated(["Date", "Ticker"]).any():
        raise ValueError("Duplicate date and ticker")
    years = panel.Date.dt.year
    for year, test in panel.loc[years >= first_year].groupby(years):
        # A label ending on the first test signal date is also excluded.
        cutoff = test.Date.min()
        train = panel.loc[(panel.Date < cutoff) & (panel.Exit < cutoff)]
        if train.empty:
            raise ValueError("No fully observed training labels")
        yield year, train, test


def daily_ic(df, score, rank=False):
    """Pearson or average-rank correlation by date. Omit undefined correlations."""
    pair = df[[score, "ForwardReturn"]].astype(float)
    if rank:
        pair = pair.groupby(df.Date).rank()
    if not np.isfinite(pair.values).all():
        raise ValueError("Missing score or outcome in IC calculation")
    grouped = pair.groupby(df.Date)
    varying = grouped.nunique().min(axis=1) > 1
    centered = pair - grouped.transform("mean")
    cross = (centered[score] * centered.ForwardReturn).groupby(df.Date).sum()
    ss = centered.pow(2).groupby(df.Date).sum()
    scale = np.sqrt(ss[score] * ss.ForwardReturn)
    return (cross / scale.where(varying & (scale > 0))).clip(-1, 1)


def hac_se(series, lags=10):
    """Newey-West standard error of the time-series mean, Bartlett weights."""
    x = np.asarray(series.dropna(), dtype=float)
    n = len(x)
    if n < 2:
        return np.nan
    x = x - x.mean()
    variance = x @ x
    for k in range(1, min(n, lags + 1)):
        variance += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k])
    return np.sqrt(max(variance, 0)) / n


def ic_summary(df, scores=SCORES):
    rows = {}
    for name in scores:
        ic = daily_ic(df, name)
        se = hac_se(ic)
        rows[name] = {
            "IC": ic.mean(), "Rank IC": daily_ic(df, name, rank=True).mean(),
            "ICIR": ic.mean() / ic.std() if ic.std() > 0 else np.nan,
            "IC low": ic.mean() - 1.96 * se, "IC high": ic.mean() + 1.96 * se,
            "Dates": ic.count(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def fit_predict(panel, first_year=FIRST_TEST):
    predictions, diagnostics = [], []
    for year, train, test in walk_forward(panel, first_year):
        x_train, x_test = fold_features(train, test)
        out = test[["Date", "Ticker", "Entry", "Exit", "ForwardReturn"]].copy()
        out["Momentum"] = test.Momentum
        out["Reversal"] = -test.MeanReversion
        for name, model in make_models().items():
            model.fit(x_train, train.ForwardReturn)
            out[name] = model.predict(x_test)
            fitted = train[["Date", "ForwardReturn"]].assign(score=model.predict(x_train))
            diagnostics.append({
                "Year": year, "Model": name, "Train rows": len(train),
                "Last exit": train.Exit.max(), "First signal": test.Date.min(),
                "Train IC": daily_ic(fitted, "score").mean(),
                "Test IC": daily_ic(out, name).mean(),
                "Rank IC": daily_ic(out, name, rank=True).mean(),
                "RMSE": np.sqrt(((out[name] - out.ForwardReturn) ** 2).mean()),
                "Zero RMSE": np.sqrt(out.ForwardReturn.pow(2).mean()),
            })
        predictions.append(out)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(diagnostics)
