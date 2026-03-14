import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import pathlib as pl
import warnings
warnings.filterwarnings("ignore")

# ── Load data ──────────────────────────────────────────────────────────────────
data = pd.read_parquet("data/processed/final_feature_dataset.parquet")
data.sort_values(by="Date", inplace=True)
data.reset_index(drop=True, inplace=True)

SPLIT            = int(0.8 * len(data))
TRANSACTION_COST = 0.0005
TURNOVER_COST    = 0.001
FEATURES         = ["Momentum", "Volatility", "MeanReversion", "VolumeSignal"]

train_set = data.iloc[:SPLIT].copy()
test_set  = data.iloc[SPLIT:].copy()

X_train = train_set[FEATURES]
y_train = train_set["ForwardReturn"]
X_test  = test_set[FEATURES]
y_test  = test_set["ForwardReturn"]

# StandardScaler: fit ONLY on training data
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── Train all three models ─────────────────────────────────────────────────────
print("Training models...")

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

rf_model = RandomForestRegressor(n_estimators=200, max_depth=4,
                                  min_samples_leaf=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

xgb_model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=300,
                               learning_rate=0.05, max_depth=3,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=42, verbosity=0)
xgb_model.fit(X_train, y_train)

models = {
    "Linear Regression": (lr_model, X_test_scaled),
    "Random Forest":     (rf_model, X_test),
    "XGBoost":           (xgb_model, X_test),
}

print("Done.\n")


# ── Backtesting engine ─────────────────────────────────────────────────────────
def run_backtest(test_df, predictions):
    """
    Long top-5, short bottom-5 stocks each day by predicted return.
    Deducts flat transaction cost + proportional turnover cost.
    Returns daily_returns array, turnovers list, and dates list.
    """
    tmp = test_df.copy()
    tmp["PredictedReturn"] = predictions

    daily_returns = []
    turnovers     = []
    dates         = []
    prev_stocks   = []

    for date, grp in tmp.groupby("Date"):
        grp = grp.dropna(subset=["ForwardReturn", "PredictedReturn"])
        if len(grp) < 10:
            continue

        ranked    = grp.sort_values("PredictedReturn", ascending=False)
        long_df   = ranked.iloc[:5]
        short_df  = ranked.iloc[-5:]

        long_ret  = long_df["ForwardReturn"].mean()
        short_ret = short_df["ForwardReturn"].mean()
        gross_ret = long_ret - short_ret

        curr_pos  = set(long_df["Ticker"]) | set(short_df["Ticker"])
        prev_pos  = set(prev_stocks)

        if len(prev_pos) == 0:
            turnover = 1.0
        else:
            changed  = curr_pos.symmetric_difference(prev_pos)
            turnover = len(changed) / len(curr_pos)

        net_ret = gross_ret - TRANSACTION_COST - turnover * TURNOVER_COST

        daily_returns.append(net_ret)
        turnovers.append(turnover)
        dates.append(date)
        prev_stocks = list(curr_pos)

    return np.array(daily_returns), turnovers, dates


def compute_metrics(daily_returns):
    """Return dict of all performance metrics from a daily return array."""
    equity      = np.cumprod(1 + daily_returns)
    running_max = np.maximum.accumulate(equity)
    drawdown    = equity / running_max - 1

    mean_r   = daily_returns.mean()
    std_r    = daily_returns.std()
    sharpe   = sqrt(252) * mean_r / std_r if std_r > 0 else 0.0
    ann_ret  = equity[-1] ** (252 / len(equity)) - 1
    max_dd   = drawdown.min()
    hit_rate = (daily_returns > 0).mean()

    return {
        "ann_return":   ann_ret,
        "sharpe":       sharpe,
        "max_drawdown": max_dd,
        "hit_rate":     hit_rate,
        "equity":       equity,
        "drawdown":     drawdown,
    }


# ── Run backtest for all models ────────────────────────────────────────────────
all_results = {}

for name, (model, X) in models.items():
    preds                   = model.predict(X)
    rets, turnovers, dates  = run_backtest(test_set, preds)
    metrics                 = compute_metrics(rets)
    metrics["avg_turnover"] = np.mean(turnovers)
    metrics["dates"]        = dates
    all_results[name]       = metrics
    print(f"  {name:<22} | Ann.Ret={metrics['ann_return']*100:+.2f}%  "
          f"Sharpe={metrics['sharpe']:+.3f}  "
          f"MaxDD={metrics['max_drawdown']*100:.2f}%  "
          f"Turnover={metrics['avg_turnover']:.3f}")


# ── SPY buy-and-hold benchmark ─────────────────────────────────────────────────
spy_metrics = None
spy_path    = "data/raw/SPY.parquet"

if pl.Path(spy_path).exists():
    spy_raw = pd.read_parquet(spy_path)
    if isinstance(spy_raw.columns, pd.MultiIndex):
        spy_raw.columns = [c[0] for c in spy_raw.columns]
    spy_raw.index = pd.to_datetime(spy_raw.index)
    spy_raw["SPY_Return"] = spy_raw["Close"].pct_change()

    test_dates = pd.DatetimeIndex(all_results["Linear Regression"]["dates"])
    spy_test   = spy_raw[spy_raw.index.isin(test_dates)]["SPY_Return"].dropna()
    spy_arr    = spy_test.values

    spy_metrics = compute_metrics(spy_arr)
    spy_metrics["avg_turnover"] = float("nan")
    print(f"  {'SPY Benchmark':<22} | Ann.Ret={spy_metrics['ann_return']*100:+.2f}%  "
          f"Sharpe={spy_metrics['sharpe']:+.3f}  "
          f"MaxDD={spy_metrics['max_drawdown']*100:.2f}%  Turnover=N/A")
else:
    print("\n  SPY parquet not found — run data_loader.py first.\n")


# ── Results table (copy-paste into README.md) ──────────────────────────────────
print("\n")
print("=" * 85)
print("RESULTS TABLE  —  copy-paste into README.md")
print("=" * 85)
print(f"\n| {'Model':<22} | {'Ann. Return':>11} | {'Sharpe Ratio':>12} | "
      f"{'Max Drawdown':>12} | {'Avg Turnover':>12} | {'Hit Rate':>9} |")
print(f"|{'-'*24}|{'-'*13}|{'-'*14}|{'-'*14}|{'-'*14}|{'-'*11}|")

for name, m in all_results.items():
    print(f"| {name:<22} | {m['ann_return']*100:>+10.2f}% | "
          f"{m['sharpe']:>12.3f} | "
          f"{m['max_drawdown']*100:>11.2f}% | "
          f"{m['avg_turnover']:>12.3f} | "
          f"{m['hit_rate']:>8.2%} |")

if spy_metrics:
    print(f"| {'SPY Buy & Hold':<22} | {spy_metrics['ann_return']*100:>+10.2f}% | "
          f"{spy_metrics['sharpe']:>12.3f} | "
          f"{spy_metrics['max_drawdown']*100:>11.2f}% | "
          f"{'N/A':>12} | "
          f"{'N/A':>9} |")

print(f"\nTransaction cost = {TRANSACTION_COST*100:.2f}% per trade  |  "
      f"Turnover penalty = {TURNOVER_COST*100:.2f}% x daily turnover rate")
print("All results are strictly out-of-sample (last 20% of data).\n")


# ── Equity curve plot ──────────────────────────────────────────────────────────
model_colors = {
    "Linear Regression": "#1F4E79",
    "Random Forest":     "#2E75B6",
    "XGBoost":           "#C00000",
}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9),
                                gridspec_kw={"height_ratios": [2.2, 1]})

for name, m in all_results.items():
    ax1.plot(m["equity"],
             label=f"{name}  (SR = {m['sharpe']:+.2f})",
             color=model_colors[name], linewidth=1.8)

if spy_metrics:
    ax1.plot(spy_metrics["equity"],
             label=f"SPY Buy & Hold  (SR = {spy_metrics['sharpe']:+.2f})",
             color="#BF8500", linewidth=1.8, linestyle="--")

ax1.axhline(1.0, color="gray", linewidth=0.5, linestyle=":")
ax1.set_title("Strategy Equity Curves — Out-of-Sample Test Period",
              fontsize=14, fontweight="bold", color="#1F4E79")
ax1.set_ylabel("Portfolio Value  (starts at 1.0)", fontsize=11)
ax1.legend(fontsize=10, loc="upper left")
ax1.grid(True, alpha=0.3)

for name, m in all_results.items():
    ax2.fill_between(range(len(m["drawdown"])), m["drawdown"] * 100, 0,
                     alpha=0.2, color=model_colors[name])
    ax2.plot(m["drawdown"] * 100, color=model_colors[name], linewidth=1.2,
             label=f"{name}  (MaxDD = {m['max_drawdown']*100:.1f}%)")

ax2.set_title("Drawdown Profiles", fontsize=12, fontweight="bold", color="#1F4E79")
ax2.set_xlabel("Trading Days (test period)", fontsize=11)
ax2.set_ylabel("Drawdown (%)", fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("equity_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("equity_curve.png saved.")