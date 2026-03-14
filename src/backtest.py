import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_parquet("data/processed/final_feature_dataset.parquet")

# Sort chronologically
data.sort_values(by="Date", inplace=True)

# Train / Test split
SPLIT = int(0.8 * len(data))

TRANSACTION_COST = 0.0005
TURNOVER_COST = 0.001

train_set = data.iloc[:SPLIT].copy()
test_set = data.iloc[SPLIT:].copy()

# Features / Target
features = ["Momentum", "Volatility", "MeanReversion", "VolumeSignal"]

X_train = train_set[features]
y_train = train_set["ForwardReturn"]

X_test = test_set[features]
y_test = test_set["ForwardReturn"]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
test_set["PredictedReturn"] = model.predict(X_test)

# Group by day
grouped_res = test_set.groupby("Date")

daily_return = []
turnovers = []

prev_stocks = []

for date, grouped_df in grouped_res:

    sorted_df = grouped_df.sort_values(by="PredictedReturn", ascending=False)

    # Long portfolio
    long_df = sorted_df.iloc[:5]

    # Short portfolio
    short_df = sorted_df.iloc[-5:]

    long_returns = long_df["ForwardReturn"]
    short_returns = short_df["ForwardReturn"]

    long_stocks = list(long_df["Ticker"])
    short_stocks = list(short_df["Ticker"])

    curr_stocks = long_stocks + short_stocks

    # Portfolio return
    long_mean = long_returns.mean()
    short_mean = short_returns.mean()

    strategy_return = long_mean - short_mean

    # Turnover calculation
    prev_positions = set(prev_stocks)
    curr_positions = set(curr_stocks)

    if len(prev_positions) == 0:
        turnover = 1
    else:
        changed = curr_positions.symmetric_difference(prev_positions)
        turnover = len(changed) / len(curr_positions)

    turnovers.append(turnover)

    # Transaction + turnover costs
    strategy_return -= TRANSACTION_COST
    strategy_return -= turnover * TURNOVER_COST

    daily_return.append(strategy_return)

    prev_stocks = curr_stocks.copy()

daily_return = np.array(daily_return)

# Performance metrics
mean_return = daily_return.mean()
std_return = daily_return.std()

sharpe = sqrt(252) * mean_return / std_return

# Equity curve
equity_curve = np.cumprod(1 + daily_return)

# Max drawdown
running_max = np.maximum.accumulate(equity_curve)
drawdown = equity_curve / running_max - 1
max_drawdown = drawdown.min()

# Average turnover
avg_turnover = np.mean(turnovers)

# Results
print("\nStrategy Results")
print("----------------")
print("Sharpe Ratio:", sharpe)
print("Max Drawdown:", max_drawdown)
print("Average Turnover:", avg_turnover)

# Plot equity curve
plt.figure(figsize=(10,5))
plt.plot(equity_curve)
plt.title("Strategy Equity Curve")
plt.xlabel("Time")
plt.ylabel("Portfolio Value")
plt.grid(True)
plt.show()