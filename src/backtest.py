import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# We use the linear regression model because it gave us the best IC values
# Higher IC = stronger predictive signal

data = pd.read_parquet("data/processed/final_feature_dataset.parquet")

# Momentum, Volatility and VolumeSignal -> Features
# ForwardReturn -> Target

data.sort_values(by='Date', inplace=True)

# Time-based train/test split

SPLIT = round(0.8 * len(data))

train_set = data[:SPLIT]
test_set = data[SPLIT:]

train_set.reset_index(drop=True, inplace=True)
test_set.reset_index(drop=True, inplace=True)

X_train = train_set.loc[:, ['Momentum', 'Volatility', 'VolumeSignal']]
y_train = train_set['ForwardReturn']

X_test = test_set.loc[:, ['Momentum', 'Volatility', 'VolumeSignal']]
y_test = test_set['ForwardReturn']

# Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

test_set['PredictedReturn'] = y_pred
grouped_res = test_set.groupby(by='Date')

daily_return = []

for date, grouped_df in grouped_res:

    sorted_df = grouped_df.sort_values(by='PredictedReturn', ascending=False)

    # top 5 stocks to LONG
    long_ret = sorted_df.iloc[:5]['ForwardReturn']

    # bottom 5 stocks to SHORT
    short_ret = sorted_df.iloc[-5:]['ForwardReturn']

    long_mean = long_ret.mean()
    short_mean = short_ret.mean()

    daily_return.append(long_mean - short_mean)

daily_return = np.array(daily_return)

mean_return = daily_return.mean()
std_return = daily_return.std()

sharpe = mean_return / std_return
print("Sharpe Ratio: ", sharpe)

equity_curve = np.cumprod(1 + daily_return)

import matplotlib.pyplot as plt

plt.plot(equity_curve)
plt.title("Strategy Equity Curve")
plt.xlabel("Time")
plt.ylabel("Portfolio Value")
plt.show()