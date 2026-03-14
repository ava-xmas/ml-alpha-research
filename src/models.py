import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import pearsonr
import xgboost as xgb
import matplotlib.pyplot as plt


def eval_score(test_set, y_pred, model):
    test_set = test_set.copy()
    test_set['PredictedReturn'] = y_pred

    daily_ic = []
    grouped_test = test_set.groupby(by='Date')
    
    for date, grouped_df in grouped_test:
        ic_val = pearsonr(grouped_df['ForwardReturn'], grouped_df['PredictedReturn'])[0]
        if not np.isnan(ic_val):
            daily_ic.append(ic_val)

    daily_ic_arr = np.array(daily_ic)
    mean_ic = daily_ic_arr.mean()
    std_ic = daily_ic_arr.std()
    ic_ir = mean_ic / std_ic
    print(f"{model} Results: ")
    print(mean_ic, std_ic, ic_ir, len(daily_ic))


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

X_train = train_set.loc[:, ['Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal']]
y_train = train_set['ForwardReturn']

X_test = test_set.loc[:, ['Momentum', 'Volatility', 'MeanReversion', 'VolumeSignal']]
y_test = test_set['ForwardReturn']


# Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

eval_score(test_set, y_pred, "Linear Regression")


# Random Forest
regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train, y_train)

y_pred = regressor.predict(X_test)

eval_score(test_set, y_pred, "Random Forest")


# XGBoost
xbg_model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
xbg_model.fit(X_train, y_train)

y_pred = xbg_model.predict(X_test)

eval_score(test_set, y_pred, "XGBoost")