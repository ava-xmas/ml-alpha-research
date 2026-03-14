import pandas as pd
import pathlib as pl
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats.mstats import winsorize
from data_loader import sectors

# Feature Processing
def flatten_cols(df):
    df.columns = df.columns.to_flat_index()
    new_cols = []
    for col in df.columns:
        new_cols.append(col[0])
    df.columns = new_cols
    df.reset_index(names=['Date'], inplace=True)

def clean_missing_vals(df):
    df.dropna(inplace=True)

def create_features(df, ticker):
    df['Returns'] = df['Close'] / df['Close'].shift(1) -1
    df['Momentum'] = df['Returns'].rolling(window=20).sum()
    df['Volatility'] = df['Returns'].rolling(window=20).std()
    df['MeanReversion'] = df['Close'] / df['Close'].rolling(window=20).mean() -1
    df['VolumeSignal'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
    df['ForwardReturn'] = df['Close'].shift(-5) / df['Close'] -1
    df['Ticker'] = ticker

# Feature Validation
def plot_features(df):
    x1points = np.array(df['Momentum'])
    x2points = np.array(df['Volatility'])
    x3points = np.array(df['VolumeSignal'])
    ypoints = np.array(df['Date'])

    plt.subplot(1,3,1)
    plt.plot(x1points, ypoints)
    plt.xlabel('Momentum')
    plt.ylabel('Date')

    plt.subplot(1,3,2)
    plt.plot(x2points, ypoints)
    plt.xlabel('Volatility')
    plt.ylabel('Date')

    plt.subplot(1,3,3)
    plt.plot(x3points, ypoints)
    plt.xlabel('VolumeSignal')
    plt.ylabel('Date')

    plt.show()

# Plot Feature Histograms
def plot_feature_distribution(df):
    momentum_scaled = (df['Momentum'] - df['Momentum'].mean()) / df['Momentum'].std()
    volatility_scaled = (df['Volatility'] - df['Volatility'].mean()) / df['Volatility'].std()
    meanrev_scaled = (df['MeanReversion'] - df['MeanReversion'].mean()) / df['MeanReversion'].std()
    volume_scaled = (df['VolumeSignal'] - df['VolumeSignal'].mean()) / df['VolumeSignal'].std()

    plt.figure(figsize=(16,4))

    plt.subplot(1,4,1)
    plt.hist(momentum_scaled, bins=50)
    plt.title("Momentum")

    plt.subplot(1,4,2)
    plt.hist(volatility_scaled, bins=50)
    plt.title("Volatility")

    plt.subplot(1,4,3)
    plt.hist(meanrev_scaled, bins=50)
    plt.title("Mean Reversion")

    plt.subplot(1,4,4)
    plt.hist(volume_scaled, bins=50)
    plt.title("VolumeSignal")

    plt.show()

# Finalize Feature Dataset
def finalize(df):
    df = df.copy()
    for feature in ['Momentum', 'Volatility','MeanReversion', 'VolumeSignal']:
        df[feature] = winsorize(df[feature], limits=[0.01, 0.01]).data
    df['Volatility'] = np.log(df['Volatility'])
    df['VolumeSignal'] = np.log(df['VolumeSignal'])
    return df

# MAIN DATA PROCESSING FUNCTION
def process_raw_data(df, ticker):
    flatten_cols(df)
    create_features(df, ticker)
    clean_missing_vals(df)
    return df

# Save Processed Dataframes
for (key, val) in sectors.items():
    for ticker in val:
        filename = f"data/raw/{ticker}.parquet"
        processed_filename = f"data/processed/{ticker}.parquet"
        
        if pl.Path(processed_filename).exists():
            # df = pd.read_parquet(processed_filename)
            # print(df.to_string())
            continue
        
        df = pd.read_parquet(filename)
        df = process_raw_data(df, ticker)
        df.to_parquet(processed_filename)

# Combine Dataframes
df_list = []
for (key, val) in sectors.items():
    for ticker in val:
        filename = f"data/processed/{ticker}.parquet"
        df = pd.read_parquet(filename)
        df_list.append(df)

df_combined = pd.concat(df_list, ignore_index=True)
sorted_df = df_combined.sort_values(by=['Date', 'Ticker'])
sorted_df = sorted_df.reset_index(drop=True)

df = finalize(sorted_df)
df.to_parquet("data/processed/final_feature_dataset.parquet")

# Calculate IC and Related Values
grouped_data = df.groupby(by='Date')

ic_lists = {
    'Momentum': [],
    'Volatility': [],
    'MeanReversion': [],
    'VolumeSignal': []
}

for (date, group_df) in grouped_data:
    for key in ic_lists.keys():
        corr_value = group_df[key].corr(group_df['ForwardReturn'])
        ic_lists[key].append(corr_value)

ic_vals = {
    'Momentum': [],
    'Volatility': [],
    'MeanReversion': [],
    'VolumeSignal': []
}

# compute final IC values
for key, val in ic_lists.items():
    ic = np.mean(val)
    ic_vals[key].append(ic)
    ic_vals[key].append(np.mean(val) / np.std(val))
    ic_vals[key].append(np.std(val))
    print(f"{key} ICs:", ic_vals[key])

# plot_feature_distribution(sorted_df)
print(df.columns)
print(df.shape)
print(df.head())