import os
import numpy as np
import pandas as pd
import argparse
from sklearn.preprocessing import MinMaxScaler
import joblib
from typing import List



SP_500_DATA_PATH = "data/S&P 500 stock data/all_stocks_5yr.csv"
# STOCK_EXCHANGE_DATA_PATH = "data/Stock Exchange Data/indexData.csv" # not being used currently



# yea so essentially just mess around with the cli parameters to create the processed data of your dreams
# --name is the name of the dataset output. Goes to processed/{NAME}/
# 3 files are produced, train.npz, test.npz, scaler.pkl, train/test is for training, scaler is for processing more data if needed
# --train_split is train/test split
# --window_size is the number of previous days the model is looking at
# --label is the label column
# --base_features is the features we care about, becuase we probably dont want them all
# --additional_features is the new features we want to add, like a moving average or percente change
# --stocks is the stocks we're looking at in the data
# I figured we either want to predict either 1. a specific stock 3. all stocks

# If you're using all stocks, make sure the features you use make sense across all stocks or MinMaxScaler will frick them up

# exampels:
# python process.py --name test1 --train_split 0.8 --window_size 30 --label close --base_features open high low close --stocks all
# python process.py --name test2 --train_split 0.8 --window_size 30 --label log_return --additional_features log_return --stocks AAL --csvs



BASE_FEATURES = ["open", "high", "low", "close", "volume"]
ADDITIONAL_FEATURES = ["ma5", "ma10", "ma20", "ewma5", "close_diff", "log_return", "close_open_diff",
                       "volatility5", "volatility10", "high_low_range", "volume_change", "rsi14"]



def main():
    args = parse_args()
    run(name=args.name, train_split=args.train_split, window_size=args.window_size, label=args.label,
        base_features=args.base_features, additional_features=args.additional_features, stocks=args.stocks, csvs=args.csvs)



def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", type=str, required=True, help="Processed data name")
    parser.add_argument("--train_split", type=float, default=0.8, help="Train/Test split")
    parser.add_argument("--window_size", type=int, default=30, help="Sliding window size")
    parser.add_argument("--label", type=str, default="close", help="Target label")
    parser.add_argument("--base_features", nargs="*", default=[], help=f"Base features ({BASE_FEATURES})")
    parser.add_argument("--additional_features", nargs="*", default=[], help=f"Additional computed features ({ADDITIONAL_FEATURES})")
    parser.add_argument("--stocks", nargs="+", default=["all"], help="Stock tickers to include (e.g., AAL, MSFT, all)")
    parser.add_argument("--csvs", action="store_true", help="If provided, makes additional csvs for verification")

    return parser.parse_args()



def run(name: str, train_split: float, window_size: int, label: str,
        base_features: List[str], additional_features: List[str], stocks: List[str], csvs: bool = False):

    # get raw data
    data = pd.read_csv(SP_500_DATA_PATH)

    # convert date to datetime
    # sort by data/name (looks like its already ordered but just in case)
    data['date'] = pd.to_datetime(data['date'])
    data = data.sort_values(['Name', 'date'])

    # remove any stocks not in stocks
    if "all" not in stocks:
        data = data[data["Name"].isin(stocks)]

    # combine all features
    all_features = []
    all_features += base_features
    all_features += additional_features

    # add features and test/train split by stock
    grouped = data.groupby("Name")
    train_dfs = []
    test_dfs = []
    
    for group_name, group in grouped:
        # compute additional features
        group = add_features(df=group, additional_features=additional_features)

        # drop unselected features
        gdf = group[all_features].copy()

        # split train/test
        train_len = int(len(gdf) * train_split)
        train_df = gdf.iloc[:train_len]
        test_df = gdf.iloc[train_len:]

        train_dfs.append(train_df)
        test_dfs.append(test_df)

    # temporarily combine all train dfs to fit MinMaxScaler
    combined_train = pd.concat(train_dfs, ignore_index=True)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(combined_train)

    # loop over data again
    x_train_all = []
    y_train_all = []
    x_test_all = []
    y_test_all = []

    for train_df, test_df in zip(train_dfs, test_dfs):

        # scale dfs, then make sequence samples
        if len(train_df) > window_size:
            train_scaled = pd.DataFrame(scaler.transform(train_df), columns=train_df.columns)
            x_train, y_train = create_sequences(df=train_scaled, window_size=window_size, label=label)
            x_train_all.append(x_train)
            y_train_all.append(y_train)

        if len(test_df) > window_size:
            test_scaled = pd.DataFrame(scaler.transform(test_df), columns=test_df.columns)
            x_test, y_test = create_sequences(df=test_scaled, window_size=window_size, label=label)
            x_test_all.append(x_test)
            y_test_all.append(y_test)

    # concatenate into final arrays
    x_train_final = np.concatenate(x_train_all, axis=0)
    y_train_final = np.concatenate(y_train_all, axis=0)
    x_test_final = np.concatenate(x_test_all, axis=0)
    y_test_final = np.concatenate(y_test_all, axis=0)

    # save to file
    os.makedirs(f"processed/{name}", exist_ok=True)
    np.savez_compressed(f"processed/{name}/train.npz", X=x_train_final, y=y_train_final)
    np.savez_compressed(f"processed/{name}/test.npz", X=x_test_final, y=y_test_final)
    joblib.dump(scaler, f"processed/{name}/scaler.pkl")

    # for verifying output
    if csvs:
        make_csvs(train_dfs=train_dfs, test_dfs=test_dfs, scaler=scaler, name=name, window_size=window_size, label=label)



# function to add additional features to df
def add_features(df, additional_features):
    
    # moving averages
    if "ma5" in additional_features:
        df["ma5"] = df["close"].rolling(5).mean()
    if "ma10" in additional_features:
        df["ma10"] = df["close"].rolling(10).mean()
    if "ma20" in additional_features:
        df["ma20"] = df["close"].rolling(20).mean()
    if "ewma5" in additional_features:
        df["ewma5"] = df["close"].ewm(span=5, adjust=False).mean()
    
    # differences
    if "close_diff" in additional_features:
        df["close_diff"] = df["close"].diff()
    if "log_return" in additional_features:
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    if "close_open_diff" in additional_features and "open" in df.columns:
        df["close_open_diff"] = df["close"] - df["open"]
    
    # volatility
    if "volatility5" in additional_features:
        df["volatility5"] = df["close"].rolling(5).std()
    if "volatility10" in additional_features:
        df["volatility10"] = df["close"].rolling(10).std()
    
    # range
    if "high_low_range" in additional_features:
        df["high_low_range"] = df["high"] - df["low"]
    
    # volume
    if "volume_change" in additional_features:
        df["volume_change"] = df["volume"].diff()
    
    # momentum
    if "rsi14" in additional_features:
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss
        df["rsi14"] = 100 - (100 / (1 + rs))
    
    # drop nans from rolling/shift operations
    df = df.dropna()

    return df



# function to create samples from df
def create_sequences(df, window_size, label):
    data = df.values
    label_idx = df.columns.get_loc(label)

    x = []
    y = []

    # number of full windows: stop at len(df) - window_size - 1
    for i in range(len(df) - window_size):
        # num points in the window
        window = data[i : i + window_size]

        # label
        label = data[i + window_size][label_idx]

        x.append(window)
        y.append(label)

    return np.array(x), np.array(y)



# this is for verifying output
def make_csvs(train_dfs, test_dfs, scaler, name, window_size, label):
    # loop over data again
    train_sequences = []
    test_sequences = []

    for train_df, test_df in zip(train_dfs, test_dfs):

        # scale dfs, then make sequence samples
        if len(train_df) > window_size:
            train_scaled = pd.DataFrame(scaler.transform(train_df), columns=train_df.columns)
            train_sequence = create_sequences_flat(df=train_scaled, window_size=window_size, label=label)
            train_sequences.append(train_sequence)

        if len(test_df) > window_size:
            test_scaled = pd.DataFrame(scaler.transform(test_df), columns=test_df.columns)
            test_sequence = create_sequences_flat(df=test_scaled, window_size=window_size, label=label)
            test_sequences.append(test_sequence)

    # combine into overall train/test data
    train_data = pd.concat(train_sequences, ignore_index=True)
    test_data = pd.concat(test_sequences, ignore_index=True)

    # write all data to files
    os.makedirs(f"processed/{name}", exist_ok=True)
    train_data.to_csv(f"processed/{name}/train.csv", index=False)
    test_data.to_csv(f"processed/{name}/test.csv", index=False)



# also for verifying output
def create_sequences_flat(df, window_size, label):
    data = df.values # purportedly faster
    label_idx = df.columns.get_loc(label)
    windows = []

    # loop over all windows and create a flat row
    for i in range(len(df) - window_size):
        # get slices from df and flatten them
        window = data[i:i + window_size]
        window_flat = window.flatten().tolist()

        # add label to window
        label_value = data[i + window_size][label_idx]
        window_flat.append(label_value)

        windows.append(window_flat)

    # make column names
    cols = []
    for w in range(window_size):
        for c in range(len(df.columns)):
            cols.append(f"feature_{w}_{c}")
    cols.append(f"label")

    return pd.DataFrame(windows, columns=cols)



if __name__ == "__main__":
    main()