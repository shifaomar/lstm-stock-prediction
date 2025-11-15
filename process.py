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
# 4 files are produced, train.npz, test.npz, input_scaler.pkl, output_scaler.pkl
# --train_split is train/test split
# --window_size is the number of previous days the model is looking at
# --features are the features to include
# --labels are the label columns
# --stocks is the stocks were looking at in the data
# I figured we either want to predict either 1. a specific stock 3. all stocks

# If youre using all stocks, make sure the features you use make sense across all stocks or MinMaxScaler will frick them up

# exampels:
# python process.py --name test1 --train_split 0.8 --window_size 30 --features open high low close --labels close --stocks all
# python process.py --name test2 --train_split 0.8 --window_size 10 --features log_return --labels log_return --stocks AAL --csvs



FEATURES = ["open", "high", "low", "close", "volume", # base features
            "ma5", "ma10", "ma20", "ewma5", # averages
            "close_diff", "log_return", "close_open_diff", # differences
            "volatility5", "volatility10", # volatility
            "high_low_range", "volume_change", "rsi14"] # other ones



def main():
    args = parse_args()
    run(name=args.name, train_split=args.train_split, window_size=args.window_size, features=args.features,
        labels=args.labels, stocks=args.stocks, csvs=args.csvs)



def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", type=str, required=True, help="Processed data name")
    parser.add_argument("--train_split", type=float, required=True, help="Train/Test split")
    parser.add_argument("--window_size", type=int, required=True, help="Sliding window size")
    parser.add_argument("--features", nargs="+", required=True, help=f"Base features ({FEATURES})")
    parser.add_argument("--labels", nargs="+", required=True, help="Target label")
    parser.add_argument("--stocks", nargs="+", required=True, help="Stock tickers to include (e.g., AAL, MSFT, all)")
    parser.add_argument("--csvs", action="store_true", help="If provided, makes additional csvs for verification")

    return parser.parse_args()



def run(name: str, train_split: float, window_size: int, features: List[str],
        labels: List[str], stocks: List[str], csvs: bool = False):

    # get raw data
    data = pd.read_csv(SP_500_DATA_PATH)

    # convert date to datetime
    # sort by data/name (looks like its already ordered but just in case)
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["Name", "date"])

    # remove any stocks not in stocks
    if "all" not in stocks:
        data = data[data["Name"].isin(stocks)]

    # add features and test/train split by stock
    grouped = data.groupby("Name")
    train_dfs = []
    test_dfs = []
    keep_cols = list(set(features) | set(labels))

    for group_name, group in grouped:
        # compute additional features
        group = add_features(df=group, additional_features=features)

        # drop all nonrequired columns
        group = group[keep_cols].copy()

        # split train/test
        train_len = int(len(group) * train_split)
        train_df = group.iloc[:train_len]
        test_df = group.iloc[train_len:]

        train_dfs.append(train_df)
        test_dfs.append(test_df)

    # temporarily combine all train dfs to fit MinMaxScaler
    combined_train = pd.concat(train_dfs, ignore_index=True)

    # fit input_scaler
    feature_data = combined_train[features]
    input_scaler = MinMaxScaler(feature_range=(0, 1))
    input_scaler.fit(feature_data) # will probably have to change this to something else as MinMaxScaler isnt ideal

    # fit output_scaler
    label_data = combined_train[labels]
    output_scaler = MinMaxScaler(feature_range=(0, 1))
    output_scaler.fit(label_data)

    # loop over data again
    X_train_all = []
    y_train_all = []
    X_test_all = []
    y_test_all = []

    for train_df, test_df in zip(train_dfs, test_dfs):

        # scale dfs, then make sequence samples
        if len(train_df) > window_size:
            X_train, y_train = create_sequences(df=train_df, input_scaler=input_scaler, output_scaler=output_scaler,
                                                window_size=window_size, features=features, labels=labels)
            X_train_all.append(X_train)
            y_train_all.append(y_train)

        if len(test_df) > window_size:
            X_test, y_test = create_sequences(df=test_df, input_scaler=input_scaler, output_scaler=output_scaler,
                                              window_size=window_size, features=features, labels=labels)
            X_test_all.append(X_test)
            y_test_all.append(y_test)

    # concatenate into final arrays
    X_train_final = np.concatenate(X_train_all, axis=0)
    y_train_final = np.concatenate(y_train_all, axis=0)
    X_test_final = np.concatenate(X_test_all, axis=0)
    y_test_final = np.concatenate(y_test_all, axis=0)

    # save to file
    os.makedirs(f"processed/{name}", exist_ok=True)
    np.savez_compressed(f"processed/{name}/train.npz", X=X_train_final, y=y_train_final)
    np.savez_compressed(f"processed/{name}/test.npz", X=X_test_final, y=y_test_final)
    joblib.dump(input_scaler, f"processed/{name}/input_scaler.pkl")
    joblib.dump(output_scaler, f"processed/{name}/output_scaler.pkl")

    # for verifying output
    if csvs:
        make_csvs(X=X_train_final, y=y_train_final, filepath=f"processed/{name}/train.csv")
        make_csvs(X=X_test_final, y=y_test_final, filepath=f"processed/{name}/test.csv")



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
def create_sequences(df, input_scaler, output_scaler, window_size, features, labels):
    feature_data = df[features]
    label_data = df[labels]

    feature_data = input_scaler.transform(feature_data)
    label_data = output_scaler.transform(label_data)

    X = []
    y = []

    # make each sample = window, labels
    for i in range(len(df) - window_size):
        X.append(feature_data[i:i + window_size])
        y.append(label_data[i + window_size])

    X = np.array(X)
    y = np.array(y)
    return X, y



# this is for verifying output
def make_csvs(X, y, filepath):
    
    num_samples, window_size, num_features = X.shape
    num_labels = y.shape[1]
    
    # flatten into row
    columns = []
    for j in range(window_size):
        for i in range(num_features):
            columns.append(f"feature_{i}_{j}")
    for k in range(num_labels):
        columns.append(f"label_{k}")
    
    # reshape X and combine with y
    X_flat = X.reshape(num_samples, window_size * num_features)
    data = np.hstack((X_flat, y))
    
    # save to CSV
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(filepath, index=False)



if __name__ == "__main__":
    main()