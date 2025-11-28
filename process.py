import os
import numpy as np
import pandas as pd
import argparse
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import joblib
from typing import List



SP_500_DATA_PATH = "data/S&P 500 stock data/all_stocks_5yr.csv"
# STOCK_EXCHANGE_DATA_PATH = "data/Stock Exchange Data/indexData.csv" # not used



# all features available for selection
FEATURES = ["open", "high", "low", "close", "volume", # base features
            "ma5", "ma10", "ma20", "ewma5",            
            "close_diff", "log_return", "close_open_diff", 
            "volatility5", "volatility10",    
            "high_low_range", "volume_change", "rsi14"]



# simple main function for testing
def main():
    args = parse_args()
    run(name=args.name, train_split=args.train_split, window_size=args.window_size, features=args.features,
        labels=args.labels, stock=args.stock, csvs=args.csvs)



def parse_args():
    '''
    Parses command line arguments.
    '''

    parser = argparse.ArgumentParser()

    parser.add_argument("--name", type=str, required=True, help="Processed data name")
    parser.add_argument("--train_split", type=float, required=True, help="Train/Test split")
    parser.add_argument("--window_size", type=int, required=True, help="Sliding window size")
    parser.add_argument("--features", nargs="+", required=True, help=f"Base features ({FEATURES})")
    parser.add_argument("--labels", nargs="+", required=True, help="Target label")
    parser.add_argument("--stock", type=str, required=True, help="Stock ticker to include (e.g., AAL, MSFT)")
    parser.add_argument("--csvs", action="store_true", help="If provided, makes additional csvs for verification")

    return parser.parse_args()



def run(name: str, train_split: float, window_size: int, features: List[str],
        labels: List[str], stock: str, csvs: bool = False):
    '''
    The main preprocessing function.
    Preprocesses the data according to the input parameters and saves the result to an intermediate directory.
    Output directory will have the provided name.
    '''

    # get raw data
    data = pd.read_csv(SP_500_DATA_PATH)

    # only include the chosen strock
    data = data[data["Name"] == stock]

    # sort by data
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date")

    # all required columns
    keep_cols = list(set(features) | set(labels))

    # add additional features
    data = add_features(df=data, additional_features=keep_cols)

    # remove all non-required columns
    data = data[keep_cols].copy()

    # split train/test
    train_len = int(len(data) * train_split)
    train_df = data.iloc[:train_len]
    test_df = data.iloc[train_len:]

    # fit input_scaler
    feature_data = train_df[features]
    input_scaler = MinMaxScaler()
    input_scaler.fit(feature_data)

    # fit output_scaler
    label_data = train_df[labels]
    output_scaler = MinMaxScaler()
    output_scaler.fit(label_data)

    # check for enough data
    if len(train_df) <= window_size or len(test_df) <= window_size:
        print("Not enough data. Choose different stock")
        return -1

    # convert sequential data to samples
    X_train, y_train = create_sequences(df=train_df, input_scaler=input_scaler, output_scaler=output_scaler,
                                        window_size=window_size, features=features, labels=labels)
    X_test, y_test = create_sequences(df=test_df, input_scaler=input_scaler, output_scaler=output_scaler,
                                      window_size=window_size, features=features, labels=labels)

    # save to file
    os.makedirs(f"processed/{name}", exist_ok=True)
    np.savez_compressed(f"processed/{name}/train.npz", X=X_train, y=y_train)
    np.savez_compressed(f"processed/{name}/test.npz", X=X_test, y=y_test)
    joblib.dump(input_scaler, f"processed/{name}/input_scaler.pkl")
    joblib.dump(output_scaler, f"processed/{name}/output_scaler.pkl")

    # for verifying output
    if csvs:
        make_csvs(X=X_train, y=y_train, filepath=f"processed/{name}/train.csv")
        make_csvs(X=X_test, y=y_test, filepath=f"processed/{name}/test.csv")



def add_features(df, additional_features):
    '''
    Function to add all additional features to dataframe.
    '''

    df = df.copy()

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



def create_sequences(df, input_scaler, output_scaler, window_size, features, labels):
    '''
    Function to perform sliding window transformation from sequential data to train/test sampels.
    '''

    # get desired features and labels
    feature_data = df[features]
    label_data = df[labels]

    # scale the data according to the input and output scalers
    feature_data = input_scaler.transform(feature_data)
    label_data = output_scaler.transform(label_data)

    X = []
    y = []

    # make each sample = (window, features), labels
    for i in range(len(df) - window_size):
        X.append(feature_data[i:i + window_size])
        y.append(label_data[i + window_size])

    X = np.array(X)
    y = np.array(y)
    return X, y



def make_csvs(X, y, filepath):
    '''
    Function to write preprocessed data to a csv file for verification.
    Should not be used under normal use.
    '''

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
    
    # save to csv
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(filepath, index=False)



if __name__ == "__main__":
    main()