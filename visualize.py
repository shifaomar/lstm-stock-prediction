import numpy as np
import pandas as pd
import os
import argparse
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import joblib
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

import process



SP_500_DATA_PATH = "data/S&P 500 stock data/all_stocks_5yr.csv"



def main():
    # this script is to create plots either for understandin the data or for the presentation/report

    # possible plots to make
    plots = {
        "stock_values" : generate_stock_values_plot,
        "pca_scatter" : generate_pca_scatter_plot,
        "acf_pacf" : generate_acf_pacf_plot,
    }

    # parse args
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", nargs="+", help="Which graphs to generate", choices=plots.keys())
    args = parser.parse_args()

    for p in args.plot:
        plots[p]()



def generate_stock_values_plot():
    '''
    Function to make plots to show what the raw data looks like.
    '''

    # get raw data
    data = pd.read_csv(SP_500_DATA_PATH)

    # select specific tickers
    names = ["MSFT", "AAPL", "NVDA"]
    stocks = [data[data["Name"] == n].copy() for n in names]

    # make a plot for each ticker
    for name, stock in zip(names, stocks):
        stock["date"] = pd.to_datetime(stock["date"])

        plt.figure(figsize=(10, 6))

        # use selected base features
        plt.plot(stock["date"], stock["open"], label="open")
        plt.plot(stock["date"], stock["high"], label="high")
        plt.plot(stock["date"], stock["low"], label="low")
        plt.plot(stock["date"], stock["close"], label="close")
        # plt.plot(stock["date"], stock["volume"], label="volume")

        # make and save plot
        plt.title(name)
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()

        os.makedirs(f"graphs/stock_values", exist_ok=True)
        plt.savefig(f"graphs/stock_values/{name}.png")
        plt.close()



def generate_pca_scatter_plot():
    '''
    Function to make PCA scatter plots for certain features
    '''

    # features to focus the graph around
    features = ["close", "rsi14", "volatility5"]
    
    for feature in features:
        # process data for this feature
        process.run(name="pca_scatter_plot", train_split=0.8, window_size=10, features=[feature],
                    labels=["close_diff"], stock="AAPL")

        # load processed data
        data = np.load("processed/pca_scatter_plot/train.npz")
        scaler = joblib.load("processed/pca_scatter_plot/output_scaler.pkl")
        X = data["X"]
        y = data["y"]

        num, window_size, num_features = X.shape
        X_flat = X.reshape(num, window_size * num_features)

        # apply pca
        pca_2d = PCA(n_components=2)
        pca_3d = PCA(n_components=3)
        X_2d = pca_2d.fit_transform(X_flat)
        X_3d = pca_3d.fit_transform(X_flat)

        # red for decrease, green for increase
        y = scaler.inverse_transform(y.reshape(-1, 1))  # inverse transform from LSTM ready to real value
        colors = np.array(["red" if label < 0 else "green" for label in y])

        os.makedirs("graphs/pca_increase_decrease", exist_ok=True)

        # 2d
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=colors, alpha=0.7)
        ax.set_title(f"2D PCA Increase/Decrease - {feature}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        plt.savefig(f"graphs/pca_increase_decrease/2d_{feature}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # 3d
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], c=colors, alpha=0.7)
        ax.set_title(f"3D PCA Increase/Decrease - {feature}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_zlabel("PC3")
        plt.savefig(f"graphs/pca_increase_decrease/3d_{feature}.png", dpi=300, bbox_inches="tight")
        plt.close()



def generate_acf_pacf_plot():
    '''
    Function to make ACF and PACF graphs on all features.
    '''

    # load raw data
    data = pd.read_csv(SP_500_DATA_PATH)
    data = data[data["Name"] == "AAPL"].copy()

    # feature list
    additional_features = ["ma5", "ma10", "ma20", "ewma5", "close_diff", "log_return", "close_open_diff",
                           "volatility5", "volatility10", "high_low_range", "volume_change", "rsi14",
                           "open", "high", "low", "close", "volume"]
    data = process.add_features(df=data, additional_features=additional_features)

    # for each feature, make ACF and PACF graph
    for feature in additional_features:

        series = data[feature].dropna()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        plot_acf(series, ax=axes[0], lags=30)
        plot_pacf(series, ax=axes[1], lags=30)
        axes[0].set_title(f"ACF - {feature}")
        axes[1].set_title(f"PACF - {feature}")
        plt.tight_layout()

        os.makedirs("graphs/acf_pacf", exist_ok=True)
        plt.savefig(f"graphs/acf_pacf/{feature}.png", dpi=300, bbox_inches="tight")
        plt.close()



if __name__ == "__main__":
    main()