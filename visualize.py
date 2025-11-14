import numpy as np
import pandas as pd
import os
import argparse
import matplotlib.pyplot as plt



SP_500_DATA_PATH = "data/S&P 500 stock data/all_stocks_5yr.csv"



def main():

    # this is all to create plots, either for understanding the data or for presentation/report

    plots = {
        "stock_values" : generate_stock_values,
    }

    # parse args
    args = parse_args(plots)

    for p in args.plot:
        plots[p]()



def parse_args(plots):
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", nargs="+", help="Which graphs to generate", choices=plots.keys())
    return parser.parse_args()



def generate_stock_values():
    data = pd.read_csv(SP_500_DATA_PATH)

    names = ["MSFT", "AAPL", "NVDA"]
    stocks = [data[data["Name"] == n].copy() for n in names]

    for name, stock in zip(names, stocks):
        stock["date"] = pd.to_datetime(stock["date"])

        plt.figure(figsize=(10, 6))

        # plt.plot(stock["date"], stock["open"],   label="open")
        # plt.plot(stock["date"], stock["high"],   label="high")
        # plt.plot(stock["date"], stock["low"],    label="low")
        plt.plot(stock["date"], stock["close"],  label="close")
        # plt.plot(stock["date"], stock["volume"], label="volume")

        plt.title(name)
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()

        os.makedirs(f"graphs/stock_values", exist_ok=True)
        plt.savefig(f"graphs/stock_values/{name}.png")
        plt.close()



if __name__ == "__main__":
    main()