import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import tensorflow as tf
import keras_tuner as kt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense

import process



def main():

    models = {
        "lstm_695" : train_lstm_695,
    }

    # parse args
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="+", help="Which models to train", choices=models.keys())
    args = parser.parse_args()

    for m in args.model:
        models[m]()



def train_lstm_695():

    args = parse_args()

    # process data
    # could add a check for if it already exists if it takes a while to process
    print("Processing Data")
    process.run(name="AAPL_695", train_split=0.8, window_size=6,
                features=["open", "high", "low", "close", "volume", "ma5", "high_low_range", "rsi14", "volatility5"],
                labels=["open", "high", "low", "close", "volume"], stock="AAPL")

    # load data
    data_train = np.load("processed/AAPL_695/train.npz")
    data_test = np.load("processed/AAPL_695/test.npz")
    X_train = data_train["X"]
    y_train = data_train["y"]
    X_test = data_test["X"]
    y_test = data_test["y"]

    # define model
    def build_model(hp):
        model = Sequential()
        model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))
        model.add(LSTM(units=hp.Int("units", min_value=32, max_value=128, step=32),
                       activation=hp.Choice("activation", ["relu", "tanh"])))
        model.add(Dense(y_train.shape[1]))
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        return model

    tuner = kt.RandomSearch(
        build_model,
        objective="val_mae",  # maybe "val_loss"
        max_trials=20,
        executions_per_trial=1,
        directory="training",
        project_name="AAPL_695"
    )

    # search
    tuner.search(X_train, y_train, epochs=20, validation_split=0.2, batch_size=32)

    # get best model
    best_model = tuner.get_best_models(num_models=1)[0]

    # summary
    best_hps = tuner.get_best_hyperparameters()[0]
    print(f"Best units: {best_hps.get('units')}")
    print(f"Best activation: {best_hps.get('activation')}")

    # save model
    os.makedirs("models", exist_ok=True)
    best_model.save("models/AAPL_695.keras")



def parse_args():


    return None



if __name__ == "__main__":
    main()