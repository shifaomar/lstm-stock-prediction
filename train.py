import numpy as np
import os
import pandas as pd
import argparse
import joblib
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

    # process data
    name = "AAPL_695"
    train_split = 0.8
    window_size = 6
    features = ["open", "high", "low", "close", "volume", "ma5", "high_low_range", "rsi14", "volatility5"]
    labels = ["open", "high", "low", "close", "volume"]
    stock = "AAPL"

    # could add a check for if it already exists if it takes a while to process
    process.run(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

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

    # test model on test data
    loss, mae = best_model.evaluate(X_test, y_test, batch_size=32)
    print(f"Test loss (MSE): {loss:.4f}, Test MAE: {mae:.4f}")

    # generate graph
    generate_results_graph(model=best_model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock)



def generate_results_graph(model, name, train_split, window_size, features, labels, stock):
    data = pd.read_csv("data/S&P 500 stock data/all_stocks_5yr.csv")
    data = data[data["Name"] == stock]
    data = data.drop(columns=["Name"])
    data["date"] = pd.to_datetime(data["date"])

    input_scaler = joblib.load(f"processed/{name}/input_scaler.pkl")
    output_scaler = joblib.load(f"processed/{name}/output_scaler.pkl")

    # get test split
    train_len = int(len(data) * train_split)
    test_data = data.iloc[train_len:]
    
    # divide in half
    half_len = len(test_data) // 2
    test_shared = test_data.iloc[:half_len]
    test_real = test_data.iloc[half_len:]
    
    # predict n steps
    steps = 70
    predictions = predict_n_steps(model=model, input_scaler=input_scaler, output_scaler=output_scaler, data=test_shared,
                                  steps=steps, window_size=window_size, features=features, labels=labels)

    # plot close values
    plt.figure(figsize=(14, 7))
    plt.plot(test_shared["date"], test_shared["close"], label="Historical")
    plt.plot(test_real["date"][:steps], predictions[:, 3], label="Predicted")  # Index 3 assumes "close"
    plt.plot(test_real["date"], test_real["close"], label="Real")
    plt.xlabel("Date")
    plt.ylabel("Close")
    plt.title("AAPL Prediction")
    plt.legend()
    plt.show()



def predict_n_steps(model, input_scaler, output_scaler, data, steps, window_size, features, labels):
    predictions = []
    history = data.copy()
    history = history.drop(columns=["date"])

    for n in range(steps):
        input_df = process.add_features(history, features)

        input_df = input_df[features].tail(window_size)
        input_scaled = input_scaler.transform(input_df)
        input_sample = input_scaled.reshape(1, window_size, len(features))

        pred_scaled = model.predict(input_sample, verbose=0)[0]
        pred_reshaped = pred_scaled.reshape(1, -1)
        pred_raw = output_scaler.inverse_transform(pred_reshaped)

        # create new row and append to history
        new_row = pd.DataFrame(pred_raw, columns=labels)
        history = pd.concat([history, new_row], ignore_index=True)

        predictions.append(pred_raw[0])

    return np.array(predictions)



if __name__ == "__main__":
    main()