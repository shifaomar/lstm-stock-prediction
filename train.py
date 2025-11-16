import numpy as np
import os
import pandas as pd
import argparse
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
import keras_tuner as kt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam, RMSprop

import process



def main():

    # {stock}_{window size}_{num features}_{num labels}
    models = {
        "aapl_6_9_5" : train_aapl_6_9_5,
        "aapl_5_5_5" : train_aapl_5_5_5,
        "aapl_5_1_1" : train_aapl_5_1_1,
        "aapl_20_9_5" : train_aapl_20_9_5,
        "msft_6_9_5" : train_msft_6_9_5,
        "aapl_6_9_5_big" : train_aapl_6_9_5_big,
    }

    # parse args
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="+", help="Which models to train", choices=models.keys())
    args = parser.parse_args()

    for m in args.model:
        models[m]()



def train_aapl_6_9_5():

    name = "AAPL_6_9_5"
    train_split = 0.8
    window_size = 6
    features = ["open", "high", "low", "close", "volume", "ma5", "high_low_range", "rsi14", "volatility5"]
    labels = ["open", "high", "low", "close", "volume"]
    stock = "AAPL"

    model_builder = build_small_model
    num_steps = 25

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features,
                        labels=labels, stock=stock, model_builder=model_builder)

    # generate graph
    generate_results_graph(model=model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock, steps=num_steps)



def train_aapl_5_5_5():

    name = "AAPL_5_5_5"
    train_split = 0.8
    window_size = 5
    features = ["open", "high", "low", "close", "volume"]
    labels = ["open", "high", "low", "close", "volume"]
    stock = "AAPL"

    model_builder = build_small_model
    num_steps = 125

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features,
                        labels=labels, stock=stock, model_builder=model_builder)

    # generate graph
    generate_results_graph(model=model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock, steps=num_steps)



def train_aapl_5_1_1():

    name = "AAPL_5_1_1"
    train_split = 0.8
    window_size = 5
    features = ["close"]
    labels = ["close"]
    stock = "AAPL"

    model_builder = build_small_model
    num_steps = 20

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features,
                        labels=labels, stock=stock, model_builder=model_builder)

    # generate graph
    generate_results_graph(model=model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock, steps=num_steps)



def train_aapl_20_9_5():

    name = "AAPL_20_9_5"
    train_split = 0.8
    window_size = 20
    features = ["open", "high", "low", "close", "volume", "ma5", "high_low_range", "rsi14", "volatility5"]
    labels = ["open", "high", "low", "close", "volume"]
    stock = "AAPL"

    model_builder = build_small_model
    num_steps = 25

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features,
                        labels=labels, stock=stock, model_builder=model_builder)

    # generate graph
    generate_results_graph(model=model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock, steps=num_steps)



def train_msft_6_9_5():

    name = "MSFT_6_9_5"
    train_split = 0.8
    window_size = 20
    features = ["open", "high", "low", "close", "volume", "ma5", "high_low_range", "rsi14", "volatility5"]
    labels = ["open", "high", "low", "close", "volume"]
    stock = "MSFT"

    model_builder = build_small_model
    num_steps = 25

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features,
                        labels=labels, stock=stock, model_builder=model_builder)

    # generate graph
    generate_results_graph(model=model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock, steps=num_steps)



def train_aapl_6_9_5_big():

    name = "AAPL_6_9_5_big"
    train_split = 0.8
    window_size = 20
    features = ["open", "high", "low", "close", "volume", "ma5", "high_low_range", "rsi14", "volatility5"]
    labels = ["open", "high", "low", "close", "volume"]
    stock = "AAPL"

    model_builder = build_big_model
    num_steps = 125

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features,
                        labels=labels, stock=stock, model_builder=model_builder)

    # generate graph
    generate_results_graph(model=model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock, steps=num_steps)



def train_model(name, train_split, window_size, features, labels, stock, model_builder):

    # process data
    # could add a check for if it already exists if it takes a while to process
    process.run(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

    # load data
    data_train = np.load(f"processed/{name}/train.npz")
    data_test = np.load(f"processed/{name}/test.npz")
    X_train = data_train["X"]
    y_train = data_train["y"]
    X_test = data_test["X"]
    y_test = data_test["y"]

    # little wrapper to pass required parameters into model_builders
    def build(hp):
        return model_builder(
            hp,
            window_size=X_train.shape[1],
            num_features=X_train.shape[2],
            num_labels=y_train.shape[1]
        )

    # search for best hyper parameters
    tuner = kt.BayesianOptimization(
        build,
        objective="val_loss",
        max_trials=25,
        executions_per_trial=1,
        directory="training",
        project_name=name
    )

    # search
    tuner.search(X_train, y_train, epochs=20, validation_split=0.2, batch_size=32)

    # get best model
    best_model = tuner.get_best_models(num_models=1)[0]

    # summary
    best_hps = tuner.get_best_hyperparameters()[0]
    print(f"Best hp: {best_hps.values}")

    # save model
    os.makedirs("models", exist_ok=True)
    best_model.save(f"models/{name}.keras")

    # test model on test data
    loss, mae = best_model.evaluate(X_test, y_test, batch_size=32)
    print(f"Test loss (MSE): {loss:.4f}, Test MAE: {mae:.4f}")

    return best_model



# build small model
def build_small_model(hp, window_size, num_features, num_labels):
    model = Sequential()
    model.add(Input(shape=(window_size, num_features)))
    model.add(LSTM(units=hp.Int("units", min_value=32, max_value=128, step=32),
                    activation=hp.Choice("activation", ["relu", "tanh"])))
    model.add(Dense(num_labels))
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model



# build big model
def build_big_model(hp, window_size, num_features, num_labels):
    model = Sequential()
    model.add(Input(shape=(window_size, num_features)))
    
    # number of LSTM layers
    num_layers = hp.Int("num_layers", min_value=1, max_value=3, step=1)
    
    # for each layer, tune hyper parameters
    for i in range(num_layers):
        units = hp.Int(f"units_{i+1}", min_value=32, max_value=256, step=32)
        activation = hp.Choice(f"activation_{i+1}", ["relu", "tanh", "sigmoid"])
        dropout = hp.Float(f"dropout_{i+1}", min_value=0.0, max_value=0.5, step=0.1)
        
        # for stacked LSTMs, return sequences except for last layer
        return_sequences = i < num_layers - 1
        
        model.add(LSTM(units=units, activation=activation, return_sequences=return_sequences))
        model.add(Dropout(rate=dropout))
    
    # output layer
    model.add(Dense(num_labels))
    
    # optimizer
    optimizer_choice = hp.Choice("optimizer", ["adam", "rmsprop"])
    learning_rate = hp.Float("learning_rate", min_value=1e-4, max_value=1e-2, sampling="log")
    
    if optimizer_choice == "adam":
        optimizer = Adam(learning_rate=learning_rate)
    else:
        optimizer = RMSprop(learning_rate=learning_rate)
    
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model



def generate_results_graph(model, name, train_split, window_size, features, labels, stock, steps):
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
    steps = min(steps, len(test_real["close"]))
    predictions = predict_n_steps(model=model, input_scaler=input_scaler, output_scaler=output_scaler, data=test_shared,
                                  steps=steps, window_size=window_size, features=features, labels=labels)

    close_idx = labels.index("close")

    # plot close values
    plt.figure(figsize=(10, 6))
    plt.plot(test_shared["date"], test_shared["close"], label="Historical")
    plt.plot(test_real["date"][:steps], predictions[:, close_idx], label="Predicted")
    plt.plot(test_real["date"], test_real["close"], label="Real")
    plt.xlabel("Date")
    plt.ylabel("Close")
    plt.title(f"{name} Prediction")
    plt.legend()

    os.makedirs(f"graphs/results", exist_ok=True)
    plt.savefig(f"graphs/results/{name}.png")



def predict_n_steps(model, input_scaler, output_scaler, data, steps, window_size, features, labels):
    predictions = []
    history = data[labels].copy()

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