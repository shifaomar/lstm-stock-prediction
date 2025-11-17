import numpy as np
import os
import pandas as pd
import argparse
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
import keras_tuner as kt
from scikeras.wrappers import KerasRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import EarlyStopping

import process

tf.get_logger().setLevel('ERROR') # silence warnings that complain about model being rebuilt from param_grid



def main():

    # {stock}_{window size}_{num features}_{num labels}
    models = {
        "aapl_6_9_5" : train_aapl_6_9_5,
        "aapl_5_5_5" : train_aapl_5_5_5,
        "aapl_5_1_1" : train_aapl_5_1_1,
        "aapl_20_9_5" : train_aapl_20_9_5,
        "msft_6_9_5" : train_msft_6_9_5,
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

    num_steps = 25

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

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

    num_steps = 125

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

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

    num_steps = 20

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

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

    num_steps = 25

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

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

    num_steps = 25

    # train model
    model = train_model(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

    # generate graph
    generate_results_graph(model=model, name=name, train_split=train_split, window_size=window_size,
                           features=features, labels=labels, stock=stock, steps=num_steps)



def train_model(name, train_split, window_size, features, labels, stock):

    # process data
    process.run(name=name, train_split=train_split, window_size=window_size, features=features, labels=labels, stock=stock)

    # load data
    data_train = np.load(f"processed/{name}/train.npz")
    data_test = np.load(f"processed/{name}/test.npz")
    X_train = data_train["X"]
    y_train = data_train["y"]
    X_test = data_test["X"]
    y_test = data_test["y"]

    # function to build model
    def create_model(lstm_units, lstm_layers, dropout_rate, dense_units, learning_rate):
        model = Sequential()
        model.add(Input(shape=(window_size, len(features))))

        # lstm layers
        for i in range(lstm_layers - 1):
            model.add(LSTM(units=lstm_units, return_sequences=True))
        model.add(LSTM(units=lstm_units, return_sequences=False))

        # dense layers
        model.add(Dropout(dropout_rate))
        if dense_units > 0:
            model.add(Dense(units=dense_units, activation="relu"))
            model.add(Dropout(dropout_rate))
        model.add(Dense(len(labels), activation="linear"))

        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=["mae"]
        )
        return model

    # early stopping
    keras_regressor = KerasRegressor(
        model=create_model,
        epochs=1000,
        validation_split=0.2,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=50,
                min_delta=1e-4,
                restore_best_weights=True,
                verbose=0
            )
        ],
        verbose=0,
    )

    # param grid
    param_grid = {
        "model__lstm_units": [32, 64, 128, 256],
        "model__lstm_layers": [1, 2, 3, 4],
        "model__dropout_rate": [0.0, 0.1, 0.2, 0.3, 0.4],
        "model__learning_rate": [1e-4, 5e-4, 1e-3, 5e-3],
        "model__dense_units": [0, 25, 50, 100, 200],
        "batch_size": [16, 32, 64, 128],
    }

    # time series cv
    tscv = TimeSeriesSplit(n_splits=5)

    # random param search
    random_search = RandomizedSearchCV(
        estimator=keras_regressor,
        param_distributions=param_grid,
        n_iter=25,
        scoring="neg_mean_squared_error",
        cv=tscv,
        random_state=12345,
        n_jobs=1,
        verbose=10,
        error_score="raise"
    )

    random_search.fit(X_train, y_train)

    print("\n=== Best Parameters ===")
    for param, value in random_search.best_params_.items():
        print(f"{param}: {value}")
    print(f"\nBest CV score (MSE): {-random_search.best_score_:.6f}")

    # predict test data
    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)

    # test metrics
    test_mse = mean_squared_error(y_test, y_pred)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)

    print("\n=== Test Performance ===")
    print(f"Test RMSE : {test_rmse:.6f}")
    print(f"Test MSE  : {test_mse:.6f}")
    print(f"Test MAE  : {test_mae:.6f}")
    print(f"Test R2   : {test_r2:.4f}")

    best_model.model_.save(f"models/{name}.keras")

    return best_model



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