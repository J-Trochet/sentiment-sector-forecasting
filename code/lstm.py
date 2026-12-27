"""An LSTM neural network that forecasts tomorrow's volatility from the last 22 trading days.

The settings were fixed before the first run.
"""
import numpy as np
import pandas as pd
import tensorflow as tf

from helpers import FUNDS, PRICES, forecast_table

TIME_STEPS = 22      # trading days read before each forecast, about one month
UNITS = 32           # size of the network's memory
BATCH_SIZE = 256
MAX_EPOCHS = 30      # passes over the training data
PATIENCE = 3         # stop after 3 passes without improvement
SEEDS = [1, 2, 3]    # three networks, whose forecasts are averaged


def make_windows(values):
    """Stack the days into windows: each window holds one day and the 21 days before it."""
    windows = []
    for end in range(TIME_STEPS, len(values) + 1):
        windows.append(values[end - TIME_STEPS:end])
    return np.stack(windows)


def prepare_fund(fund_data, columns, year):
    """Windows, standardised targets and calendar years for one fund.

    The averages and standard deviations come from the training years only.
    """
    fund_data = fund_data[fund_data["date"].dt.year <= year]
    train = fund_data[fund_data["date"].dt.year < year]
    inputs = (fund_data[columns] - train[columns].mean()) / train[columns].std()
    centre, spread = train["target_logvar"].mean(), train["target_logvar"].std()
    target = (fund_data["target_logvar"] - centre) / spread

    x = make_windows(inputs.to_numpy(dtype="float32"))
    y = target.to_numpy(dtype="float32")[TIME_STEPS - 1:]
    year_of = fund_data["date"].dt.year.to_numpy()[TIME_STEPS - 1:]
    return x, y, year_of, centre, spread


def lstm_model(number_of_inputs):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(TIME_STEPS, number_of_inputs)),
        tf.keras.layers.LSTM(UNITS),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return model


def forecast_year(data, columns, year):
    """Train on all funds and all earlier years, then forecast one year for each fund."""
    prepared = {}
    for fund in FUNDS:
        fund_data = data[data["fund"] == fund].sort_values("date")
        prepared[fund] = prepare_fund(fund_data, columns, year)

    # The last training year decides when to stop. The network never learns from it.
    x_train, y_train, x_stop, y_stop = [], [], [], []
    for x, y, year_of, _, _ in prepared.values():
        x_train.append(x[year_of < year - 1])
        y_train.append(y[year_of < year - 1])
        x_stop.append(x[year_of == year - 1])
        y_stop.append(y[year_of == year - 1])
    x_train, y_train = np.concatenate(x_train), np.concatenate(y_train)
    x_stop, y_stop = np.concatenate(x_stop), np.concatenate(y_stop)

    total = {fund: 0 for fund in FUNDS}
    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        model = lstm_model(len(columns))
        stop = tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
        model.fit(x_train, y_train, validation_data=(x_stop, y_stop), epochs=MAX_EPOCHS,
                  batch_size=BATCH_SIZE, callbacks=[stop], verbose=0)
        for fund, (x, _, year_of, _, _) in prepared.items():
            forecast = model.predict(x[year_of == year], batch_size=BATCH_SIZE, verbose=0)
            total[fund] = total[fund] + forecast[:, 0]

    # Back from standardised values to log variance
    forecasts = {}
    for fund, (_, _, _, centre, spread) in prepared.items():
        forecasts[fund] = centre + spread * total[fund] / len(SEEDS)
    return forecasts


def lstm_forecasts(data, added, years):
    """Year-by-year LSTM forecasts, in the same format as the other volatility models."""
    by_year = {}
    for year in years:
        by_year[year] = forecast_year(data, PRICES + added, year)

    tables = []
    for fund in FUNDS:
        fund_data = data[data["fund"] == fund].sort_values("date")
        forecasts = [by_year[year][fund] for year in years]
        tables.append(forecast_table(fund_data, fund, "target_logvar", years, forecasts))
    return pd.concat(tables, ignore_index=True)
