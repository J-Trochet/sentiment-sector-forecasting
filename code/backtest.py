"""A small backtest: what if someone had traded on these forecasts?

The rules were fixed before it was run.
"""
import numpy as np
import pandas as pd

from helpers import FUNDS
from rules import add_forecast_volatility, direction_rule

COST = 0.0005  # 0.05% of the amount traded
TRADING_DAYS = 252  # per year


def volatility_position(volatility_against_median):
    """Share invested: usual volatility divided by forecast volatility, at most 100%.

    The forecast is the log of a variance, so half of the log difference gives the ratio of the
    volatilities. If the forecast is twice the usual volatility, half of the money is invested.
    """
    return np.minimum(1, np.exp(-0.5 * volatility_against_median))


def positions(data, last_year):
    """The share invested by each strategy, decided at the close of each day."""
    with_sentiment = add_forecast_volatility(data, last_year)
    without_sentiment = add_forecast_volatility(data, last_year, added=[])
    assert (with_sentiment["date"].values == without_sentiment["date"].values).all()

    table = with_sentiment[["date", "fund"]].copy()
    table["Buy and hold"] = 1.0
    high = with_sentiment["volatility_against_median"] > 0
    calls = []
    for gap, is_high in zip(with_sentiment["ma200_gap"], high):
        calls.append(direction_rule(gap, is_high))
    table["200-day and volatility rule"] = calls
    table["Volatility sizing, with sentiment"] = volatility_position(
        with_sentiment["volatility_against_median"])
    table["Volatility sizing, without sentiment"] = volatility_position(
        without_sentiment["volatility_against_median"])
    return table


STRATEGIES = ["Buy and hold", "200-day and volatility rule", "Volatility sizing, with sentiment",
              "Volatility sizing, without sentiment"]


def daily_results(position, next_return):
    """The strategy's return on the next day after costs, and the share of the money traded.

    The first purchase is not charged, because every strategy starts invested in some way.
    """
    traded = position.diff().abs().fillna(0)
    return position * next_return - COST * traded, traded


def summary(returns, position, traded):
    """The usual figures of a fund factsheet."""
    yearly_return = 100 * TRADING_DAYS * returns.mean()
    yearly_volatility = 100 * np.sqrt(TRADING_DAYS) * returns.std()
    wealth = (1 + returns).cumprod()
    return {
        "return % per year": yearly_return,
        "volatility % per year": yearly_volatility,
        "return / volatility": yearly_return / yearly_volatility,
        "largest loss from a peak %": 100 * (wealth / wealth.cummax() - 1).min(),
        "average share invested %": 100 * position.mean(),
        "times the capital traded per year": TRADING_DAYS * traded.mean(),
        "cost % per year": 100 * TRADING_DAYS * COST * traded.mean(),
    }


def run_backtest(data, years):
    """Every strategy on every fund. Returns the summary table and the daily returns."""
    table = positions(data, years[-1])
    # Tomorrow's return, as a simple return: today's position earns it
    next_return = np.exp(data.sort_values("date").groupby("fund")["return_day"].shift(-1)) - 1
    prices = data[["date", "fund"]].copy()
    prices["next_return"] = next_return
    table = table.merge(prices, on=["date", "fund"]).dropna(subset=["next_return"])
    table = table[table["date"].dt.year.isin(years)]

    rows, daily = [], []
    for fund in FUNDS:
        days = table[table["fund"] == fund].sort_values("date").set_index("date")
        for strategy in STRATEGIES:
            returns, traded = daily_results(days[strategy], days["next_return"])
            rows.append({"strategy": strategy, "fund": fund,
                         **summary(returns, days[strategy], traded)})
            daily.append(pd.DataFrame({"strategy": strategy, "fund": fund, "return": returns}))
    return pd.DataFrame(rows), pd.concat(daily).reset_index()
