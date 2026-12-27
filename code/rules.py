"""Rules that combine a trading signal with volatility to say "up" or "down"."""
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from helpers import FUNDS, forecast_table, volatility_forecasts

SIGNALS = {"200-day average": "ma200_gap", "50-day average": "ma50_gap", "MACD": "macd"}
TREE_INPUTS = ["ma50_gap", "ma200_gap", "macd", "rsi", "forecast_volatility",
               "volatility_against_median"]


def direction_rule(ma200_gap, high_volatility):
    # ma200_gap: negative when the price is below its 200-day average
    # high_volatility: True or False
    # return 1 for "up" and 0 for "down"
    if ma200_gap <0 and high_volatility:
        return 0
    else:
        return 1


def add_forecast_volatility(data, last_year, added=("log_vix", "credit")):
    """Add our own forecast of tomorrow's volatility, and its distance from its one-year median.

    The forecasts are made year by year from 2005, so each one only uses earlier years.
    """
    table = volatility_forecasts(data, list(added), range(2005, last_year + 1))
    table = table.drop(columns="actual").rename(columns={"forecast": "forecast_volatility"})
    pieces = []
    for fund in FUNDS:
        piece = table[table["fund"] == fund].copy()
        median = piece["forecast_volatility"].rolling(252).median()
        piece["volatility_against_median"] = piece["forecast_volatility"] - median
        pieces.append(piece)
    data = data.merge(pd.concat(pieces), on=["date", "fund"])
    return data.dropna(subset=["volatility_against_median"])


def rule_calls(data):
    """What each rule says on each day: 1 means "up", 0 means "down"."""
    high = data["volatility_against_median"] > 0
    calls = {"always up": pd.Series(1, index=data.index)}
    for name, column in SIGNALS.items():
        positive = data[column] > 0
        calls[f"follow, {name}"] = positive.astype(int)
        calls[f"careful, {name}"] = (positive | ~high).astype(int)
        calls[f"switch, {name}"] = (positive != high).astype(int)
    # The rule used in the final test, applied day by day
    calls["careful, 200-day average"] = pd.Series(
        [direction_rule(gap, is_high) for gap, is_high in zip(data["ma200_gap"], high)],
        index=data.index)
    return pd.DataFrame(calls)


def bad_signs(data):
    """The other indicators, written so that a negative number is a bad sign."""
    vix = data[data["fund"] == "SPY"].sort_values("date").set_index("date")["vix"]
    policy = data[data["fund"] == "SPY"].sort_values("date").set_index("date")["policy_uncertainty"]
    busy = data["relative_volume"] > 0
    return pd.DataFrame({
        "RSI below 50": data["rsi"] - 50,
        "below the lower Bollinger band": data["bollinger"],
        "falling day, high volume": data["return_day"].where(busy, 0),
        "VIX above its 50-day average": data["date"].map(vix.rolling(50).mean() - vix),
        "bond funds show fear": -data["credit"],
        "news score below zero": data["news"],
        "policy uncertainty above its median": data["date"].map(
            policy.rolling(252).median() - policy),
        "fear and greed below 45": data["fear_greed"] - 45,
    })


RULES = [f"{style}, {signal}" for signal in SIGNALS for style in ["follow", "careful", "switch"]]


def best_rule(data):
    """The most accurate rule. On a tie, the first one wins, and "always up" comes first."""
    calls = rule_calls(data)
    accuracy = {}
    for rule in calls.columns:
        accuracy[rule] = (calls[rule] == data["target_up"]).mean()
    return pd.Series(accuracy).idxmax()


def forecast_rules(data, choices, years):
    """Up or down calls. choices gives the rule for each year (row) and fund (column)."""
    tables = []
    for fund in FUNDS:
        fund_data = data[data["fund"] == fund].sort_values("date")
        for year in years:
            test = fund_data[fund_data["date"].dt.year == year]
            calls = rule_calls(test)[choices.loc[year, fund]]
            tables.append(forecast_table(fund_data, fund, "target_up", [year], [calls]))
    return pd.concat(tables, ignore_index=True)


def tuned_tree():
    """A small decision tree. Its size is chosen by time-ordered cross-validation."""
    sizes = {"max_depth": [1, 2, 3], "min_samples_leaf": [50, 200]}
    tree = DecisionTreeClassifier(criterion="entropy", random_state=0)
    return GridSearchCV(tree, sizes, cv=TimeSeriesSplit(n_splits=5), scoring="accuracy")
