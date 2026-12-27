"""Mixes of indicators: which mixes exist, how one is chosen, and how it forecasts."""
from itertools import combinations

import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from helpers import (FUNDS, PRICES, forecast_one_fund, forecast_one_fund_with, forecast_table,
                     logistic_model, pick_columns)

BLOCKS = {
    "VIX": ["log_vix"],
    "credit": ["credit"],
    "policy + news": ["log_policy_uncertainty", "news"],
    "fear and greed": ["fear_greed"],
    "MA": ["ma50_gap", "ma200_gap"],
    "MACD": ["macd"],
    "RSI + Bollinger": ["rsi", "bollinger", "bollinger_width"],
    "volume": ["relative_volume"],
}
# The other blocks come from prices and volumes
SENTIMENT_BLOCKS = ["VIX", "credit", "policy + news", "fear and greed"]


# The first, smaller set of blocks
SMALL_BLOCKS = {
    "MA": ["ma50_gap", "ma200_gap"],
    "MACD": ["macd"],
    "VIX": ["log_vix"],
    "other sentiment": ["credit", "log_policy_uncertainty", "news"],
}


def all_mixes(blocks, separator):
    """Every way to combine the blocks. The name of a mix lists its blocks."""
    mixes = {"nothing added": []}
    for size in range(1, len(blocks) + 1):
        for names in combinations(blocks, size):
            columns = []
            for name in names:
                columns = columns + blocks[name]
            mixes[separator.join(names)] = columns
    return mixes


MIXES = all_mixes(BLOCKS, " | ")  # 256 mixes
SMALL_MIXES = all_mixes(SMALL_BLOCKS, " + ")  # 16 mixes


def without_sentiment(mix):
    """The same mix after taking out its sentiment blocks."""
    kept = [name for name in mix.split(" | ") if name not in SENTIMENT_BLOCKS]
    if not kept:
        return "nothing added"
    return " | ".join(kept)


def remove_sentiment(choices):
    """without_sentiment for a whole table of choices."""
    result = choices.copy()
    for fund in result.columns:
        result[fund] = [without_sentiment(mix) for mix in result[fund]]
    return result


# ---------------------------------------------------------------- the small set of mixes

def choose_and_forecast(data, fund, target, years):
    """At the start of each year, pick the best small mix on earlier years, then forecast the year.

    "Best" is the highest accuracy for up or down days, the lowest squared error for volatility.
    """
    fund_data = data[data["fund"] == fund].sort_values("date")
    if target == "target_up":
        make_model, scoring, base = logistic_model, "accuracy", []
        candidates = {name: added for name, added in SMALL_MIXES.items() if added}
    else:
        make_model, scoring = LinearRegression, "neg_mean_squared_error"
        base, candidates = pick_columns(PRICES, fund), SMALL_MIXES

    tables, choices = [], []
    for year in years:
        train = fund_data[fund_data["date"].dt.year < year]
        scores = {}
        for name, added in candidates.items():
            fold_scores = cross_val_score(make_model(), train[base + added], train[target],
                                          cv=TimeSeriesSplit(n_splits=5), scoring=scoring)
            scores[name] = fold_scores.mean()
        best = max(scores, key=scores.get)
        choices.append({"fund": fund, "year": year, "chosen": best})
        forecasts = forecast_one_fund_with(fund_data, base + candidates[best], target, [year],
                                           make_model)
        tables.append(forecast_table(fund_data, fund, target, [year], forecasts))
    return pd.concat(tables), pd.DataFrame(choices)


def tailored_forecasts(data, target, years):
    """choose_and_forecast for the ten funds, four at a time."""
    results = Parallel(n_jobs=4)(delayed(choose_and_forecast)(data, fund, target, years)
                                 for fund in FUNDS)
    forecasts = pd.concat([result[0] for result in results], ignore_index=True)
    choices = pd.concat([result[1] for result in results], ignore_index=True)
    return forecasts, choices


# ---------------------------------------------------------------- the 256 mixes

def squared_errors(train, test, base):
    """Total squared error of a linear regression for each of the 256 mixes."""
    y_train, y_test = train["target_logvar"].to_numpy(), test["target_logvar"].to_numpy()
    errors = {}
    for mix, added in MIXES.items():
        columns = base + added
        model = LinearRegression().fit(train[columns].to_numpy(), y_train)
        errors[mix] = ((y_test - model.predict(test[columns].to_numpy())) ** 2).sum()
    return pd.Series(errors)


def cross_validate(train, base):
    """Average squared error of each mix in time-ordered cross-validation with five folds."""
    total = 0
    for earlier, later in TimeSeriesSplit(n_splits=5).split(train):
        errors = squared_errors(train.iloc[earlier], train.iloc[later], base)
        total = total + errors / len(later)
    return total / 5


def score_mixes(data, fund, years):
    """For one fund: the cross-validation score of each mix before each year, and at the end.

    Also returns the squared error each mix would have had if used in every year. Reading off the
    best one there is hindsight. It is kept so that every mix tried is reported.
    """
    fund_data = data[data["fund"] == fund].sort_values("date")
    year_of_day = fund_data["date"].dt.year
    base = pick_columns(PRICES, fund)

    scores, total_error = {}, 0
    for year in years:
        train, test = fund_data[year_of_day < year], fund_data[year_of_day == year]
        scores[year] = cross_validate(train, base)
        total_error = total_error + squared_errors(train, test, base)
    scores["final"] = cross_validate(fund_data, base)
    return pd.DataFrame(scores), total_error


def score_all_funds(data, years):
    """score_mixes for the ten funds, four at a time."""
    results = Parallel(n_jobs=4)(delayed(score_mixes)(data, fund, years) for fund in FUNDS)
    scores, errors = {}, {}
    for fund, (fund_scores, fund_errors) in zip(FUNDS, results):
        scores[fund], errors[fund] = fund_scores, fund_errors
    return scores, pd.DataFrame(errors)


# ---------------------------------------------------------------- forecasting

def same_every_year(mix_by_fund, years):
    """A table of choices in which each fund keeps one mix (or one rule)."""
    return pd.DataFrame([mix_by_fund] * len(years), index=list(years))


def forecast_mixes(data, choices, years):
    """Year-by-year volatility forecasts.

    choices gives the mix for each year (row) and each fund (column).
    """
    tables = []
    for fund in FUNDS:
        fund_data = data[data["fund"] == fund].sort_values("date")
        for year in years:
            columns = pick_columns(PRICES, fund) + MIXES[choices.loc[year, fund]]
            forecasts = forecast_one_fund(fund_data, columns, "target_logvar", [year])
            tables.append(forecast_table(fund_data, fund, "target_logvar", [year], forecasts))
    return pd.concat(tables, ignore_index=True)
