"""Functions used in more than one notebook: data, forecasts, scores and tests."""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest, norm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- settings

# The main version uses bond fund prices. Change to "credit spread" to rerun the notebooks with the
# first version, which was tested but not kept. Its results go to a separate folder.
CREDIT_MEASURE = "bond funds"

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "data" / "results"
if CREDIT_MEASURE == "credit spread":
    RESULTS = RESULTS / "credit_spread_version"
RESULTS.mkdir(parents=True, exist_ok=True)

YEARS = range(2007, 2019)  # development years: each one is forecast from earlier years only

FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]

OWN = ["own_vol_day", "own_vol_week", "own_vol_month"]
MARKET = ["spy_vol_day", "spy_vol_week", "spy_vol_month"]
PRICES = OWN + MARKET
RETURNS = ["return_day", "return_week", "return_month"]
SENTIMENT = ["log_vix", "credit", "log_policy_uncertainty", "news"]
WITHOUT_VIX = ["credit", "log_policy_uncertainty", "news"]
TRENDS = ["ma50_gap", "ma200_gap", "macd"]


# ---------------------------------------------------------------- data

def load_dataset(credit_measure=CREDIT_MEASURE):
    """One row per fund and day, with every indicator known at the close of that day.

    The VIX and policy uncertainty are in logs, because both have a few extreme peaks and
    volatility is already in logs. The column "credit" is high when investors worry about companies:
    - "bond funds": how much company bonds (LQD) lagged Treasuries (IEF) over 20 days, from 2002.
    - "credit spread": the Baa yield minus the 10-year Treasury yield, one day late, from 1999.
    """
    data = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["date"])
    trend = pd.read_csv(PROCESSED / "trend_indicators.csv", parse_dates=["date"])
    extra = pd.read_csv(PROCESSED / "extra_indicators.csv", parse_dates=["date"])
    fear_greed = pd.read_csv(PROCESSED / "fear_greed.csv", parse_dates=["date"])
    bonds = pd.read_csv(PROCESSED / "bond_check.csv", parse_dates=["date"])

    data = data.merge(trend, on=["date", "fund"], how="left")
    data = data.merge(extra, on=["date", "fund"], how="left")
    data = data.merge(fear_greed[["date", "fear_greed"]], on="date", how="left")
    data = data.merge(bonds[["date", "bond_fund_return"]], on="date", how="left")

    data["log_vix"] = np.log(data["vix"])
    data["log_policy_uncertainty"] = np.log(data["policy_uncertainty"])
    data["target_up"] = data["target_up"].astype(int)
    if credit_measure == "bond funds":
        data["credit"] = -data["bond_fund_return"]
    else:
        data["credit"] = data["credit_spread"]
    data = data.drop(columns="bond_fund_return")
    return data.dropna(subset=["credit"]).reset_index(drop=True)


def development_data(credit_measure=CREDIT_MEASURE):
    """The data up to 2018. The final test years, 2019 to 2025, are removed.

    The last day of 2018 goes too, because its "next day" is already in 2019.
    """
    data = load_dataset(credit_measure)
    last_day_of_2018 = data.loc[data["date"].dt.year == 2018, "date"].max()
    return data[data["date"] < last_day_of_2018].copy()


def pick_columns(columns, fund):
    """SPY is the market, so its market columns would repeat its own columns."""
    if fund != "SPY":
        return list(columns)
    return [column for column in columns if column not in MARKET]


# ---------------------------------------------------------------- forecasts, year by year

def forecast_one_fund(fund_data, columns, target, years):
    all_forecasts = []
    for year in years:
        # rows from all the years before this one
        train = fund_data[fund_data["date"].dt.year < year]
        # rows from this year only
        test = fund_data[fund_data["date"].dt.year == year]

        model = LinearRegression()
        model.fit(train[columns], train[target])
        forecast = model.predict(test[columns])
        all_forecasts.append(forecast)
    return all_forecasts


def forecast_one_fund_with(fund_data, columns, target, years, make_model):
    """The same loop for any other model. make_model is a function that returns a new model.

    For a classifier, the forecast is the probability of an up day.
    """
    forecasts = []
    for year in years:
        train = fund_data[fund_data["date"].dt.year < year]
        test = fund_data[fund_data["date"].dt.year == year]
        model = make_model()
        model.fit(train[columns], train[target])
        if hasattr(model, "predict_proba"):
            forecasts.append(model.predict_proba(test[columns])[:, 1])
        else:
            forecasts.append(model.predict(test[columns]))
    return forecasts


def forecast_one_fund_with_index(fund_data, sentiment, others, target, years, make_model):
    """The same loop with one sentiment index in place of the separate sentiment series."""
    forecasts = []
    for year in years:
        train = fund_data[fund_data["date"].dt.year < year]
        test = fund_data[fund_data["date"].dt.year == year]

        # Step 1: standardise the sentiment series with the training years only
        scaler = StandardScaler().fit(train[sentiment])
        train_standard = scaler.transform(train[sentiment])
        test_standard = scaler.transform(test[sentiment])

        # Step 2: combine them into one index, the first principal component
        pca = PCA(n_components=1).fit(train_standard)
        train_index = pca.transform(train_standard)
        test_index = pca.transform(test_standard)

        # Step 3: regress on the index and the other columns
        model = make_model()
        model.fit(np.column_stack([train_index, train[others]]), train[target])
        inputs = np.column_stack([test_index, test[others]])
        if hasattr(model, "predict_proba"):
            forecasts.append(model.predict_proba(inputs)[:, 1])
        else:
            forecasts.append(model.predict(inputs))
    return forecasts


def forecast_table(fund_data, fund, target, years, forecasts):
    """Put the forecasts (one list per year) next to what really happened."""
    test = fund_data[fund_data["date"].dt.year.isin(years)]
    return pd.DataFrame({"fund": fund, "date": test["date"], "actual": test[target],
                         "forecast": np.concatenate(forecasts)})


def forecasts_for(data, fund, columns, target, years, make_model, index_of):
    fund_data = data[data["fund"] == fund].sort_values("date")
    columns = pick_columns(columns, fund)
    if index_of is not None:
        forecasts = forecast_one_fund_with_index(fund_data, index_of, columns, target, years,
                                                 make_model or LinearRegression)
    elif make_model is not None:
        forecasts = forecast_one_fund_with(fund_data, columns, target, years, make_model)
    else:
        forecasts = forecast_one_fund(fund_data, columns, target, years)
    return forecast_table(fund_data, fund, target, years, forecasts)


def yearly_forecasts(data, columns, target, years, make_model=None, index_of=None):
    """Year-by-year forecasts for all ten funds, with one separate model per fund.

    For 2007 a model learns from the years up to 2006, for 2008 from the years up to 2007, etc.
    Without make_model, the model is a linear regression. With index_of (a list of sentiment
    series), these series are first combined into one PCA index.
    """
    # The funds are independent, so four are computed at the same time to save time
    tables = Parallel(n_jobs=4)(
        delayed(forecasts_for)(data, fund, columns, target, years, make_model, index_of)
        for fund in FUNDS)
    return pd.concat(tables, ignore_index=True)


def volatility_forecasts(data, added, years=YEARS):
    """Linear regression on past prices plus the added columns."""
    return yearly_forecasts(data, PRICES + added, "target_logvar", years)


def logistic_model():
    return make_pipeline(StandardScaler(), LogisticRegression())


# ---------------------------------------------------------------- calm and stressed days

REGIME_COLUMNS = ["spy_vol_month", "log_vix", "credit"]


def find_stressed_days(data, years):
    """k-means with two groups. The group with the higher average VIX is called "stressed".

    The groups for each year are learned from earlier years only. Returns True or False per date.
    """
    market = data[data["fund"] == "SPY"].set_index("date")[REGIME_COLUMNS]
    pieces = []
    for year in years:
        train, test = market[market.index.year < year], market[market.index.year == year]
        scaler = StandardScaler().fit(train)
        groups = KMeans(n_clusters=2, random_state=0, n_init=10).fit(scaler.transform(train))
        average_vix = groups.cluster_centers_[:, REGIME_COLUMNS.index("log_vix")]
        stressed_group = average_vix.argmax()
        is_stressed = groups.predict(scaler.transform(test)) == stressed_group
        pieces.append(pd.Series(is_stressed, index=test.index))
    return pd.concat(pieces)


# ---------------------------------------------------------------- scores

def error_reduction(actual, forecast, reference):
    """Share of the reference's squared error that the forecast removes.

    0 = no better than the reference, 1 = perfect, negative = worse.
    With the historical mean as reference, this is the out-of-sample R squared.
    """
    return 1 - ((actual - forecast) ** 2).sum() / ((actual - reference) ** 2).sum()


def gain_per_fund(table, reference, days=None):
    """Percentage of the reference model's squared error that disappears, for each fund.

    days selects some of the rows. By default, all days count.
    """
    if days is None:
        days = pd.Series(True, index=table.index)
    gains = {}
    for fund in FUNDS:
        rows = (table["fund"] == fund) & days
        gains[fund] = 100 * error_reduction(table["actual"][rows], table["forecast"][rows],
                                            reference["forecast"][rows])
    return pd.Series(gains)


def improvement(before, after):
    """Squared error of the first model minus that of the second, day by day."""
    assert (before["date"].values == after["date"].values).all()
    assert (before["fund"].values == after["fund"].values).all()
    error_before = (before["actual"] - before["forecast"]) ** 2
    error_after = (after["actual"] - after["forecast"]) ** 2
    return error_before - error_after


def score_direction(table):
    """Up or down forecasts against always saying "up", for each fund.

    The two only differ on days when the model says "down", so the model wins exactly when more than
    half of its "down" calls are right. The p-value asks how easily coin tosses could do as well. It
    is multiplied by ten because ten funds are tested (Bonferroni).
    """
    rows = []
    for fund in FUNDS:
        days = table[table["fund"] == fund]
        accuracy = 100 * accuracy_score(days["actual"], days["forecast"] > 0.5)
        always_up = 100 * days["actual"].mean()
        down_days = days[days["forecast"] <= 0.5]
        calls, right = len(down_days), int((down_days["actual"] == 0).sum())
        if calls > 0:
            share_right, p = 100 * right / calls, binomtest(right, calls, 0.5).pvalue
        else:
            share_right, p = np.nan, 1.0
        rows.append({"fund": fund, "accuracy %": accuracy, "always up %": always_up,
                     "difference": accuracy - always_up,
                     "AUC": roc_auc_score(days["actual"], days["forecast"]),
                     "down calls": calls, "down calls right %": share_right,
                     "p x 10": min(1.0, 10 * p)})
    return pd.DataFrame(rows).set_index("fund")


# ---------------------------------------------------------------- significance

def average_difference_test(difference, lags=22):
    """p-value for "the average daily difference is zero" (Diebold-Mariano type test).

    Errors on neighbouring days resemble each other, so days are not independent pieces of evidence.
    The Newey-West correction widens the uncertainty for this, looking back one trading month.
    """
    d = np.asarray(difference, dtype=float)
    if (d == 0).all():
        return 1.0  # the two models are identical
    n = len(d)
    centred = d - d.mean()
    variance = (centred ** 2).mean()
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)  # days further apart count less
        covariance = (centred[lag:] * centred[:-lag]).sum() / n
        variance += 2 * weight * covariance
    standard_error = np.sqrt(variance / n)
    return 2 * norm.sf(abs(d.mean() / standard_error))


def fund_p_values(before, after):
    """One p-value per fund, multiplied by ten because ten funds are tested (Bonferroni)."""
    better = improvement(before, after)
    p_values = {}
    for fund in FUNDS:
        p = average_difference_test(better[before["fund"] == fund])
        p_values[fund] = min(1.0, 10 * p)
    return pd.Series(p_values)


def pooled_test(before, after):
    """p-value for "the second model is as good as the first", using all funds together.

    The ten funds move together, so they are not ten separate pieces of evidence. The improvement is
    first averaged over the funds for each day. That gives one number per day, which is then tested.
    """
    return average_difference_test(improvement(before, after).groupby(before["date"]).mean())


# The seven comparisons of the final test, fixed on 27 December 2026 before it was run.
# Each one names the first model and the second model, which should be better.
COMPARISONS = {
    "1. VIX, against past prices":
        ("past prices", "VIX"),
    "2. VIX + credit, against VIX":
        ("VIX", "VIX + credit"),
    "3. all four sentiment series, against past prices":
        ("past prices", "all four"),
    "4. fear and greed index, against past prices":
        ("past prices", "fear and greed"),
    "5. shared mix, against the same mix without sentiment":
        ("shared without sentiment", "shared mix"),
    "6. personal mix, against the same mix without sentiment":
        ("personal without sentiment", "personal mix"),
    "7. personal mix, against shared mix":
        ("shared mix", "personal mix"),
}


# Added on 27 December 2026, also before the final test
LSTM_COMPARISON = {
    "8. LSTM, against linear regression with the same inputs":
        ("VIX + credit", "LSTM"),
}


def run_comparisons(forecasts, comparisons=COMPARISONS):
    """The comparisons in one table. forecasts holds one forecast table per model name.

    Each p-value is multiplied by the number of comparisons.
    """
    rows = []
    for name, (first, second) in comparisons.items():
        before, after = forecasts[first], forecasts[second]
        gain = gain_per_fund(after, before)
        significant = (fund_p_values(before, after) < 0.05) & (gain > 0)
        p = pooled_test(before, after)
        rows.append({"comparison": name,
                     "average gain %": gain.mean(),
                     "funds improved": int((gain > 0).sum()),
                     "funds significant alone (p x 10 < 0.05)": int(significant.sum()),
                     "all funds together, p": p,
                     f"p x {len(comparisons)}": min(1.0, len(comparisons) * p)})
    return pd.DataFrame(rows).set_index("comparison")


def direction_scores(forecasts):
    """Up or down forecasts against always saying "up".

    Returns the averages over ten funds with one test for all funds together, and the difference
    in accuracy for each fund.
    """
    rows, by_fund = [], {}
    for name, table in forecasts.items():
        says_up = table["forecast"] > 0.5
        went_up = table["actual"] == 1
        # +1 when only the model was right, -1 when only "always up" was right, 0 when they agree
        difference = (says_up == went_up).astype(float) - went_up.astype(float)
        by_fund[name] = 100 * difference.groupby(table["fund"]).mean().loc[FUNDS]

        accuracy, always_up, balanced = [], [], []
        for fund in FUNDS:
            rows_of_fund = table["fund"] == fund
            actual, call = table["actual"][rows_of_fund], says_up[rows_of_fund]
            accuracy.append(accuracy_score(actual, call))
            always_up.append(actual.mean())
            balanced.append(balanced_accuracy_score(actual, call))

        daily = difference.groupby(table["date"]).mean()
        rows.append({"model": name,
                     "accuracy %": 100 * np.mean(accuracy),
                     "always up %": 100 * np.mean(always_up),
                     "balanced accuracy %": 100 * np.mean(balanced),
                     "says down %": 100 * (~says_up).mean(),
                     "funds better than always up": int((by_fund[name] > 0).sum()),
                     "all funds together, p": average_difference_test(daily)})
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(by_fund)
