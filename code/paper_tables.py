"""Write the LaTeX tables of the paper from the saved results.

Usage: python paper_tables.py [results folder] [output folder]
Final test columns show a red mark until the final_*.csv files exist.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
TODO = r"\pending"
OUT.mkdir(parents=True, exist_ok=True)

NAMES = {"SPY": "S\\&P 500", "XLB": "Materials", "XLE": "Energy", "XLF": "Financials",
         "XLI": "Industrials", "XLK": "Technology", "XLP": "Consumer staples", "XLU": "Utilities",
         "XLV": "Health care", "XLY": "Consumer discret."}


def number(value, digits=1):
    text = f"{round(value, digits) + 0.0:.{digits}f}"
    return text.replace("-", "$-$")


def p_value(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, column_format, header, rows):
    lines = [r"\begin{tabular}{@{}" + column_format + "@{}}", r"\toprule",
             header + r" \\", r"\midrule"]
    for row in rows:
        lines.append(row if row.startswith("\\") else row + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- volatility, fund by fund
r2 = pd.read_csv(RESULTS / "week4_r2_linear.csv", index_col="fund")
gains = pd.read_csv(RESULTS / "week4_gains.csv")
gains = gains[gains["model"] == "linear"].pivot(index="fund", columns="added", values="gain %")
mixes = pd.read_csv(RESULTS / "personal_mixes.csv", index_col="fund")
pca = pd.read_csv(RESULTS / "week11_index_gains.csv", index_col="fund")
final_vix = None
if (RESULTS / "final_volatility.csv").exists():
    final_vix = pd.read_csv(RESULTS / "final_volatility.csv")
    final_vix = final_vix[final_vix["added"] == "VIX"].set_index("fund")["gain %"].loc[list(NAMES)]

table = pd.DataFrame({
    "R2 prices": 100 * r2["+ market past"],
    "R2 vix": 100 * r2["+ VIX"],
    "vix": gains["+ VIX"],
    "all four": gains["+ all sentiment"],
    "pca": pca["index of all four"],
    "shared": mixes["shared, year by year"],
    "personal": mixes["personal, year by year"],
}).loc[list(NAMES)]
rows = [f"{NAMES[fund]} & " + " & ".join(number(v) for v in table.loc[fund])
        + f" & {TODO if final_vix is None else number(final_vix[fund])}" for fund in table.index]
rows += [r"\midrule", "Average & " + " & ".join(number(v) for v in table.mean())
         + f" & {TODO if final_vix is None else number(final_vix.mean())}"]
write("table_volatility", "lrrrrrrrr",
      r" & \multicolumn{7}{c}{2007--2018} & 2019--2025 \\" "\n"
      r"\cmidrule(lr){2-8}\cmidrule(l){9-9}" "\n"
      r" & \multicolumn{2}{c}{$R^2$ (\%)} & \multicolumn{5}{c}{Gain over past prices (\%)} & "
      r"Gain (\%) \\" "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-8}\cmidrule(l){9-9}" "\n"
      r"Fund & Prices & + VIX & VIX & All four & PCA & Shared & Personal & VIX", rows)
if final_vix is not None:
    # Is the order of the nine sectors the same in both periods?
    sectors = [fund for fund in NAMES if fund != "SPY"]
    correlation, p = spearmanr(table.loc[sectors, "vix"], final_vix[sectors])
    print(f"Rank correlation of the VIX gains, nine sectors: {correlation:.2f} (p = {p:.2f})")

# ---------------------------------------------------------------- the eight comparisons
LABELS = ["VIX & past prices", "VIX + bond funds & VIX", "All four series & past prices",
          "Fear and greed index & past prices", "Shared mix & same, no sentiment",
          "Personal mixes & same, no sentiment", "Personal mixes & shared mix",
          "LSTM & linear regression"]
dev = pd.concat([pd.read_csv(RESULTS / "pooled_tests.csv"),
                 pd.read_csv(RESULTS / "lstm_comparison.csv")], ignore_index=True)
final_file = RESULTS / "final_pooled_tests.csv"
final = pd.read_csv(final_file) if final_file.exists() else None


def comparison_cells(results, i):
    if results is None:
        return [TODO] * 3
    row = results.iloc[i]
    p = min(1.0, len(LABELS) * row["all funds together, p"])
    return [number(row["average gain %"]), str(int(row["funds improved"])), p_value(p)]


rows = [f"{i + 1}. {label} & " + " & ".join(comparison_cells(dev, i) + comparison_cells(final, i))
        for i, label in enumerate(LABELS)]
write("table_comparisons", "llrrrrrr",
      r" & & \multicolumn{3}{c}{2007--2018} & \multicolumn{3}{c}{2019--2025} \\" "\n"
      r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
      r"Model & Compared with & Gain & Funds & $p\times 8$ & Gain & Funds & $p\times 8$", rows)

# ---------------------------------------------------------------- up and down days
week6 = pd.read_csv(RESULTS / "week6_direction.csv")
week6 = week6.groupby(["model", "inputs"])[["accuracy %", "always up %", "AUC"]].mean()
tailored = pd.read_csv(RESULTS / "tailored_direction.csv")
tailored = tailored[["accuracy %", "always up %", "AUC"]].mean()
rules = pd.read_csv(RESULTS / "rules_direction.csv", index_col="model")
final_models, final_rules = {}, None
if (RESULTS / "final_direction.csv").exists():
    final_models = pd.read_csv(RESULTS / "final_direction.csv")
    final_models = final_models.groupby("model")[["accuracy %", "always up %"]].mean()
    final_rules = pd.read_csv(RESULTS / "final_rules_direction.csv", index_col="model")


def final_accuracy(name, is_rule=False):
    """Accuracy in the final test. '--' marks a model that is not part of it."""
    if name is None:
        return "--"
    if final_rules is None:
        return TODO
    source = final_rules if is_rule else final_models
    return number(source.loc[name, "accuracy %"])


def direction_row(label, accuracy, auc, final_text):
    difference = accuracy - always_up
    auc_text = "--" if auc is None else number(100 * auc)
    return f"{label} & {number(accuracy)} & {number(difference)} & {auc_text} & {final_text}"


always_up = tailored["always up %"]
final_up = TODO if final_rules is None else number(final_rules["always up %"].iloc[0])
rows = [f"Always ``up'' (baseline) & {number(always_up)} & 0.0 & 50.0 & {final_up}", r"\midrule"]
for model, label in {"logistic": "Logistic regression", "tree": "Decision tree",
                     "bagging": "Bagged trees"}.items():
    # The trees score almost the same with the three sets of inputs, so only one is shown
    for inputs in ["past prices", "+ VIX", "+ all sentiment"] if model == "logistic" else ["+ VIX"]:
        scores = week6.loc[(model, inputs)]
        name = f"logistic, {inputs}" if model == "logistic" else None
        rows.append(direction_row(f"{label}, {inputs}", scores["accuracy %"], scores["AUC"],
                                  final_accuracy(name)))
rows.append(direction_row("Mix chosen for each fund", tailored["accuracy %"], tailored["AUC"],
                          final_accuracy("tailored mix")))
rows.append(r"\midrule")
for name, label, final_name in [
        ("rule chosen each year", "Rule chosen each year", None),
        ("careful, 200-day average", "200-day average and volatility rule",
         "careful, 200-day average"),
        ("decision tree", "Decision tree on the rules' signals", "decision tree")]:
    rows.append(direction_row(label, rules.loc[name, "accuracy %"], None,
                              final_accuracy(final_name, is_rule=True)))
write("table_direction", "lrrrr",
      r" & \multicolumn{3}{c}{2007--2018} & 2019--2025 \\" "\n"
      r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}" "\n"
      r"Method & Accuracy & Minus ``up'' & AUC & Accuracy", rows)


# ---------------------------------------------------------------- backtest
def backtest_table(file_name, table_name):
    backtest = pd.read_csv(RESULTS / file_name)
    per_fund = backtest.pivot(index="fund", columns="strategy", values="return / volatility")
    averages = backtest.groupby("strategy", sort=False)[
        ["return % per year", "volatility % per year", "return / volatility",
         "largest loss from a peak %"]].mean()
    rows = []
    for strategy, scores in averages.iterrows():
        if strategy == "Buy and hold":
            better = "--"
        else:
            better = str(int((per_fund[strategy] > per_fund["Buy and hold"]).sum()))
        rows.append(f"{strategy} & {number(scores.iloc[0])} & {number(scores.iloc[1])} & "
                    f"{number(scores.iloc[2], 2)} & {better} & {number(scores.iloc[3])}")
    write(table_name, "lrrrrr",
          r"Strategy & Return & Volatility & Ratio & Funds & Largest loss", rows)


backtest_table("backtest.csv", "table_backtest")
if (RESULTS / "final_backtest.csv").exists():
    backtest_table("final_backtest.csv", "table_backtest_final")
