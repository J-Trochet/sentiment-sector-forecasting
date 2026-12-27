"""Draw the two figures of the paper from the saved data and results.

Usage: python paper_figures.py [results folder] [output folder]
Only the years up to 2018 are used. No model is estimated here.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler

from helpers import RESULTS as DEFAULT_RESULTS
from helpers import ROOT, development_data

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULTS
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

WIDTH = 5.1  # inches: the width of the text, so that LaTeX does not rescale the figure
NAVY, ORANGE, GREY, LIGHT = "#1f3b63", "#d9772b", "#555555", "#dddddd"
GROUP_COLORS = {"sensitive": NAVY, "middle": "#6f93bf", "less sensitive": ORANGE}

plt.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.titlesize": 9.5, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6})

NAMES = {"SPY": "S&P 500", "XLB": "Materials", "XLE": "Energy", "XLF": "Financials",
         "XLI": "Industrials", "XLK": "Technology", "XLP": "Consumer staples",
         "XLU": "Utilities", "XLV": "Health care", "XLY": "Consumer discret."}


# ---------------------------------------------------------------- the VIX and past volatility
data = development_data("credit spread")  # this version starts in 1999
spy = data[data["fund"] == "SPY"].set_index("date")
past = 100 * np.sqrt(252 * np.exp(spy["own_vol_month"]))  # daily variance to % per year

volatility_figure, ax = plt.subplots(figsize=(WIDTH, 2.15), layout="constrained")
ax.axvspan(pd.Timestamp("2007-01-01"), spy.index.max(), color="#f1f3f6", linewidth=0, zorder=0)
ax.text(pd.Timestamp("2018-10-01"), 91, "years forecast in development", ha="right", va="top",
        fontsize=8.5, color=GREY)
ax.plot(past.index, past, color=ORANGE, linewidth=0.8, label="SPY: volatility over the past month")
ax.plot(spy.index, spy["vix"], color=NAVY, linewidth=0.8,
        label="VIX: volatility expected by options")
ax.set_ylabel("% per year")
ax.set_ylim(0, 95)
ax.set_xlim(spy.index.min(), spy.index.max())
ax.grid(axis="y", color=LIGHT, linewidth=0.5, zorder=1)
volatility_figure.legend(frameon=False, loc="outside upper center", ncols=2, handlelength=1.5)
volatility_figure.savefig(OUT / "paper_fig1_volatility.pdf")
plt.close(volatility_figure)


# ---------------------------------------------------------------- the sectors
gains = pd.read_csv(RESULTS / "week4_gains.csv")
gains = gains[(gains["model"] == "linear") & (gains["added"] == "+ VIX")]
gains = gains.set_index("fund")["gain %"].sort_values()
groups = pd.read_csv(RESULTS / "week12_sector_groups.csv", index_col="fund")

# Name the three groups by their average gain, from the highest to the lowest
order = gains.groupby(groups["group"]).mean().sort_values(ascending=False).index
group_name = groups["group"].map(dict(zip(order, GROUP_COLORS)))
color = group_name.map(GROUP_COLORS)

sector_figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained",
                                  width_ratios=[1.25, 1])
bars = left.barh([NAMES[fund] for fund in gains.index], gains, height=0.68,
                 color=[color.get(fund, "#9a9a9a") for fund in gains.index])
left.bar_label(bars, fmt="%.1f", padding=2, fontsize=8.5)
left.set_title("(a) Gain from the VIX")
left.set_xlabel("% of squared error removed")
left.set_xlim(0, 14)
left.tick_params(axis="y", length=0)

# The same tree as in notebook 06
values = StandardScaler().fit_transform(groups[["VIX, calm", "VIX, stressed", "VIX_weight"]])
tree = linkage(values, method="complete")
cut = (tree[-3, 2] + tree[-2, 2]) / 2
members = {i: [i] for i in range(len(groups))}  # the sectors below each join
for step, (first, second) in enumerate(tree[:, :2].astype(int)):
    members[len(groups) + step] = members[first] + members[second]


def link_color(join):
    names = {group_name.iloc[i] for i in members[join]}
    return GROUP_COLORS[names.pop()] if len(names) == 1 else GREY


dendrogram(tree, orientation="left", labels=[NAMES[fund] for fund in groups.index], ax=right,
           link_color_func=link_color, leaf_font_size=8.5)
right.invert_yaxis()  # same order as in panel (a), most sensitive at the top
for line in right.collections:
    line.set_linewidth(1.2)
right.axvline(cut, color=GREY, linestyle=(0, (4, 3)), linewidth=0.8)
right.set_title("(b) Sectors that react alike")
right.set_xlabel("distance between groups")
right.spines["left"].set_visible(False)
right.tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
sector_figure.legend(handles, [f"{name} group" for name in GROUP_COLORS], frameon=False, ncols=3,
           loc="outside lower center", handlelength=1, handleheight=0.8)
sector_figure.savefig(OUT / "paper_fig2_sectors.pdf")
plt.close(sector_figure)
