# Does market sentiment help forecast risk, and which US sectors are most sensitive to it?

Semester project for Advanced Data Analytics, HEC Lausanne, autumn 2026, by Jean Trochet.

The project tests whether sentiment indicators improve next-day forecasts of **volatility** and of **up or down moves**, beyond what past prices already say. It covers the S&P 500 (SPY fund) and the nine original US sector ETFs, from 1999 to 2025. The VIX measures expected volatility as well as fear, and is used here to approximate market sentiment.

## Install

Python 3.11 was used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run, in this order

Open the notebooks in `code/` and run each from top to bottom. Each one covers one stage or one topic.

| Notebook | What it does | Time |
| --- | --- | --- |
| `01_get_data.ipynb` | Downloads the raw data (needs internet) | under 1 min |
| `02_clean.ipynb` | Cleans and merges it, applies publication delays, builds the targets | under 1 min |
| `03_regression.ipynb` | Volatility forecasts with linear and ridge regression | 1 min |
| `04_classification.ipynb` | Up and down days with logistic regression, trees and bagging | 1 min |
| `05_pca.ipynb` | One sentiment index | under 1 min |
| `06_clustering.ipynb` | Calm and stressed markets, groups of sectors | under 1 min |
| `07_volatility_mixes.ipynb` | Mixes of indicators for each fund, fear and greed style index | 2 min |
| `08_direction_rules.ipynb` | Mixes and trading rules for up and down days | 1 min |
| `09_side_checks.ipynb` | Publication delays, choice of credit measure, oil and energy | 1 min |
| `10_backtest.ipynb` | A small backtest with transaction costs | under 1 min |
| `11_lstm.ipynb` | An LSTM neural network for volatility | 20 min |
| `12_final_test.ipynb` | The final test on 2019 to 2025 | 13 min |
| `13_figures.ipynb` | Figures and tables of the paper | under 1 min |

To run them all in one go, from the main folder: `bash run_all.sh`. To leave out the two slow notebooks that train the LSTM (11 and 12) and use their saved results: `bash run_all.sh quick`. The final test was run once, on 27 December 2026. With `RUN_FINAL_TEST = False`, its notebook only rehearses on 2013 to 2018 and saves nothing.

Functions used in more than one place are in five modules: `helpers.py` (data, year-by-year forecasts, scores and tests), `mixes.py` (mixes of indicators), `rules.py` (trading rules), `backtest.py` (backtest) and `lstm.py` (LSTM). `paper_figures.py` and `paper_tables.py` make the figures and tables of the paper and are run by `13_figures.ipynb`.

Times were measured on a laptop with an Apple M2 and 8 GB of memory. No GPU is needed.

The main models use bond fund prices (LQD against IEF) as the credit measure. A first version used the Baa credit spread. To reproduce it, change `CREDIT_MEASURE` to `"credit spread"` at the top of `helpers.py` and run notebooks 03 to 08 again. The results are saved in `data/results/credit_spread_version/`. Change it back afterwards.

## Data

The raw data is **not** included, because its licences do not clearly allow sharing it. `01_get_data.ipynb` downloads it into `data/raw/`. The files used for the paper were downloaded between 24 and 27 December 2026. The notebooks also save the download dates in `data/sources.csv` and the row count after each cleaning step in `data/cleaning_log.csv`.

| Data | Source | Licence |
| --- | --- | --- |
| Daily prices of SPY, nine sector ETFs, four bond funds (VUSTX, LQD, IEF, HYG) and oil futures (CL=F) | Yahoo Finance, through `yfinance` | Personal use only |
| VIX (`VIXCLS`) | [FRED](https://fred.stlouisfed.org/series/VIXCLS) | Copyright Cboe |
| Baa corporate yield minus 10-year Treasury (`BAA10Y`) | [FRED](https://fred.stlouisfed.org/series/BAA10Y) | Moody's consent needed to share |
| Economic policy uncertainty (`USEPUINDXD`) | [FRED](https://fred.stlouisfed.org/series/USEPUINDXD) | Unclear, treated as not shareable |
| Daily News Sentiment Index | [San Francisco Fed](https://www.frbsf.org/research-and-insights/data-and-indicators/daily-news-sentiment-index/) | No terms stated, treated as not shareable |

The sources can revise their history, so a new download may change the results slightly. In a test on 27 December 2026 with a fresh download, prices differed by less than 0.001%. The mixes fixed for the final test stayed the same. Volatility gains moved by about 0.002 percentage points at most. Direction is more sensitive: accuracies of single funds moved by up to 0.4 points, and the rule fixed for XLY changed because two rules are almost tied. That rule is only listed for information.

## Folders

* `presentation.mp4`: the video presentation of the project
* `code/`: the notebooks and modules
* `data/` and `figures/`: filled by the notebooks. Only the saved results of notebooks 11 and 12 are in the repository.

## AI Tools Declaration

This project involved the use of artificial intelligence tools. The only tool used was Claude (Anthropic), for the following purposes:

- **Code development:** writing, debugging and optimising the Python code for data download, cleaning, exploration and model development.
- **Data analysis:** guidance on exploratory analysis, the construction of indicators, model selection and the interpretation of results.
- **Methodology design:** consultation on suitable statistical and machine learning methods for financial time series.
- **Paper writing:** help with the structure, the description of the methods and results, and academic wording.
- **Troubleshooting:** diagnosing and solving technical problems when running the notebooks.

The final choice of methods, the interpretation of the results and the conclusions are the author's own. The author has reviewed the work and takes full responsibility for its content.

The code follows the pattern of these course demonstrations: `k-fold_cross_validation.py` and `ridge_regression.py` (notebook 03), `majority.py` and `bagging.py` (notebook 04), `k_means_car.py` and `HAC_example.py` (notebook 06), and `05_RNN_intro` (notebook 11).
