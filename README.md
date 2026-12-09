# Can Machine Learning Find Undervalued S&P 500 Stocks?

**Yunho Choi, Yeongchan Jang** · DS 340, Boston University, Fall 2026

We train models to predict the "fair" EV/EBITDA multiple of S&P 500 companies from their
fundamentals, call a stock undervalued when it trades well below that prediction, and test
whether undervalued stocks beat the S&P 500 (SPY) over the next 12 months.

## Key findings

- **Better fit, weaker signal.** Random Forest, XGBoost and the MLP predict multiples best
  (test R² ≈ 0.25 vs 0.14 for Ridge), but their undervalued picks do worst
  (spread ≈ 4% per year vs 10% for simply buying the lowest multiples).
- **Why:** the target is the market's own price, so an accurate model also learns the
  market's mispricing as "fair". Removing volatility and beta brings the signal back, but mostly in 2020.
- **Fragile result:** almost all of the outperformance comes from one year, 2020.

## Quick start

```bash
git clone https://github.com/yunhoc13/sp500.git && cd sp500
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/10_backtest.py           # main backtest
python src/14_backtest_variants.py  # variants + portfolio performance
python src/18_paper_figures.py      # Table 3 and the yearly spread figure
```

These use the processed data in `data/` and finish in about a minute.
Outputs go to `results/` (tables) and `figures/` (plots).

## Pipeline

| Step | Scripts | What it does |
|---|---|---|
| Data | `01`–`06` | Build the point-in-time panel from SEC filings and Yahoo prices (needs internet) |
| Models | `07`, `08`, `11` | Linear/Ridge/Lasso, Random Forest/XGBoost, PyTorch MLP |
| Backtest | `10`, `14` | Undervalued vs overvalued stocks, compared with SPY and simple rules |
| Analysis | `09`, `12`, `13`, `15`, `17` | SHAP, price-free features, fit vs signal, smoothed target, feature groups |
| Paper / demo | `16`, `18` | April 2026 Top 20, paper figures and tables |

Shared code: `preprocess.py`, `splits.py`, `scoring.py`, `models.py`, `mlp.py`.
Steps 07–17 retrain models and take a few minutes to an hour each.

## Data

- **Panel:** `data/panel.csv`, 3,488 company-years (2011–2025), formed every April 1 using
  only 10-Ks filed before that date.
- **Sources:** S&P 500 membership ([fja05680/sp500](https://github.com/fja05680/sp500)),
  SEC companyfacts API (10-K financials), Yahoo Finance via yfinance (prices).
- **Limitations:** delisted companies are under-represented (survivorship bias), only
  eight test years (2018–2025), financial companies excluded.

To rebuild the data, set `USER_AGENT` in `src/config.py` and run `01` to `05` in order
(about 30 minutes).

## Use of AI tools

Following the course policy, we disclose AI-generated code. The following files were
written with help from Claude (Anthropic):

- **Data pipeline:** `config.py`, `tags.py`, `01`–`06`
- **Modeling:** shared code (`preprocess.py`, `splits.py`, `scoring.py`, `models.py`),
  the linear and tree models (`07_linear_models.py`, `08_tree_models.py`), SHAP
  (`09_shap.py`), the price-free feature, fit-vs-signal and feature-group experiments
  (`12_price_free.py`, `13_fit_signal.py`, `17_feature_groups.py`) and the April 2026
  demo (`16_demo_top20.py`)
- **MLP:** `mlp.py`, `11_mlp.py`
- **Backtests and analysis:** `10_backtest.py`, `14_backtest_variants.py`,
  `15_smoothed_target.py`

The team chose the research design and the experiments, checked every step against the
raw data (e.g. share counts, stock splits, P/E consistency), reviewed the results and
fixed the problems found. "The research questions and experimental plan come from our proposal, 
and we made the final decisions on which analyses to run, how to interpret them and what to conclude."
Data sources are listed above.

Data is for academic use in this course project only.
