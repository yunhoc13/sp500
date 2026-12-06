# Learning Fair Valuation Multiples: Can Machine Learning Find Undervalued S&P 500 Stocks?

**Team:** Yunho Choi, Yeongchan Jang · Boston University, DS 340 (Fall 2026)

We train machine learning models (linear regression to a PyTorch MLP) to learn the "fair"
EV/EBITDA multiple of S&P 500 companies from their fundamentals, flag stocks that trade
well below that fair value as undervalued, and backtest whether those stocks beat the
S&P 500 (SPY) over the next 12 months, compared with simple rules that use no model.

**Main findings.** Flexible models fit the multiple best (test R² about 0.25 against 0.14
for Ridge) but give the weakest signal (cheapest-minus-most-expensive spread about 4% per
year against 10% for simply buying the lowest multiples). The value premium itself comes
almost entirely from portfolios formed in April 2020. Analyses in steps 12 to 17 show why:
the target already contains the mispricing, so an accurate model (especially through
volatility and beta) learns part of it as fair value.

---

## Quick start: reproduce the paper's results (about 1 minute)

The processed data and the model scores are committed, so the paper's backtest tables and
figures can be rebuilt without downloading anything or retraining a model.

```bash
git clone https://github.com/yunhoc13/sp500.git
cd sp500
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # Python 3.10 or newer

python src/10_backtest.py          # Table 3 inputs, Figure 1 (results/backtest_*.csv)
python src/14_backtest_variants.py # sector-neutral / momentum / combo, Figure 3
python src/18_paper_figures.py     # Table 3, Figure 2
```

Each script prints a short summary and writes to `results/` and `figures/`. Running them
again gives the same numbers as the committed files.

## Full pipeline

Steps 07 to 17 retrain the models from `data/panel.csv`. They overwrite the committed
results with the same values (fixed seeds, same folds). Times are for a laptop CPU.

| Step | Script | What it does | Time | Paper |
|---|---|---|---|---|
| 01-05 | `01_membership.py` ... `05_build_panel.py` | Build the panel from SEC and Yahoo data (see "Rebuilding the data") | ~30 min, needs internet | Data section |
| 06 | `06_demo_data.py 2026` | Data for the April 2026 demo | ~5 min, needs internet | Results (SHAP) |
| 07 | `07_linear_models.py` | Linear, Ridge, Lasso: tune on 2011-2017, score all years | < 1 min | Tables 1, 2 |
| 08 | `08_tree_models.py` | Random Forest and XGBoost | ~10-20 min | Tables 1, 2 |
| 09 | `09_shap.py rf 2024` | SHAP for the final model, 2024 Top 10 | ~5 min | Figure 5, Table 6 |
| 10 | `10_backtest.py` | Quintile and decile backtest vs SPY and baselines | 3 s | Table 3, Figure 1 |
| 11 | `11_mlp.py` (`--nopx` for the price-free version) | PyTorch MLP | ~5-10 min | Tables 1, 2 |
| 12 | `12_price_free.py` | Feature sets base / revsize / novol / nopx | ~30-60 min | Table 4 |
| 13 | `13_fit_signal.py` | Fit-versus-signal curve | ~20-40 min | Figure 4 |
| 14 | `14_backtest_variants.py` | Score variants and portfolio performance | 2 s | Figure 3 |
| 15 | `15_smoothed_target.py --mlp` | Smoothed-target analysis | ~10 min | Results text |
| 16 | `16_demo_top20.py` | Final model's Top 20 on April 1, 2026, with SHAP | ~2 min | Results text |
| 17 | `17_feature_groups.py` | Remove one feature group at a time | ~10-20 min | Table 5 |
| 18 | `18_paper_figures.py` | Table 3 and the yearly spread figure | 1 s | Table 3, Figure 2 |

Run order for a full retrain: 07, 08, 11, 11 `--nopx`, 12, then 10 (backtest needs all
scores), then 09, 13 to 18. Shared code: `preprocess.py` (features, winsorizing, scaling,
year-demeaned target), `splits.py` (company folds and the four training schemes),
`scoring.py` (out-of-fold scoring and R²), `models.py`, `mlp.py`.

## Repository layout

```
src/        all code (numbered steps + shared modules)
data/       panel.csv (main dataset), scores*.csv (mispricing scores of every model),
            folds.csv, membership.csv, momentum.csv, panel_2026.csv, data reports
results/    every table behind the paper (CSV), tuning grids, best_params*.json
figures/    every figure in the paper (PNG)
```

`data/raw/` (SEC filings and Yahoo prices, about 400 MB) is not in the repository; it is
only needed to rebuild the panel (steps 01-06).

## Main dataset: `data/panel.csv`

One row = one company on one formation date (April 1 of `year`), using only
information that was public on that date. 3,488 rows, 395 companies, 153 (2011) to 300
(2025) per year.

| Column | Meaning |
|---|---|
| `year, ticker, cik, sector, sic` | identifiers; sector is derived from the SEC SIC code |
| `period_end, available_date` | fiscal year used, and when that 10-K became public (< April 1) |
| `price, mcap, ev, ebitda, revenue, net_income, pe, debt, cash` | inputs to the target and checks. **Never used as features** in the base models (they reveal y) |
| `shares_fixed` | share count replaced by net income / EPS because the filed value had the wrong scale (2.4%) |
| `op_income_fixed` | operating income taken as pre-tax income + interest (tag missing or mis-tagged) (18%) |
| `hold_truncated` | stopped trading during the holding year (0 rows, see limitations) |
| `pe_low` | P/E below 3. Flagged, not dropped: all 12 cases were checked and are real (2020 crash, one-off gains). See `data/review_low_pe.csv` |
| `log_mcap, rev_growth, eps_growth, op_margin, roe, debt_to_equity, volatility, beta` | **features X** (plus sector one-hots) |
| `log_ev_ebitda` | **target y** |
| `fwd_ret_12m, fwd_excess_ret_12m` | next-12-month return, and minus SPY. **Evaluation only, never a feature** |

How rows were filtered (per year in `data/data_report.txt`; rows removed by the quality
checks are listed with the reason in `data/dropped_rows.csv`):

| Step | Rows |
|---|---|
| S&P 500 member-years, April 1 2011-2025 | 7,534 |
| matched to an SEC company ID (CIK) | 6,226 |
| one share class per company | 6,189 |
| excluding financials (SIC 6000-6799) | 4,983 |
| 10-K filed before April 1 | 4,787 |
| price available on the formation date | 4,732 |
| positive EBITDA and EV | 4,537 |
| debt data available | 4,098 |
| plausible market cap ($1B-$5T) | 4,096 |
| debt not negative, interest < 20% of debt | 4,030 |
| EBITDA at least 2% of revenue | 3,877 |
| all features present (**panel.csv**) | **3,488** |

## Design choices

- **Point in time.** Portfolios are formed every April 1, 2011-2025. Most S&P 500
  companies have a December fiscal year and file their 10-K within 60 days, so by April 1
  every company is compared on equally recent, already-public information. Each value is
  taken as first reported, not as later restated.
- **Out-of-fold scoring.** Companies (CIK) are split into 5 fixed folds; a company is
  always scored by a model that saw none of its rows in any year (`data/folds.csv`).
- **Development / test split.** Hyperparameters are tuned on 2011-2017 only; 2018-2025
  is used only to report results.
- **Model selection rule (decided 2026-11-16).** The final model is the one with the
  highest development-period out-of-fold R² (Random Forest, 0.174). Backtest metrics are
  reported for every model and are not used to choose, because in 2011-2017 every model
  and baseline had a negative IC. Steps 12-17 were designed after the test results were
  seen, so they are reported as explanations and never change the final model.

## Data quality fixes

Raw XBRL filings contain errors that would otherwise look like extreme mispricing:

- **Share counts in the wrong scale** (e.g. 747 instead of 752 million): replaced by
  net income / EPS when the two disagree by more than 1.5x.
- **Mis-tagged operating income:** replaced by pre-tax income + interest when it is far off.
- **Stock splits:** 10-K share counts are restated only up to the filing date, while Yahoo
  adjusts past prices for every split up to today, so `04c_full_splits.py` downloads each
  symbol's full split history and only later splits are applied (KLAC 10:1 and CTVA 6.665x
  in 2026 had made earlier prices 10x / 6.7x too low).
- **Missing debt:** companies whose debt tags cannot be read (e.g. Ford, AES) would get
  debt = 0 and look artificially cheap; they are excluded.
- **Check:** market cap / net income matches price / EPS within 0.88-1.05 for 98% of rows.

## Data sources and limitations

| Data | Source | Notes |
|---|---|---|
| S&P 500 membership | [fja05680/sp500](https://github.com/fja05680/sp500) | Compiled from *Trading Evolved* + index changes |
| Ticker -> CIK | SEC `company_tickers.json` | Current tickers only; renamed/acquired firms drop out |
| Annual financials (10-K) | SEC companyfacts API | Each number kept as first reported |
| Industry (SIC) | SEC submissions API | Sector feature, financials exclusion |
| Daily prices, SPY | Yahoo Finance via yfinance | 199 of 793 symbols unavailable (mostly delisted) |

**Survivorship bias:** companies that were later renamed, acquired or delisted are
under-represented (no CIK match or no Yahoo prices), especially in early years. Yahoo
removes the whole price history of delisted symbols, so no stock in the panel stops
trading during its holding year, and a "-100% for delisted stocks" check is not possible.
This likely flatters cheap, distressed stocks. Other limitations: only eight test years,
sectors approximated from SIC codes, financial companies excluded.

## Rebuilding the data (optional, needs internet)

```bash
# set USER_AGENT in src/config.py to your name + email (SEC requirement)
python src/01_membership.py      # S&P 500 membership
python src/02_sec_download.py    # SEC financial facts + SIC codes (~5-10 min)
python src/03_fundamentals.py    # one row per company fiscal year
python src/04_prices.py          # daily prices (~10-15 min)
python src/04b_retry_prices.py   # retry symbols that failed
python src/04c_full_splits.py    # full split history
python src/05_build_panel.py     # -> data/panel.csv, data/data_report.txt
```

Current-year demo (April 1, 2026; forward returns unknown):

```bash
python src/06_demo_data.py 2026            # members, new companies' SEC data + prices
python src/03_fundamentals.py              # re-run: adds the new companies
python src/05_build_panel.py --demo 2026   # -> data/panel_2026.csv
python src/16_demo_top20.py                # Top 20 + SHAP -> results/top20_rf_2026.csv
```

`05_build_panel.py` without `--demo` reproduces `panel.csv` exactly, and `--demo 2025`
reproduces its 2025 rows. The Top 20 illustrates what the model looks at; it is not an
investment recommendation.

## Use of AI tools

Following the course policy, we disclose AI-generated code. The following files were
written with help from Claude (Anthropic): the data pipeline (`config.py`, `tags.py`,
`01`-`06`), the backtests (`10_backtest.py`, `14_backtest_variants.py`), the smoothed-target experiment (`15_smoothed_target.py`) and the MLP (`mlp.py`, `11_mlp.py`). The team chose the
research design, checked every step against the raw data (e.g. share counts, stock
splits, P/E consistency) and fixed the problems found. Data sources are listed above.

Data is for academic use in this course project only.
