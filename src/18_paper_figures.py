"""Step 18: extra figure and table for the paper, built from saved backtest results.

Reads only files written by 10_backtest.py (no models are refit):
    results/backtest_yearly_g5.csv   spread per model, scheme and year
    results/backtest_summary.csv     test and dev averages
    results/backtest_leave_one_year_out.csv
    results/fit_metrics.csv          within-year R^2

Writes:
    figures/yearly_spread.png        spread by formation year, 2011-2025
                                     (shows that the test result depends on 2020)
    figures/figure1_combined.png     paper Figure 1: (a) return by quintile, test period,
                                     next to (b) the yearly spread
    results/table3_backtest.csv      Table 3 of the paper (main quintile backtest)

    python src/18_paper_figures.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

# methods in the paper's Table 3, in display order
TABLE_ROWS = [("cheap", "baseline", "Cheap (no model)"),
              ("sector_cheap", "baseline", "Sector-cheap (no model)"),
              ("ridge", "oof", "Ridge"),
              ("rf", "oof", "Random Forest"),
              ("xgb", "oof", "XGBoost"),
              ("mlp", "oof", "MLP")]
# methods drawn in the yearly figure (fewer, so the bars stay readable)
FIG_ROWS = [("cheap", "baseline", "Cheap (no model)", "#257de0"),
            ("ridge", "oof", "Ridge", "#f47230"),
            ("rf", "oof", "Random Forest", "#00b894")]


def pct(x, sign=False):
    return f"{x * 100:+.1f}%" if sign else f"{x * 100:.1f}%"


def table3():
    s = pd.read_csv(RESULTS / "backtest_summary.csv")
    s = s[s["groups"] == 5].set_index(["model", "scheme", "period"])
    loo = pd.read_csv(RESULTS / "backtest_leave_one_year_out.csv").set_index(["model", "scheme"])
    fm = pd.read_csv(RESULTS / "fit_metrics.csv")
    r2 = fm[(fm["scheme"] == "oof") & (fm["year"] >= 2018)].groupby("model")["r2"].mean()

    rows = []
    for model, scheme, name in TABLE_ROWS:
        t, d = s.loc[(model, scheme, "test")], s.loc[(model, scheme, "dev")]
        rows.append({
            "Method": name,
            "Test R²": f"{r2[model]:.3f}" if scheme != "baseline" else "–",
            "Spread": pct(t["spread_avg"]),
            "t-stat": f"{t['spread_t']:.2f}",
            "IC": f"{t['ic_avg']:.3f}",
            "Spread without 2020": pct(loo.loc[(model, scheme), "without 2020"], sign=True),
            "Dev spread": pct(d["spread_avg"], sign=True),
        })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "table3_backtest.csv", index=False)
    return out


GROUP_ROWS = [("cheap", "baseline", "Cheap (no model)", "#257de0"),
              ("ridge", "oof", "Ridge", "#f47230"),
              ("rf", "oof", "Random Forest", "#00b894"),
              ("xgb", "oof", "XGBoost", "#f2a600"),
              ("mlp", "oof", "MLP", "#ee7fac"),
              ("sector_cheap", "baseline", "Sector-cheap (no model)", "#008a17")]


def style(ax):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axhline(0, color="#888888", linewidth=0.8, zorder=1)


def group_panel(ax):
    g = pd.read_csv(RESULTS / "backtest_group_returns.csv").set_index(["model", "scheme"])
    groups = ["1", "2", "3", "4", "5"]
    x = np.arange(len(groups))
    width = 0.8 / len(GROUP_ROWS)
    for i, (model, scheme, name, color) in enumerate(GROUP_ROWS):
        v = g.loc[(model, scheme), groups].astype(float) * 100
        ax.bar(x + (i - (len(GROUP_ROWS) - 1) / 2) * width, v, width * 0.9,
               color=color, label=name, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["1\ncheapest", "2", "3", "4", "5\nmost expensive"], fontsize=8)
    ax.set_xlabel("Valuation quintile")
    ax.set_ylabel("Avg 12-month return vs SPY (%)")
    ax.set_title("(a) Return by quintile, test 2018–2025", fontsize=10, loc="left")
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper right")


def yearly_panel(ax, legend_anchor=(0.0, 0.84)):
    y = pd.read_csv(RESULTS / "backtest_yearly_g5.csv")
    years = sorted(y["year"].unique())
    x = np.arange(len(years))
    width = 0.27
    ax.axvspan(-0.5, years.index(2018) - 0.5, color="#f2f2f2", zorder=0)
    ax.text(years.index(2014), 0.92, "development 2011–2017", ha="center",
            va="top", fontsize=9, color="#555555", transform=ax.get_xaxis_transform())
    ax.text(years.index(2021) + 0.5, 0.92, "test 2018–2025", ha="center",
            va="top", fontsize=9, color="#555555", transform=ax.get_xaxis_transform())

    for i, (model, scheme, name, color) in enumerate(FIG_ROWS):
        v = (y[(y["model"] == model) & (y["scheme"] == scheme)]
             .set_index("year").reindex(years)["spread"] * 100)
        ax.bar(x + (i - 1) * width, v, width * 0.92, color=color, label=name, zorder=2)
        if model == "cheap":          # label the outlier year directly
            k = years.index(2020)
            ax.annotate(f"{v.iloc[k]:+.0f}%", (x[k] + (i - 1) * width, v.iloc[k]),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([str(v)[2:] if i else str(v) for i, v in enumerate(years)], fontsize=8)
    ax.set_xlabel("Formation year (held from April 1 for 12 months)")
    ax.set_ylabel("Spread: cheapest − most expensive (%)")
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=legend_anchor)


def yearly_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    yearly_panel(ax)
    ax.set_title("Yearly spread by formation year")
    fig.tight_layout()
    fig.savefig(FIGURES / "yearly_spread.png", dpi=200)

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    group_panel(a)
    yearly_panel(b)
    b.set_title("(b) Spread by formation year, 2011–2025", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "figure1_combined.png", dpi=200)


def main():
    t = table3()
    yearly_figure()
    pd.set_option("display.width", 160)
    print("Table 3 (results/table3_backtest.csv):")
    print(t.to_string(index=False))
    print("\nSaved figures/yearly_spread.png and figures/figure1_combined.png")


if __name__ == "__main__":
    main()
