"""Run the study with python -m src.report from the repository root."""

import pandas as pd

from .backtest import BASE_BPS, COSTS, compute_metrics, run_backtest, schedule
from .data_loader import ROOT, load_data
from .features import HOLD, build_panel
from .models import LEARNED, SCORES, fit_predict, ic_summary

RESULTS = ROOT / "results"
COLORS = ["#175890", "#00816a", "#bc452e", "#785696", "#b87807", "#475260"]


def evaluate(predictions, bars):
    prices = pd.DataFrame({t: df.Close for t, df in bars.items()})
    books, sensitivity = {}, []
    for name in SCORES:
        weights, end = schedule(predictions, name, prices.index)
        for cost in COSTS:
            book = run_backtest(prices, weights, end, cost)
            sensitivity.append({"Model": name, "bps": cost, **compute_metrics(book)})
            if cost == BASE_BPS:
                books[name] = book
    # Passive, frictionless total-return reference over exactly the same closes.
    spy_target = pd.DataFrame({"SPY": [1.0]}, index=weights.index[:1])
    books["SPY"] = run_backtest(prices, spy_target, end, bps=0)
    metrics = pd.DataFrame({name: compute_metrics(b) for name, b in books.items()}).T
    summary = metrics.join(ic_summary(predictions))
    annual = pd.DataFrame({
        name: (1 + b.Return.iloc[1:]).groupby(b.index[1:].year).prod() - 1
        for name, b in books.items()
    })
    annual.index.name = "Year"
    return summary, pd.DataFrame(sensitivity), annual, books


def phase_returns(predictions, bars):
    """Repeat the same five-session rule at every possible starting offset."""
    prices = pd.DataFrame({t: df.Close for t, df in bars.items()})
    rows = []
    for offset, date in enumerate(sorted(predictions.Date.unique())[:HOLD]):
        subset = predictions.loc[predictions.Date >= date]
        row = {"Offset": offset}
        for name in SCORES:
            weights, end = schedule(subset, name, prices.index)
            book = run_backtest(prices, weights, end)
            row[name] = compute_metrics(book)["CAGR"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("Offset")


def plot_equity(books):
    import matplotlib.pyplot as plt

    from matplotlib.ticker import FuncFormatter, NullFormatter

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    for (name, book), color in zip(books.items(), COLORS):
        style = "-" if name in LEARNED else "--"
        for ax, field in zip(axes, ["NAV", "Drawdown"]):
            y = book[field] if field == "NAV" else book[field] * 100
            ax.plot(book.index, y, label=name, color=color, lw=1.25, ls=style)
    axes[0].set_yscale("log")
    axes[0].set_yticks([0.5, 0.75, 1, 1.5, 2, 3, 4, 5])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Value of $1 (log scale)")
    axes[0].axhline(1, lw=0.7, color="#555555")
    axes[0].set_title(f"Five-session portfolios at {BASE_BPS} bp per side and passive SPY", loc="left")
    axes[0].legend(ncols=3, fontsize=8, frameon=False, loc="upper left")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Trading date")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    return fig


def plot_costs(sensitivity):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    for (name, group), color in zip(sensitivity.groupby("Model", sort=False), COLORS):
        ax.plot(group.bps, group.CAGR * 100, marker="o", ms=4, color=color,
                label=name, ls="-" if name in LEARNED else "--")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set(xticks=COSTS, xlabel="One-way cost (basis points)", ylabel="Annualized return (%)")
    ax.set_title("Trading costs and compounded performance", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    return fig


def results_table(summary):
    formats = {"IC": ".4f", "Rank IC": ".4f", "ICIR": ".3f", "CAGR": ".2%",
               "Vol": ".2%", "Sharpe": ".2f", "Max DD": ".2%", "Traded/yr": ".1f"}
    lines = ["| Model | " + " | ".join(formats) + " |", "|---|" + "---:|" * len(formats)]
    for name, row in summary.iterrows():
        cells = [format(row[k], fmt) if pd.notna(row[k]) else "—" for k, fmt in formats.items()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    import matplotlib.pyplot as plt

    bars = load_data()
    predictions, folds = fit_predict(build_panel(bars))
    summary, costs, annual, books = evaluate(predictions, bars)
    phases = phase_returns(predictions, bars)
    RESULTS.mkdir(exist_ok=True)
    phases.to_csv(RESULTS / "offsets.csv")
    summary.to_csv(RESULTS / "summary.csv", index_label="Model")
    folds.to_csv(RESULTS / "folds.csv", index=False)
    costs.to_csv(RESULTS / "costs.csv", index=False)
    annual.to_csv(RESULTS / "annual.csv")
    plot_equity(books).savefig(ROOT / "equity_curve.png", dpi=150)
    plot_costs(costs).savefig(RESULTS / "costs.png", dpi=150)
    plt.close("all")
    print(results_table(summary))
    print("Trading window:", books["SPY"].index[[0, -1]].date)


if __name__ == "__main__":
    main()
