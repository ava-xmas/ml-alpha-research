# Can four price and volume features rank US stocks five days ahead?

I compared linear regression, Random Forest and XGBoost on the same 19-stock universe. The question was whether a better fit to past returns would translate into better stock selection after trading costs.

**Linear regression had the strongest out-of-sample result.** Its five-session long–short portfolio compounded at **5.47% annually** after a one-way cost of 5 basis points. Its mean daily information coefficient (IC) was 0.0218, with a 95% interval of **[−0.0046, 0.0483]**. The data leave substantial uncertainty about whether the ranking signal persists.

## Out-of-sample results

Ten annual refits produced 46,894 predictions per model across 2,508 signal dates. The portfolio traded 502 consecutive five-session periods from **January 5, 2016 to December 29, 2025**. The first and last calendar years are partial.

| Model | IC | Rank IC | ICIR | CAGR | Vol | Sharpe | Max DD | Traded/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression | 0.0218 | 0.0189 | 0.061 | 5.47% | 12.05% | 0.50 | -24.12% | 43.9 |
| Random Forest | 0.0044 | 0.0084 | 0.012 | 0.62% | 10.74% | 0.11 | -23.55% | 41.7 |
| XGBoost | 0.0074 | 0.0078 | 0.021 | -0.49% | 10.42% | 0.01 | -21.55% | 58.4 |
| Momentum | 0.0013 | 0.0025 | 0.004 | -0.34% | 12.94% | 0.04 | -30.66% | 37.7 |
| Reversal | 0.0013 | -0.0026 | 0.004 | -4.43% | 12.83% | -0.29 | -48.31% | 44.9 |
| SPY | — | — | — | 15.02% | 18.02% | 0.87 | -33.72% | 0.2 |

IC columns use all daily forecasts. Portfolio metrics use realized daily changes in marked wealth. Volatility and Sharpe are annualized. Traded/yr is total absolute buys and sells divided by pre-trade capital, summed and annualized. SPY is a frictionless buy-and-hold reference with market exposure. Momentum and reversal use the same long–short rules as the fitted models.

![Daily portfolio values and drawdowns on matched trading dates](equity_curve.png)

### What changed my interpretation

- **Fit versus generalization.** XGBoost averaged 0.1343 training IC and 0.0073 test IC across annual folds. Linear regression averaged 0.0314 and 0.0217. The more flexible models lost most of their apparent advantage on unseen dates. All three mean IC intervals include zero.
- **Market periods.** The linear portfolio returned +30.07% in 2020 and −17.30% in 2022. All three models had negative test IC in 2022 and 2025. The linear portfolio still gained 3.04% in 2025. Daily ranking quality and returns from trading the extreme ranks every fifth session can differ.
- **Rebalance timing.** The main rule starts with the first eligible signal. Starting one to four sessions later produced linear CAGRs of 2.39%, 3.89%, 1.18% and 3.81%. The first schedule happened to do best. Each offset uses complete holds, so endpoints vary slightly. The five paths share much of their history.
- **Costs.** Before fees the linear portfolio compounded at 7.81% and XGBoost at 2.46%. XGBoost traded about 58 times capital per year. At 5 bp its CAGR fell below zero. At 20 bp every long–short strategy lost money.

![Annualized portfolio returns across one-way trading cost assumptions](results/costs.png)

Explore the generated tables for [forecast intervals and returns](results/summary.csv), [fold diagnostics](results/folds.csv), [calendar returns](results/annual.csv), [costs](results/costs.csv) and [rebalance offsets](results/offsets.csv). CSV returns are decimals. Fold averages above give each year equal weight, whereas the main IC table gives each date equal weight.

## Data and trading clock

The input is cached daily Yahoo Finance data from `yfinance`. I use adjusted closes and volume for 2010–2025, the complete calendar years in the snapshot. SPY defines 4,024 trading sessions. The loader rejects duplicate dates, unexpected gaps and invalid prices. The stock list is fixed retrospectively.

| Group | Stocks |
|---|---|
| Technology | AAPL, MSFT, GOOGL, META, NVDA |
| Finance | JPM, GS, BAC, WFC |
| Consumer | AMZN, WMT, COST, TGT |
| Healthcare | JNJ, PFE, UNH, MRNA |
| Energy | XOM, CVX |

META starts in May 2012 and MRNA in December 2018. Stocks become eligible after 20 trailing returns. Neither SPY nor QQQ enters the training or ranking universe.

At the close of session $t$, I observe adjusted price $P_t$, volume $V_t$ and simple return $r_t=P_t/P_{t-1}-1$. Each window below includes $t$.

| Input | Definition over 20 sessions |
|---|---|
| Momentum | Sum of simple returns |
| Volatility | Sample standard deviation of returns |
| MeanReversion | Close divided by mean close, minus one |
| VolumeSignal | Volume divided by mean volume |

The signal uses the completed bar. The earliest assumed execution is the **next close**. The target is the simple return from entry to exit,

$$
y_{i,t}=\frac{P_{i,t+6}}{P_{i,t+1}}-1.
$$

For example, a Monday signal enters at Tuesday's close and exits the following Tuesday if there are no holidays. The move into the entry close earns nothing. Using trading sessions keeps the horizon intact through holidays.

## Validation and portfolio accounting

1. **Expand and purge.** The initial history spans 2010–2015. For each test year from 2016 through 2025, fit once on all earlier rows whose label exit is strictly before the first test signal. This removes six signal dates at each boundary. Test dates stay intact. Earlier test rows enter subsequent training once their outcomes are observable.
2. **Fit transforms inside each fold.** Estimate pooled 1st and 99th percentiles on training features, clip both splits to those bounds, then log volatility and relative volume with a positive floor. Only ordinary least squares uses training-set standardization. Outcomes remain unclipped.
3. **Compare fixed rules.** Random Forest uses 200 trees, depth 4 and a minimum leaf size of 50. XGBoost uses 300 depth-3 trees, learning rate 0.05, and 80% row and feature sampling. Both use seed 42. I kept the original backtest settings without tuning on the evaluation years. Baselines rank raw momentum and negative moving-average deviation. A zero-return forecast provides an RMSE reference.
4. **Score every date.** IC is the cross-sectional Pearson correlation of forecasts and outcomes. Rank IC uses average ranks. ICIR is mean IC divided by its sample standard deviation, without annualization. Adjacent labels share four return intervals. Approximate 95% intervals use the mean daily IC plus or minus 1.96 Newey–West standard errors with Bartlett weights and 10 lags. These intervals do not adjust for trying multiple models.
5. **Trade every fifth signal.** Long the top five and short the bottom five at 10% of pre-fee NAV per name. Break ties by ticker. Target gross exposure is 100% and net exposure is zero before fees. Positions drift between trades. A year boundary never forces an extra rebalance.
6. **Charge actual changes.** Let $h_i^-$ be signed dollars held just before trading and $A^-$ pre-trade wealth. For target weights $w_i$, traded notional is $D=\sum_i |A^-w_i-h_i^-|$. Deduct $cD$ from cash at each trade, including opening and final liquidation. The base assumption is $c=0.0005$ per dollar bought or sold. A flip from +10% to −10% trades 20% of capital at unchanged prices. This turnover convention counts both sides.
7. **Mark daily.** Signed holdings earn each adjusted close-to-close move once. I compound the daily NAV returns, including the entry fee in the first interval. For $N$ elapsed sessions, CAGR is $(A_N/A_0)^{252/N}-1$ with initial capital $A_0=1$. Volatility is $\sqrt{252}$ times daily sample standard deviation and Sharpe is $\sqrt{252}\,\bar r/s_r$ at a zero cash rate. Drawdown uses the running peak including initial capital. Sharpe is a descriptive statistic.

## Reproduce

Use Python 3.12 in a virtual environment. Run from the repository root with that environment active.

```bash
python -m pip install -r requirements.txt
python -m src.data_loader
python -m src.report
python run_notebooks.py
python -m pytest -q
```

The loader downloads missing files to `data/raw/` and validates the cache. The report rebuilds the panel from raw bars and writes the tables and figures. Previously processed files are ignored. Imports do not download, train or write results. Notebook 03 refits the models and saves local predictions for notebook 04. The runner executes all four with separate kernels.

The checked-in tables and executed notebooks use one cached snapshot. Market data are excluded from Git. A fresh download may contain vendor revisions and change the numbers. The report prints a Markdown table so a new run can be compared with the published one.

| Research step | Implementation | Notebook |
|---|---|---|
| Coverage and daily returns | [data_loader.py](src/data_loader.py) | [01 · EDA](notebooks/01_eda.ipynb) |
| Information timing and target | [features.py](src/features.py) | [02 · Features](notebooks/02_features.ipynb) |
| Purging, fitting and IC | [models.py](src/models.py) | [03 · Modeling](notebooks/03_modeling.ipynb) |
| Portfolio and sensitivity | [backtest.py](src/backtest.py), [report.py](src/report.py) | [04 · Backtest](notebooks/04_backtest.ipynb) |

## Limits and next steps

The sample consists of surviving companies and omits delistings. Vendor-adjusted history can be revised. The small universe allows concentrated sector and market exposures even when dollar exposure starts at zero. The code assumes closing fills, fractional shares, available shorts and zero financing, collateral and borrow rates. A fixed basis-point charge cannot capture changing spreads, impact or capacity.

These are historical walk-forward estimates. Earlier versions of this project already examined part of the period, so the exercise has no untouched final holdout. I would next freeze the specification, record new predictions before observing returns, and repeat the study on a point-in-time universe with delisting returns and borrow costs.
