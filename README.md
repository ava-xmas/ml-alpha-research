<div align="center">

# ML Alpha Discovery & Backtesting Framework

**A quantitative research pipeline for discovering predictive signals in US equity markets and validating them through rigorous out-of-sample simulation.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat-square&logo=pandas)](https://pandas.pydata.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-006400?style=flat-square)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

## Overview

This project implements a full **quantitative alpha research pipeline** — the kind used by systematic hedge funds to discover whether statistical patterns in historical price and volume data can reliably predict short-horizon equity returns.

The pipeline covers every stage of the research process:

```
Market Data  →  Feature Engineering  →  ML Model Training  →  Backtesting  →  Performance Report
  (yfinance)       (4 alpha signals)      (3 models, WFV)      (with costs)     (Sharpe, DD, IR)
```

The core research question: **can a small set of price- and volume-derived features predict 5-day forward returns across a 22-stock US equity universe with statistically significant Information Coefficients?**

---

## Architecture

```
ml-alpha-backtest/
│
├── data/
│   ├── raw/                    ← Downloaded OHLCV parquet files (gitignored)
│   └── processed/              ← Feature-engineered datasets (gitignored)
│
├── src/
│   ├── data_loader.py          ← Download & store raw OHLCV data via yfinance
│   ├── features.py             ← Alpha signal computation, IC calculation
│   ├── models.py               ← Walk-forward model training & evaluation
│   ├── backtest.py             ← Vectorised long-short backtesting engine
│   └── report.py               ← Performance metrics & visualisation
│
├── notebooks/
│   ├── 01_eda.ipynb            ← Return distributions, correlation, volatility regimes
│   ├── 02_features.ipynb       ← IC analysis, look-ahead bias proof, feature distributions
│   ├── 03_modeling.ipynb       ← Walk-forward validation, overfitting analysis, importance
│   └── 04_backtest.ipynb       ← Equity curves, drawdown, monthly heatmap, final metrics
│
├── tests/
│   └── test_features.py        ← 50+ unit tests covering features, IC, metrics, bias
│
├── requirements.txt
└── README.md
```

---

## Universe & Data

| Sector | Tickers |
|---|---|
| Technology | AAPL, MSFT, GOOGL, META, NVDA |
| Finance | JPM, GS, BAC, WFC |
| Consumer | AMZN, WMT, COST, TGT |
| Healthcare | JNJ, PFE, UNH, MRNA |
| Energy | XOM, CVX |
| Benchmark | SPY, QQQ |

- **Source:** Yahoo Finance via `yfinance` (free, no API key required)  
- **Period:** 2010-01-01 to present  
- **Frequency:** Daily OHLCV, split- and dividend-adjusted  
- **Target variable:** 5-day forward log-return (`forward_return_5d`)

---

## Alpha Signals

Four features are engineered from raw price and volume data. Every feature is computed using only past data — **zero look-ahead bias by construction**.

| Feature | Formula | Economic Rationale | Expected IC Sign |
|---|---|---|---|
| **Momentum** | `sum(returns, 20d)` | Past winners tend to continue winning (price trend persistence) | ＋ |
| **Volatility** | `std(returns, 20d)` | High-volatility stocks tend to underperform on a risk-adjusted basis | — |
| **Mean Reversion** | `close / MA(20) − 1` | Prices that deviate far from their average tend to revert | — |
| **Volume Signal** | `log(volume / MA_vol(20))` | Abnormally high volume on up-days signals demand-driven buying pressure | ＋ |

All features are winsorized at the 1st/99th percentile and log-transformed where appropriate before model training.

---

## Methodology

### No Look-Ahead Bias

The most common and dangerous error in financial ML is leaking future data into the training set. This project enforces strict temporal integrity at every stage:

- Rolling windows compute exclusively over past data (`rolling(n)` evaluated at day `t` uses days `t-n+1` through `t`)
- The target variable (`forward_return_5d`) is shifted backward before any model ever sees it as a label
- `StandardScaler` is fit **only on the training fold**, then applied to the test fold (`transform`, never `fit_transform` on test data)
- The unit test suite includes a dedicated look-ahead bias test for every feature

### Walk-Forward Validation

Standard k-fold cross-validation is incorrect for time-series data — randomly shuffling dates leaks future information into training. This project uses an **expanding walk-forward split**:

```
|─────────── Training (80%) ───────────|── Test (20%) ──|
                                         ↑
                               All test dates strictly
                               after all training dates
```

### Backtesting Engine

The vectorised backtesting engine simulates daily portfolio construction:

1. Model predicts 5-day forward return for every stock on every test day
2. Stocks are ranked by predicted return
3. **Long** top-5 predicted winners, **short** bottom-5 predicted losers
4. Equal-weight both legs
5. Deduct: flat transaction cost (0.1%) + proportional turnover penalty

---

## Results

> Results are computed on strictly **out-of-sample** data. No future information enters the evaluation at any stage.

| Model | Ann. Return | Sharpe Ratio | Max Drawdown | Avg Turnover |
|---|---|---|---|---|
| Linear Regression | +80.08% | 1.486 | -71.92% | 0.335 |
| Random Forest | +5.98% | 0.355 | -78.31% | 0.364 |
| XGBoost | +20.99% | 0.640 | -63.02% | 0.636 |
| **SPY Benchmark** | +20.11% | 1.287 | -18.76% | N/A |

*The strategy is a fully invested long-short portfolio without capital constraints or leverage limits.
As a result, annualised returns appear high relative to real-world deployable strategies.*

## Strategy Equity Curve

The figure below shows the out-of-sample equity curves for all models compared against a buy-and-hold SPY benchmark.

![Strategy Equity Curve](equity_curve.png)

### Key Metrics

| Metric | Description |
|---|---|
| **Sharpe Ratio** | `√252 × mean(r) / std(r)` — risk-adjusted return (target > 1.0) |
| **Max Drawdown** | Largest peak-to-trough decline — measures tail risk |
| **IC (Info. Coeff.)** | Pearson correlation of signal with forward return — measures signal quality |
| **IC-IR** | `mean(IC) / std(IC)` — consistency of the signal over time |
| **Turnover** | Fraction of portfolio replaced per day — drives transaction cost |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-username/ml-alpha-backtest.git
cd ml-alpha-backtest
pip install -r requirements.txt
```

### 2. Download market data

```bash
# Creates data/raw/<TICKER>.parquet for all 22 stocks
python src/data_loader.py
```

### 3. Build the feature dataset

```bash
# Creates data/processed/final_feature_dataset.parquet
python src/features.py
```

### 4. Train models and evaluate

```bash
# Prints IC table for all three models
python src/models.py
```

### 5. Run the backtesting engine

```bash
# Prints Sharpe ratio, max drawdown, turnover and plots equity curve
python src/backtest.py
```

### 6. Explore notebooks

```bash
jupyter notebook notebooks/
```

Open notebooks in order: `01_eda` → `02_features` → `03_modeling` → `04_backtest`

### 7. Run the test suite

```bash
pytest tests/test_features.py -v
```

---

## Requirements

```
yfinance>=0.2
pandas>=2.0
numpy>=1.26
scikit-learn>=1.4
xgboost>=2.0
scipy>=1.12
matplotlib>=3.8
seaborn>=0.13
pyarrow>=15.0
jupyter>=1.0
pytest>=8.0
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## Test Suite

The test suite (`tests/test_features.py`) contains **50+ unit tests** covering:

| Test Class | What it Checks |
|---|---|
| `TestReturns` | Return formula correctness, NaN at first row |
| `TestMomentum` | Rolling sum formula, warm-up NaNs, **no look-ahead bias** |
| `TestVolatility` | Rolling std formula, non-negativity, **no look-ahead bias** |
| `TestMeanReversion` | Formula, centred near zero, **no look-ahead bias** |
| `TestVolumeSignal` | Ratio formula, positivity, log stability, **no look-ahead bias** |
| `TestForwardReturn` | Target references future, NaN only at tail |
| `TestFinalize` | Winsorisation clips extremes, log transforms are finite |
| `TestIC` | Pearson IC formula, t-stat derivation, zero for independent signals |
| `TestBacktestMetrics` | Sharpe formula, max drawdown known value, annualised return |
| `TestDataIntegrity` | No duplicate (Date, Ticker) pairs, all columns present |
| `TestWalkForwardSplit` | No date overlap, rows preserved, 80/20 fraction |
| `TestEdgeCases` | Constant prices, large spikes, zero volume days |

```
pytest tests/test_features.py -v
# Expected: 50+ passed, 0 failed
```

---

## Design Decisions & Tradeoffs

### Why these four features?

Each feature targets a distinct, academically documented market inefficiency:

- **Momentum** — Jegadeesh & Titman (1993): price continuation at 3–12 month horizons is one of the most robust findings in empirical asset pricing
- **Volatility** — Black (1972), Frazzini & Pedersen (2014): the low-beta / low-volatility anomaly; high-vol stocks are overpriced by leverage-constrained investors
- **Mean Reversion** — Lo & MacKinlay (1988): negative autocorrelation at short horizons suggests microstructure-driven overshooting and subsequent reversion
- **Volume Signal** — Blume, Easley & O'Hara (1994): volume conveys information about price trend quality that price alone cannot

### Why Ridge / Random Forest / XGBoost?

The three models sit at different points on the bias-variance tradeoff:

| Model | Bias | Variance | Useful When |
|---|---|---|---|
| Ridge Regression | High | Low | Small training sets; interpretability required |
| Random Forest | Medium | Medium | Non-linear patterns; robust baseline |
| XGBoost | Low | High | Large data; willing to tune regularisation |

### Known limitations

1. **Survivorship bias** — the universe is built from stocks liquid enough to exist and be tracked today. Stocks that were delisted during the sample period are absent, biasing returns upward
2. **Market impact not modelled** — the backtest assumes execution at daily closing prices with no price impact. In practice, even modest position sizes in less liquid names will incur impact costs beyond the flat 0.1% assumption
3. **Short-window validation** — 5 years of daily data produces a Sharpe ratio estimate with a 95% confidence interval spanning roughly ±1.4. Conclusions about true strategy quality require longer track records
4. **Single IC regime** — features were engineered and validated within a single macro regime (post-2010 US equities). Performance in structurally different regimes (sustained inflation, credit crisis) may differ

---

## Extensions

Planned or possible improvements:

- [ ] **Fama-MacBeth regression** — correct for cross-sectional dependence in IC estimation
- [ ] **Factor neutralisation** — remove beta and sector exposures from raw signals before prediction
- [ ] **Walk-forward with monthly refit** — tighter out-of-sample validation using rolling monthly folds
- [ ] **Long-only variant** — remove short leg to reduce shorting costs and complexity
- [ ] **Streamlit dashboard** — interactive equity curve and IC explorer
- [ ] **Alternative data** — incorporate VIX as a market regime feature
- [ ] **SHAP values** — replace XGBoost gain importance with Shapley-based attribution

---

## References

| Paper | Relevance |
|---|---|
| Jegadeesh & Titman (1993) — *Returns to Buying Winners and Selling Losers* | Momentum anomaly |
| Lo & MacKinlay (1988) — *Stock Market Prices Do Not Follow Random Walks* | Mean reversion at short horizons |
| Fama & French (1992) — *The Cross-Section of Expected Stock Returns* | Factor model benchmark |
| Grinold & Kahn (1999) — *Active Portfolio Management* | Fundamental Law of Active Management; IC framework |
| Lo (2002) — *The Statistics of Sharpe Ratios* | Sharpe ratio significance testing |
| Bailey & López de Prado (2014) — *The Deflated Sharpe Ratio* | Multiple testing correction |
| Almgren & Chriss (2001) — *Optimal Execution of Portfolio Transactions* | Market impact modelling |

---

<div align="center">

Built as a portfolio project demonstrating quantitative research methodology, time-series-correct ML validation, and institutional-grade backtesting practices.

</div>
