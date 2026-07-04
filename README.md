# Financial Data Intelligence & Risk Analytics Platform

An end-to-end pipeline that ingests multi-asset market data, validates and scores its quality, detects anomalies with both rule-based and machine learning methods, cleans the data with a deliberately conservative strategy, computes a full suite of risk metrics, and statistically validates whether those risk models are actually well-calibrated — then fixes what it finds broken.

Built across 9 assets spanning equities, ETFs, and FX: **SPY, GLD, USO, AAPL, MSFT, JPM, TSLA, USDINR=X, EURUSD=X**, using 6+ years of daily OHLCV data.

## Why this exists

Financial risk decisions are only as good as the data and models behind them. This project treats that seriously: instead of jumping straight to risk metrics, it first asks *"can I trust this data?"* and *"can I trust this model?"* — and answers both questions with evidence, not assumptions.

## Architecture

```
Data Sources (yfinance)
       ↓
Ingestion Layer          →  SQLite (re-run safe, no duplication)
       ↓
Data Validation Engine   →  0-100 quality score per asset
       ↓
Anomaly Detection Engine →  Rule-based + ML (Isolation Forest, DBSCAN, LOF)
       ↓
Cleaning Pipeline        →  Corrects data errors, preserves real market moves
       ↓
Risk Analytics Engine    →  VaR, CVaR, Volatility, Drawdown, Sharpe, Correlation
       ↓
Backtesting Engine       →  Kupiec's POF test - is the risk model actually calibrated?
       ↓
Monte Carlo VaR          →  Fixes the miscalibration found above
       ↓
ML Volatility Forecasting → Predictive model vs. naive baseline
       ↓
Dashboard (Tableau)
```

## Key findings

These aren't just metrics — each one is a decision or a discovery made during the build:

- **Data quality baseline (97-99% scores, 0 duplicates)** confirmed the pipeline's anomalies were genuine signal, not artifacts of messy source data.
- **Rule-based and ML anomaly detection largely disagreed** (low overlap across all 9 tickers) — evidence that multi-method detection catches more than either approach alone.
- **Naive outlier "cleaning" was reverted by design.** Smoothing every statistical outlier initially left volatility and spike counts unchanged, because most flagged spikes were real market moves, not data errors — smoothing them would have artificially understated the risk that Module 5 exists to measure. The pipeline now only corrects genuine data-quality issues (stale/duplicate feeds) and preserves real price action.
- **VaR99 is statistically miscalibrated for 8 of 9 assets** (Kupiec's POF test, p < 0.05) — Historical and Parametric VaR underestimate 99% tail risk, while VaR95 is well-calibrated for most assets. This is a known weakness of small-sample tail estimation, now backed by this project's own evidence.
- **Monte Carlo VaR (fitted Student's-t) explains why**: every asset's fitted distribution has fat tails (degrees-of-freedom 2.1-5.2, well below Normal), and Monte Carlo VaR sits consistently above Parametric VaR — quantifying exactly how much the Normal assumption underestimated risk.
- **ML volatility forecasting beat a naive persistence baseline on 9/9 assets** (avg. 13.45% MAE improvement), using a Random Forest trained on lagged returns and rolling volatility features with a chronological (leak-free) train/test split.

## Modules

| # | Module | What it does |
|---|--------|---------------|
| 1 | **Ingestion** | Pulls daily OHLCV for 9 assets via `yfinance`, stores to SQLite with re-run-safe upserts |
| 2 | **Data Quality Engine** | Scores completeness, timeliness, accuracy, consistency → 0-100 composite score per asset |
| 3 | **Anomaly Detection** | Rule-based (z-score spikes, stale prices, duplicates) + ML-based (Isolation Forest, DBSCAN, LOF) |
| 4 | **Cleaning Pipeline** | Forward-fill/interpolate for missing values; corrects only genuine data errors, preserves real volatility |
| 5 | **Risk Analytics Engine** | Daily returns, rolling volatility, Historical & Parametric VaR, CVaR, Max Drawdown, Sharpe Ratio, correlation matrix |
| 5b | **Monte Carlo VaR** | Student's-t distribution simulation (100k draws/asset) to address fat-tail risk underestimated by Normal assumptions |
| 5c | **ML Volatility Forecasting** | Random Forest predicting next-day volatility, benchmarked against a naive baseline |
| 6 | **Backtesting Engine** | Rolling, look-ahead-safe VaR backtest with Kupiec's Proportion of Failures statistical test |
| 7 | **Dashboard** | Tableau: Executive, Data Quality, Risk, and Portfolio views |

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn (Isolation Forest, DBSCAN, LOF, Random Forest), SQLAlchemy, SQLite, Tableau.

## Project structure

```
financial-risk-platform/
├── data/
│   ├── raw/
│   └── processed/
├── db/
│   └── market_data.db
├── src/
│   ├── ingestion.py
│   ├── quality_engine.py
│   ├── anomaly_detection.py
│   ├── cleaning.py
│   ├── risk_engine.py
│   ├── monte_carlo_var.py
│   ├── volatility_forecast_ml.py
│   └── backtesting.py
├── exports/          # CSVs feeding Tableau
├── notebooks/
├── requirements.txt
└── README.md
```

## Setup & running

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/ingestion.py
python src/quality_engine.py
python src/anomaly_detection.py
python src/cleaning.py
python src/risk_engine.py
python src/monte_carlo_var.py
python src/volatility_forecast_ml.py
python src/backtesting.py
```

Each script writes both a CSV to `exports/` and a table to `db/market_data.db`, so downstream modules and Tableau can consume either.

## Known limitations & assumptions

- Missing-day calculations use a business-day calendar baseline, which slightly overstates gaps for FX pairs that sometimes trade weekends.
- Sharpe Ratio assumes a 0% risk-free rate for simplicity.
- Anomaly/outlier contamination rate for ML models is an assumed 3%, not derived from ground truth.
- Historical VaR at 99% confidence is known to be unreliable with ~250-day rolling windows due to small tail sample size — this is exactly what the backtest and Monte Carlo modules were built to surface and address.

## How this maps to roles

- **Data Analyst** — automated pipeline design, data quality scoring, anomaly detection
- **Business Analyst** — KPI framework design, dashboard structure, business interpretation of statistical findings
- **Product Analyst** — monitoring systems, anomaly tracking, system health metrics
- **Risk Analyst** — VaR/CVaR modeling, backtesting with Kupiec's test, model calibration diagnosis and correction