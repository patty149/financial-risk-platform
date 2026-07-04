"""
Module 5: Risk Analytics Engine
----------------------------------
Computes daily returns, rolling volatility, Historical & Parametric VaR,
Expected Shortfall (CVaR), Maximum Drawdown, Sharpe Ratio, and a
cross-asset correlation matrix.

Run:
    python src/risk_engine.py
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import create_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "market_data.db"
EXPORT_DIR = Path(__file__).resolve().parent.parent / "exports"

TRADING_DAYS_PER_YEAR = 252
ROLLING_VOL_WINDOW = 20
VAR_CONFIDENCE_LEVELS = [0.95, 0.99]
RISK_FREE_RATE_ANNUAL = 0.0  # simplifying assumption - flag in writeup; easy to change


def load_cleaned_data(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM market_data_cleaned", engine)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["daily_return"] = df.groupby("ticker")["close"].pct_change()
    return df


def compute_rolling_volatility(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rolling_volatility_annualized"] = df.groupby("ticker")["daily_return"].transform(
        lambda s: s.rolling(ROLLING_VOL_WINDOW).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    )
    return df


def historical_var(returns: pd.Series, confidence: float) -> float:
    """Empirical quantile approach. Returned as a positive number representing % loss."""
    return -np.percentile(returns.dropna(), (1 - confidence) * 100)


def parametric_var(returns: pd.Series, confidence: float) -> float:
    """Assumes normally distributed returns. Returned as a positive number representing % loss."""
    mean = returns.mean()
    std = returns.std()
    z = stats.norm.ppf(1 - confidence)  # negative value
    return -(mean + z * std)


def expected_shortfall(returns: pd.Series, confidence: float) -> float:
    """Average of returns that fall at or beyond the historical VaR threshold (tail average)."""
    threshold = np.percentile(returns.dropna(), (1 - confidence) * 100)
    tail_returns = returns[returns <= threshold]
    if len(tail_returns) == 0:
        return np.nan
    return -tail_returns.mean()


def max_drawdown(close_prices: pd.Series) -> float:
    """Largest peak-to-trough decline in cumulative value. Returned as a positive % magnitude."""
    cumulative = (1 + close_prices.pct_change().fillna(0)).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return -drawdown.min()


def sharpe_ratio(returns: pd.Series) -> float:
    """Annualized Sharpe ratio, assuming a configurable annual risk-free rate."""
    daily_rf = RISK_FREE_RATE_ANNUAL / TRADING_DAYS_PER_YEAR
    excess_returns = returns.dropna() - daily_rf
    if excess_returns.std() == 0:
        return np.nan
    return (excess_returns.mean() / excess_returns.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)


def compute_risk_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker, group in df.groupby("ticker"):
        returns = group["daily_return"].dropna()
        close = group["close"]

        row = {
            "ticker": ticker,
            "asset_name": group["asset_name"].iloc[0],
            "annualized_volatility": round(returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR), 4),
            "sharpe_ratio": round(sharpe_ratio(returns), 4),
            "max_drawdown_pct": round(max_drawdown(close) * 100, 2),
        }

        for conf in VAR_CONFIDENCE_LEVELS:
            label = int(conf * 100)
            row[f"historical_var_{label}_pct"] = round(historical_var(returns, conf) * 100, 3)
            row[f"parametric_var_{label}_pct"] = round(parametric_var(returns, conf) * 100, 3)
            row[f"expected_shortfall_{label}_pct"] = round(expected_shortfall(returns, conf) * 100, 3)

        rows.append(row)

    return pd.DataFrame(rows).sort_values("annualized_volatility", ascending=False)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    wide = df.pivot(index="date", columns="ticker", values="daily_return")
    return wide.corr()


def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = load_cleaned_data(engine)
    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers from cleaned dataset")

    df = compute_returns(df)
    df = compute_rolling_volatility(df)

    risk_summary = compute_risk_summary(df)
    correlation_matrix = compute_correlation_matrix(df)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Full time series (for trend charts in the Risk Dashboard)
    timeseries_cols = ["date", "ticker", "asset_name", "close", "daily_return", "rolling_volatility_annualized"]
    df[timeseries_cols].to_csv(EXPORT_DIR / "risk_timeseries.csv", index=False)
    df[timeseries_cols].to_sql("risk_timeseries", engine, if_exists="replace", index=False)

    risk_summary.to_csv(EXPORT_DIR / "risk_summary.csv", index=False)
    risk_summary.to_sql("risk_summary", engine, if_exists="replace", index=False)

    correlation_matrix.to_csv(EXPORT_DIR / "correlation_matrix.csv")
    correlation_matrix.reset_index().to_sql("correlation_matrix", engine, if_exists="replace", index=False)

    logger.info("=" * 100)
    logger.info("RISK SUMMARY (sorted by annualized volatility, highest first)")
    logger.info("=" * 100)
    for _, r in risk_summary.iterrows():
        logger.info(
            f"{r['ticker']:<10} | Vol: {r['annualized_volatility']:.2%} | Sharpe: {r['sharpe_ratio']:>6.2f} | "
            f"MaxDD: {r['max_drawdown_pct']:>6.2f}% | Hist VaR95: {r['historical_var_95_pct']:>5.2f}% | "
            f"CVaR95: {r['expected_shortfall_95_pct']:>5.2f}%"
        )
    logger.info("=" * 100)
    logger.info(f"Risk summary saved to {EXPORT_DIR / 'risk_summary.csv'}")
    logger.info(f"Correlation matrix saved to {EXPORT_DIR / 'correlation_matrix.csv'}")
    logger.info(f"Time series saved to {EXPORT_DIR / 'risk_timeseries.csv'}")
    logger.info("Also saved to SQLite tables: risk_summary, correlation_matrix, risk_timeseries")


if __name__ == "__main__":
    main()