"""
Module 6: Backtesting Engine
-------------------------------
Backtests Historical VaR using a rolling (look-ahead-safe) window, counts
breaches vs. expected rate, and runs Kupiec's Proportion of Failures test
to determine whether the risk model is statistically well-calibrated.

Run:
    python src/backtesting.py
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

ROLLING_WINDOW = 250  # ~1 trading year of history used to forecast each day's VaR
VAR_CONFIDENCE_LEVELS = [0.95, 0.99]


def load_returns(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT date, ticker, asset_name, close FROM market_data_cleaned", engine)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["daily_return"] = df.groupby("ticker")["close"].pct_change()
    return df


def rolling_var_forecast(returns: pd.Series, confidence: float) -> pd.Series:
    """VaR forecast for each day, using only the PRIOR window (shifted) to avoid look-ahead bias.
    Returned as a negative return threshold (e.g. -0.03 means a forecasted 3% loss boundary)."""
    quantile = 1 - confidence
    return returns.rolling(ROLLING_WINDOW).quantile(quantile).shift(1)


def kupiec_pof_test(breaches: int, total_obs: int, expected_rate: float) -> dict:
    """Kupiec's Proportion of Failures test.
    Null hypothesis: the observed breach rate matches the expected rate (model is well-calibrated).
    """
    if breaches == 0 or breaches == total_obs:
        # Log-likelihood ratio is undefined at the boundary; treat as inconclusive
        return {"lr_statistic": np.nan, "p_value": np.nan, "reject_null": None}

    observed_rate = breaches / total_obs
    p = expected_rate

    log_likelihood_null = (total_obs - breaches) * np.log(1 - p) + breaches * np.log(p)
    log_likelihood_alt = (total_obs - breaches) * np.log(1 - observed_rate) + breaches * np.log(observed_rate)

    lr_stat = -2 * (log_likelihood_null - log_likelihood_alt)
    p_value = 1 - stats.chi2.cdf(lr_stat, df=1)

    return {
        "lr_statistic": round(lr_stat, 4),
        "p_value": round(p_value, 4),
        "reject_null": bool(p_value < 0.05),  # True = model is NOT well-calibrated
    }


def interpret_result(observed_rate: float, expected_rate: float, reject_null) -> str:
    if reject_null is None:
        return "Inconclusive (too few breaches to test reliably)"
    if not reject_null:
        return "Model well-calibrated (breach rate not significantly different from expected)"
    if observed_rate > expected_rate:
        return "Risk model UNDERESTIMATING risk (breaches significantly exceed expected rate)"
    return "Risk model OVERESTIMATING risk (breaches significantly below expected rate - overly conservative)"


def backtest_ticker(group: pd.DataFrame, confidence: float) -> dict:
    returns = group["daily_return"]
    var_forecast = rolling_var_forecast(returns, confidence)

    valid = var_forecast.notna() & returns.notna()
    actual = returns[valid]
    forecast = var_forecast[valid]

    breaches_mask = actual < forecast
    total_obs = int(valid.sum())
    breach_count = int(breaches_mask.sum())
    observed_rate = breach_count / total_obs if total_obs > 0 else np.nan
    expected_rate = 1 - confidence

    kupiec = kupiec_pof_test(breach_count, total_obs, expected_rate)
    interpretation = interpret_result(observed_rate, expected_rate, kupiec["reject_null"])

    return {
        "ticker": group["ticker"].iloc[0],
        "confidence_level": confidence,
        "total_observations": total_obs,
        "breach_count": breach_count,
        "expected_breach_rate_pct": round(expected_rate * 100, 2),
        "observed_breach_rate_pct": round(observed_rate * 100, 2),
        "kupiec_lr_statistic": kupiec["lr_statistic"],
        "kupiec_p_value": kupiec["p_value"],
        "model_miscalibrated": kupiec["reject_null"],
        "interpretation": interpretation,
    }


def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = load_returns(engine)
    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers")
    logger.info(f"Backtesting with rolling {ROLLING_WINDOW}-day VaR window (look-ahead safe)")

    results = []
    for ticker, group in df.groupby("ticker"):
        for confidence in VAR_CONFIDENCE_LEVELS:
            results.append(backtest_ticker(group, confidence))

    results_df = pd.DataFrame(results)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(EXPORT_DIR / "backtest_results.csv", index=False)
    results_df.to_sql("backtest_results", engine, if_exists="replace", index=False)

    logger.info("=" * 110)
    logger.info("BACKTESTING RESULTS")
    logger.info("=" * 110)
    for _, r in results_df.iterrows():
        logger.info(
            f"{r['ticker']:<10} | VaR{int(r['confidence_level']*100)} | "
            f"Expected: {r['expected_breach_rate_pct']:>5.2f}% | Observed: {r['observed_breach_rate_pct']:>5.2f}% | "
            f"p-value: {r['kupiec_p_value']:>6} | {r['interpretation']}"
        )
    logger.info("=" * 110)
    logger.info(f"Results saved to {EXPORT_DIR / 'backtest_results.csv'}")
    logger.info("Also saved to SQLite table: backtest_results")


if __name__ == "__main__":
    main()