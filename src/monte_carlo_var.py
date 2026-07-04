"""
Module 5b: Monte Carlo VaR Simulation
----------------------------------------
Addresses the VaR99 underestimation found in Module 6's backtest by simulating
returns from a fitted Student's-t distribution (fatter tails than Normal),
rather than assuming Normal returns like Parametric VaR does.

Run:
    python src/monte_carlo_var.py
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

VAR_CONFIDENCE_LEVELS = [0.95, 0.99]
N_SIMULATIONS = 100_000
RANDOM_SEED = 42


def load_returns(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT date, ticker, asset_name, close FROM market_data_cleaned", engine)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["daily_return"] = df.groupby("ticker")["close"].pct_change()
    return df


def fit_student_t(returns: pd.Series) -> tuple:
    """Fit a Student's-t distribution to returns. Returns (df, loc, scale)."""
    clean_returns = returns.dropna()
    params = stats.t.fit(clean_returns)
    return params  # (degrees_of_freedom, loc, scale)


def monte_carlo_var_and_es(returns: pd.Series, confidence: float, rng: np.random.Generator) -> dict:
    """Simulate N_SIMULATIONS returns from a fitted Student's-t distribution and derive VaR/ES."""
    df_param, loc, scale = fit_student_t(returns)

    simulated_returns = stats.t.rvs(df_param, loc=loc, scale=scale, size=N_SIMULATIONS, random_state=rng)

    var_pct = 1 - confidence
    var_value = -np.percentile(simulated_returns, var_pct * 100)

    tail = simulated_returns[simulated_returns <= np.percentile(simulated_returns, var_pct * 100)]
    es_value = -tail.mean() if len(tail) > 0 else np.nan

    return {
        "student_t_df": round(df_param, 2),  # low df = fatter tails than Normal
        "mc_var_pct": round(var_value * 100, 3),
        "mc_expected_shortfall_pct": round(es_value * 100, 3),
    }


def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = load_returns(engine)
    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers")
    logger.info(f"Running Monte Carlo simulation ({N_SIMULATIONS:,} draws per ticker) using fitted Student's-t")

    # Load Module 5's historical/parametric VaR for side-by-side comparison
    existing_risk = pd.read_sql("SELECT * FROM risk_summary", engine)

    rng = np.random.default_rng(RANDOM_SEED)
    results = []

    for ticker, group in df.groupby("ticker"):
        returns = group["daily_return"]
        row = {"ticker": ticker, "asset_name": group["asset_name"].iloc[0]}
        for confidence in VAR_CONFIDENCE_LEVELS:
            mc = monte_carlo_var_and_es(returns, confidence, rng)
            label = int(confidence * 100)
            row[f"mc_var_{label}_pct"] = mc["mc_var_pct"]
            row[f"mc_expected_shortfall_{label}_pct"] = mc["mc_expected_shortfall_pct"]
            row["student_t_df"] = mc["student_t_df"]
        results.append(row)

    mc_df = pd.DataFrame(results)

    # Merge with Module 5 output so all three VaR approaches sit side by side
    comparison = existing_risk.merge(mc_df, on=["ticker", "asset_name"])
    comparison_cols = [
        "ticker", "asset_name", "student_t_df",
        "historical_var_99_pct", "parametric_var_99_pct", "mc_var_99_pct",
        "expected_shortfall_99_pct", "mc_expected_shortfall_99_pct",
        "historical_var_95_pct", "parametric_var_95_pct", "mc_var_95_pct",
    ]
    comparison = comparison[comparison_cols]

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(EXPORT_DIR / "monte_carlo_var_comparison.csv", index=False)
    comparison.to_sql("monte_carlo_var_comparison", engine, if_exists="replace", index=False)

    logger.info("=" * 110)
    logger.info("VaR99 COMPARISON: Historical vs Parametric (Normal) vs Monte Carlo (Student's-t)")
    logger.info("=" * 110)
    for _, r in comparison.sort_values("student_t_df").iterrows():
        logger.info(
            f"{r['ticker']:<10} | t-dist df: {r['student_t_df']:>5.1f} | "
            f"Hist: {r['historical_var_99_pct']:>5.2f}% | Parametric: {r['parametric_var_99_pct']:>5.2f}% | "
            f"Monte Carlo: {r['mc_var_99_pct']:>5.2f}%"
        )
    logger.info("=" * 110)
    logger.info("Note: lower degrees-of-freedom (df) = fatter tails = more extreme-event risk than Normal assumes.")
    logger.info(f"Comparison saved to {EXPORT_DIR / 'monte_carlo_var_comparison.csv'}")
    logger.info("Also saved to SQLite table: monte_carlo_var_comparison")


if __name__ == "__main__":
    main()