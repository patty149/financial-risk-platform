"""
Module 4: Data Cleaning
-------------------------
Cleans market data using forward fill, interpolation, median replacement,
and outlier treatment. Produces a before/after comparison to demonstrate
improvement.

Run:
    python src/cleaning.py
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "market_data.db"
EXPORT_CLEANED_PATH = Path(__file__).resolve().parent.parent / "exports" / "market_data_cleaned.csv"
EXPORT_COMPARISON_PATH = Path(__file__).resolve().parent.parent / "exports" / "cleaning_comparison.csv"

ROLLING_WINDOW = 20
Z_SCORE_THRESHOLD = 3.0
OHLCV_COLS = ["open", "high", "low", "close", "volume"]


def load_data(engine) -> pd.DataFrame:
    """Load raw prices joined with anomaly flags from Module 3."""
    market = pd.read_sql("SELECT * FROM market_data", engine)
    market["date"] = pd.to_datetime(market["date"])

    anomalies = pd.read_sql(
        "SELECT date, ticker, flag_rule_spike, flag_rule_stale, flag_rule_duplicate FROM anomaly_detail",
        engine,
    )
    anomalies["date"] = pd.to_datetime(anomalies["date"])
    anomalies = anomalies.drop_duplicates(subset=["date", "ticker"])

    df = market.merge(anomalies, on=["date", "ticker"], how="left")
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Forward fill -> interpolate -> median, applied per ticker so tickers don't bleed into each other."""
    df = df.copy()

    for col in OHLCV_COLS:
        df[col] = df.groupby("ticker")[col].ffill()
        df[col] = df.groupby("ticker")[col].transform(lambda s: s.interpolate(method="linear"))
        df[col] = df.groupby("ticker")[col].transform(lambda s: s.fillna(s.median()))

    return df


def treat_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Replace flagged spike/stale close prices with a rolling median, then rebuild
    OHLC consistency (high = max, low = min) around the corrected close."""
    df = df.reset_index(drop=True).copy()
    df["close_original"] = df["close"]

    # Design note: spike flags (flag_rule_spike) usually represent REAL market moves,
    # not data errors - smoothing them would artificially understate volatility for
    # Module 5's risk metrics (VaR/CVaR/Max Drawdown exist to measure exactly these
    # events). Only stale/duplicate flags represent genuine data quality issues
    # (frozen feed, repeated record), so only those are corrected here.
    flagged = (df["flag_rule_stale"].fillna(False) | df["flag_rule_duplicate"].fillna(False)).to_numpy()

    # Vectorized rolling median per ticker - avoids manual index slicing entirely
    df["_rolling_median_close"] = df.groupby("ticker")["close"].transform(
        lambda s: s.rolling(ROLLING_WINDOW, min_periods=5, center=True).median()
    )

    # Only overwrite where we actually have a rolling median AND the row is flagged
    replace_mask = flagged & df["_rolling_median_close"].notna().to_numpy()
    df.loc[replace_mask, "close"] = df.loc[replace_mask, "_rolling_median_close"]
    df = df.drop(columns=["_rolling_median_close"])

    # Rebuild high/low so they stay consistent with the corrected close
    df["high"] = df[["high", "close"]].max(axis=1)
    df["low"] = df[["low", "close"]].min(axis=1)

    df["was_cleaned"] = replace_mask

    return df


def compute_distribution_stats(df: pd.DataFrame, price_col: str) -> pd.DataFrame:
    """Return distribution stats (std, skew, kurtosis) and spike counts per ticker for a given price column."""
    rows = []
    for ticker, group in df.groupby("ticker"):
        returns = group.sort_values("date")[price_col].pct_change()
        rolling_mean = returns.rolling(ROLLING_WINDOW).mean()
        rolling_std = returns.rolling(ROLLING_WINDOW).std()
        z = (returns - rolling_mean) / rolling_std
        spike_count = int((z.abs() > Z_SCORE_THRESHOLD).sum())

        rows.append({
            "ticker": ticker,
            "return_std": round(returns.std(), 6),
            "return_skew": round(returns.skew(), 4),
            "return_kurtosis": round(returns.kurtosis(), 4),
            "spike_count": spike_count,
        })
    return pd.DataFrame(rows)


def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = load_data(engine)
    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers")

    missing_before = df[OHLCV_COLS].isna().sum().sum()
    logger.info(f"Missing OHLCV cells before cleaning: {missing_before}")

    df_filled = fill_missing_values(df)
    df_cleaned = treat_outliers(df_filled)

    missing_after = df_cleaned[OHLCV_COLS].isna().sum().sum()
    cleaned_rows = int(df_cleaned["was_cleaned"].sum())
    logger.info(f"Missing OHLCV cells after cleaning: {missing_after}")
    logger.info(f"Rows corrected for spikes/stale prices: {cleaned_rows}")

    stats_before = compute_distribution_stats(df, "close")
    stats_after = compute_distribution_stats(df_cleaned, "close")

    comparison = stats_before.merge(stats_after, on="ticker", suffixes=("_before", "_after"))
    comparison["spike_reduction"] = comparison["spike_count_before"] - comparison["spike_count_after"]

    EXPORT_CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)

    output_cols = ["date", "ticker", "asset_name", "open", "high", "low", "close",
                   "close_original", "volume", "was_cleaned"]
    df_cleaned[output_cols].to_csv(EXPORT_CLEANED_PATH, index=False)
    df_cleaned[output_cols].to_sql("market_data_cleaned", engine, if_exists="replace", index=False)

    comparison.to_csv(EXPORT_COMPARISON_PATH, index=False)
    comparison.to_sql("cleaning_comparison", engine, if_exists="replace", index=False)

    logger.info("=" * 80)
    logger.info("CLEANING IMPACT")
    logger.info("=" * 80)
    logger.info("Note: spike counts are expected to stay ~unchanged by design - genuine market")
    logger.info("moves are preserved for accurate risk modeling in Module 5. Only stale/duplicate")
    logger.info("rows (frozen feeds, repeated records) were corrected.")
    for _, r in comparison.iterrows():
        logger.info(
            f"{r['ticker']:<10} | Spikes (preserved): {r['spike_count_before']:>3} -> {r['spike_count_after']:>3} "
            f"| Std: {r['return_std_before']:.5f} -> {r['return_std_after']:.5f}"
        )
    logger.info("=" * 80)
    logger.info(f"Cleaned dataset saved to {EXPORT_CLEANED_PATH}")
    logger.info(f"Comparison report saved to {EXPORT_COMPARISON_PATH}")
    logger.info("Also saved to SQLite tables: market_data_cleaned, cleaning_comparison")


if __name__ == "__main__":
    main()