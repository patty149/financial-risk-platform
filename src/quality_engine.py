"""
Module 2: Data Quality Engine
------------------------------
Reads raw market data from SQLite and computes data quality metrics
across four pillars: Completeness, Timeliness, Accuracy, Consistency.
Produces a 0-100 Data Quality Score per ticker.

Run:
    python src/quality_engine.py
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
TABLE_NAME = "market_data"
EXPORT_PATH = Path(__file__).resolve().parent.parent / "exports" / "data_quality_report.csv"

# Weights for the overall score (must sum to 1.0)
WEIGHTS = {
    "completeness": 0.30,
    "timeliness": 0.15,
    "accuracy": 0.30,
    "consistency": 0.25,
}

Z_SCORE_THRESHOLD = 3.0     # returns beyond this many std devs = spike
ROLLING_WINDOW = 20         # window for rolling mean/std of returns
STALE_REPEAT_THRESHOLD = 3  # 3+ identical consecutive closes = flagged as repeated/stale


def load_data(engine) -> pd.DataFrame:
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", engine)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------

def completeness_metrics(df: pd.DataFrame) -> dict:
    """Missing Rows % (gaps vs expected trading calendar) + Missing Values % (NaNs in OHLCV)."""
    df = df.sort_values("date")
    start, end = df["date"].min(), df["date"].max()

    # Business-day calendar as the expected baseline. FX tickers trade more days than
    # equities/ETFs, so this slightly overstates gaps for FX - acceptable approximation.
    expected_days = pd.bdate_range(start=start, end=end)
    actual_days = pd.DatetimeIndex(df["date"].unique())
    missing_days = expected_days.difference(actual_days)

    missing_rows_pct = (len(missing_days) / len(expected_days)) * 100 if len(expected_days) > 0 else 0.0

    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    total_cells = len(df) * len(ohlcv_cols)
    missing_cells = df[ohlcv_cols].isna().sum().sum()
    missing_values_pct = (missing_cells / total_cells) * 100 if total_cells > 0 else 0.0

    score = max(0, 100 - (missing_rows_pct * 2) - (missing_values_pct * 2))

    return {
        "missing_rows_pct": round(missing_rows_pct, 2),
        "missing_values_pct": round(missing_values_pct, 2),
        "missing_days_count": len(missing_days),
        "completeness_score": round(score, 2),
    }


# ---------------------------------------------------------------------------
# Timeliness
# ---------------------------------------------------------------------------

def timeliness_metrics(df: pd.DataFrame, reference_date: pd.Timestamp) -> dict:
    """How many days since the most recent data point for this ticker."""
    last_date = df["date"].max()
    days_stale = (reference_date - last_date).days

    # Penalize 5 points per day stale beyond 1 day (weekends/holidays give slack)
    penalty_days = max(0, days_stale - 1)
    score = max(0, 100 - (penalty_days * 5))

    return {
        "last_data_date": last_date.date().isoformat(),
        "days_not_updated": days_stale,
        "timeliness_score": round(score, 2),
    }


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------

def accuracy_metrics(df: pd.DataFrame) -> dict:
    """Price spikes via rolling z-score on returns, and count of abnormal returns."""
    df = df.sort_values("date").copy()
    df["return"] = df["close"].pct_change()

    rolling_mean = df["return"].rolling(ROLLING_WINDOW).mean()
    rolling_std = df["return"].rolling(ROLLING_WINDOW).std()
    df["z_score"] = (df["return"] - rolling_mean) / rolling_std

    spikes = df[df["z_score"].abs() > Z_SCORE_THRESHOLD]
    spike_count = len(spikes)
    spike_pct = (spike_count / len(df)) * 100 if len(df) > 0 else 0.0

    # Abnormal returns: absolute daily return > 10% (separate, simpler business-readable check)
    abnormal_returns = df[df["return"].abs() > 0.10]
    abnormal_count = len(abnormal_returns)

    score = max(0, 100 - (spike_pct * 5))

    return {
        "price_spike_count": spike_count,
        "price_spike_pct": round(spike_pct, 2),
        "abnormal_return_count": abnormal_count,
        "accuracy_score": round(score, 2),
    }


# ---------------------------------------------------------------------------
# Consistency
# ---------------------------------------------------------------------------

def consistency_metrics(df: pd.DataFrame) -> dict:
    """Duplicate (ticker, date) rows + consecutive repeated close prices (stale feed proxy)."""
    df = df.sort_values("date").copy()

    duplicate_count = df.duplicated(subset=["ticker", "date"]).sum()
    duplicate_pct = (duplicate_count / len(df)) * 100 if len(df) > 0 else 0.0

    # Flag runs of identical consecutive close prices (length >= threshold)
    same_as_prev = df["close"] == df["close"].shift(1)
    run_id = (~same_as_prev).cumsum()
    run_lengths = same_as_prev.groupby(run_id).transform("sum") + 1
    repeated_rows = (run_lengths >= STALE_REPEAT_THRESHOLD) & same_as_prev
    repeated_count = int(repeated_rows.sum())
    repeated_pct = (repeated_count / len(df)) * 100 if len(df) > 0 else 0.0

    score = max(0, 100 - (duplicate_pct * 5) - (repeated_pct * 2))

    return {
        "duplicate_row_count": int(duplicate_count),
        "duplicate_row_pct": round(duplicate_pct, 2),
        "repeated_value_count": repeated_count,
        "repeated_value_pct": round(repeated_pct, 2),
        "consistency_score": round(score, 2),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def compute_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    reference_date = df["date"].max()  # use latest date in the whole dataset as "today"
    reports = []

    for ticker, group in df.groupby("ticker"):
        comp = completeness_metrics(group)
        time_ = timeliness_metrics(group, reference_date)
        acc = accuracy_metrics(group)
        cons = consistency_metrics(group)

        overall_score = (
            comp["completeness_score"] * WEIGHTS["completeness"]
            + time_["timeliness_score"] * WEIGHTS["timeliness"]
            + acc["accuracy_score"] * WEIGHTS["accuracy"]
            + cons["consistency_score"] * WEIGHTS["consistency"]
        )

        row = {
            "ticker": ticker,
            "asset_name": group["asset_name"].iloc[0],
            "row_count": len(group),
            **comp,
            **time_,
            **acc,
            **cons,
            "overall_quality_score": round(overall_score, 2),
        }
        reports.append(row)

    return pd.DataFrame(reports).sort_values("overall_quality_score", ascending=True)


def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = load_data(engine)

    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers")

    report = compute_quality_report(df)

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(EXPORT_PATH, index=False)

    # Also write to SQLite so the dashboard layer can query it directly
    report.to_sql("data_quality_report", engine, if_exists="replace", index=False)

    logger.info("=" * 70)
    logger.info("DATA QUALITY REPORT SUMMARY")
    logger.info("=" * 70)
    for _, r in report.iterrows():
        logger.info(
            f"{r['ticker']:<10} | Score: {r['overall_quality_score']:>6.2f} | "
            f"Missing Rows: {r['missing_rows_pct']:>5.2f}% | "
            f"Spikes: {r['price_spike_count']:>3} | "
            f"Duplicates: {r['duplicate_row_count']:>3}"
        )
    logger.info("=" * 70)
    logger.info(f"Full report saved to {EXPORT_PATH}")
    logger.info("Full report also saved to SQLite table 'data_quality_report'")


if __name__ == "__main__":
    main()