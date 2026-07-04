"""
Module 3: Anomaly Detection
-----------------------------
Rule-based checks (missing days, rolling z-score spikes, stale prices, duplicates)
plus ML-based checks (Isolation Forest, DBSCAN, Local Outlier Factor).

Run:
    python src/anomaly_detection.py
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "market_data.db"
TABLE_NAME = "market_data"
EXPORT_PATH = Path(__file__).resolve().parent.parent / "exports" / "anomalies.csv"
SUMMARY_EXPORT_PATH = Path(__file__).resolve().parent.parent / "exports" / "anomaly_summary.csv"

Z_SCORE_THRESHOLD = 3.0
ROLLING_WINDOW = 20
STALE_REPEAT_THRESHOLD = 3
CONTAMINATION = 0.03  # expected proportion of outliers, used by IsolationForest & LOF


def load_data(engine) -> pd.DataFrame:
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", engine)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rule-based detection
# ---------------------------------------------------------------------------

def rule_based_flags(group: pd.DataFrame) -> pd.DataFrame:
    df = group.sort_values("date").copy()
    df["return"] = df["close"].pct_change()

    rolling_mean = df["return"].rolling(ROLLING_WINDOW).mean()
    rolling_std = df["return"].rolling(ROLLING_WINDOW).std()
    df["z_score"] = (df["return"] - rolling_mean) / rolling_std

    df["flag_rule_spike"] = df["z_score"].abs() > Z_SCORE_THRESHOLD

    same_as_prev = df["close"] == df["close"].shift(1)
    run_id = (~same_as_prev).cumsum()
    run_lengths = same_as_prev.groupby(run_id).transform("sum") + 1
    df["flag_rule_stale"] = (run_lengths >= STALE_REPEAT_THRESHOLD) & same_as_prev

    df["flag_rule_duplicate"] = df.duplicated(subset=["ticker", "date"], keep=False)

    df["flag_rule_any"] = (
        df["flag_rule_spike"] | df["flag_rule_stale"] | df["flag_rule_duplicate"]
    )

    return df


def missing_days_report(group: pd.DataFrame) -> pd.DataFrame:
    """Separate report since missing days are absent rows, not flags on existing rows."""
    dates = group["date"]
    expected_days = pd.bdate_range(start=dates.min(), end=dates.max())
    missing = expected_days.difference(pd.DatetimeIndex(dates.unique()))
    return pd.DataFrame({
        "ticker": group["ticker"].iloc[0],
        "missing_date": missing,
    })


# ---------------------------------------------------------------------------
# ML-based detection
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()
    feat["return"] = feat["close"].pct_change()
    feat["volatility"] = feat["return"].rolling(ROLLING_WINDOW).std()
    feat["volume_change"] = feat["volume"].pct_change()
    feat["hl_range"] = (feat["high"] - feat["low"]) / feat["close"]
    return feat


def ml_based_flags(group: pd.DataFrame) -> pd.DataFrame:
    df = build_features(group)

    df["flag_ml_isoforest"] = False
    df["flag_ml_dbscan"] = False
    df["flag_ml_lof"] = False
    df["flag_ml_any"] = False

    # FX pairs report volume=0 for every row (no centralized FX volume data).
    # pct_change() on a constant-zero series is NaN for every row, which would
    # otherwise poison the whole feature set. Treat "no real volume signal" as
    # a neutral 0 rather than dropping the ticker's rows entirely.
    if (df["volume"] == 0).all():
        df["volume_change"] = 0.0

    feature_cols = ["return", "volatility", "volume_change", "hl_range"]
    model_df = df[feature_cols].copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan)

    valid_mask = model_df.notna().all(axis=1)

    if valid_mask.sum() < 30:
        # Not enough clean rows to fit models meaningfully
        logger.warning(
            f"  Skipping ML models for {df['ticker'].iloc[0]}: only {valid_mask.sum()} valid rows"
        )
        return df

    X = model_df[valid_mask]
    X_scaled = StandardScaler().fit_transform(X)

    # Isolation Forest
    iso = IsolationForest(contamination=CONTAMINATION, random_state=42)
    iso_pred = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    df.loc[valid_mask, "flag_ml_isoforest"] = iso_pred == -1

    # DBSCAN - points labeled -1 are treated as anomalies/noise
    dbscan = DBSCAN(eps=1.5, min_samples=5)
    db_pred = dbscan.fit_predict(X_scaled)
    df.loc[valid_mask, "flag_ml_dbscan"] = db_pred == -1

    # Local Outlier Factor
    lof = LocalOutlierFactor(n_neighbors=20, contamination=CONTAMINATION)
    lof_pred = lof.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    df.loc[valid_mask, "flag_ml_lof"] = lof_pred == -1

    df["flag_ml_any"] = df["flag_ml_isoforest"] | df["flag_ml_dbscan"] | df["flag_ml_lof"]

    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = load_data(engine)
    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers")

    all_results = []
    all_missing = []

    for ticker, group in df.groupby("ticker"):
        rule_df = rule_based_flags(group)
        ml_df = ml_based_flags(group)

        merged = rule_df.merge(
            ml_df[["date", "ticker", "flag_ml_isoforest", "flag_ml_dbscan", "flag_ml_lof", "flag_ml_any"]],
            on=["date", "ticker"],
            how="left",
        )
        merged["flag_any"] = merged["flag_rule_any"] | merged["flag_ml_any"].fillna(False)

        all_results.append(merged)
        all_missing.append(missing_days_report(group))

        rule_count = merged["flag_rule_any"].sum()
        ml_count = merged["flag_ml_any"].sum()
        overlap = (merged["flag_rule_any"] & merged["flag_ml_any"]).sum()
        logger.info(
            f"{ticker:<10} | Rule flags: {rule_count:>4} | ML flags: {ml_count:>4} | Overlap: {overlap:>3}"
        )

    combined = pd.concat(all_results, ignore_index=True)
    missing_combined = pd.concat(all_missing, ignore_index=True) if all_missing else pd.DataFrame()

    # Export only flagged rows (keeps file manageable and dashboard-ready)
    flagged = combined[combined["flag_any"]].copy()

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(EXPORT_PATH, index=False)
    combined.to_sql("anomaly_detail", engine, if_exists="replace", index=False)
    missing_combined.to_sql("missing_days", engine, if_exists="replace", index=False)

    # Summary table: per ticker, per method counts
    summary_rows = []
    for ticker, group in combined.groupby("ticker"):
        summary_rows.append({
            "ticker": ticker,
            "total_rows": len(group),
            "rule_spike_count": int(group["flag_rule_spike"].sum()),
            "rule_stale_count": int(group["flag_rule_stale"].sum()),
            "rule_duplicate_count": int(group["flag_rule_duplicate"].sum()),
            "rule_any_count": int(group["flag_rule_any"].sum()),
            "ml_isoforest_count": int(group["flag_ml_isoforest"].sum()),
            "ml_dbscan_count": int(group["flag_ml_dbscan"].sum()),
            "ml_lof_count": int(group["flag_ml_lof"].sum()),
            "ml_any_count": int(group["flag_ml_any"].fillna(False).sum()),
            "overlap_count": int((group["flag_rule_any"] & group["flag_ml_any"].fillna(False)).sum()),
            "missing_days_count": int((missing_combined["ticker"] == ticker).sum()) if not missing_combined.empty else 0,
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_EXPORT_PATH, index=False)
    summary.to_sql("anomaly_summary", engine, if_exists="replace", index=False)

    logger.info("=" * 70)
    logger.info(f"Total flagged rows (any method): {len(flagged)} / {len(combined)}")
    logger.info(f"Flagged rows saved to {EXPORT_PATH}")
    logger.info(f"Summary saved to {SUMMARY_EXPORT_PATH}")
    logger.info("Detail also saved to SQLite tables: anomaly_detail, missing_days, anomaly_summary")


if __name__ == "__main__":
    main()