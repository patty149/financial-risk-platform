"""
Module 5c: ML Volatility Forecasting
----------------------------------------
Predicts next-day realized volatility (proxied by |next-day return|) using a
Random Forest trained on lagged return and volatility features. Benchmarked
against a naive "yesterday's volatility = today's forecast" baseline, since
that's the bar any real forecasting model needs to beat to be useful.

Uses a chronological train/test split (no shuffling) to avoid leaking future
information into the training set - standard practice for time series ML.

Run:
    python src/volatility_forecast_ml.py
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sqlalchemy import create_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "market_data.db"
EXPORT_DIR = Path(__file__).resolve().parent.parent / "exports"

N_LAGS = 5
ROLLING_WINDOWS = [5, 10, 20]
TRAIN_FRACTION = 0.8  # chronological split - first 80% train, last 20% test
RANDOM_SEED = 42


def load_data(engine) -> pd.DataFrame:
    df = pd.read_sql("SELECT date, ticker, asset_name, close, volume FROM market_data_cleaned", engine)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_features(group: pd.DataFrame) -> pd.DataFrame:
    df = group.copy()
    df["return"] = df["close"].pct_change()
    df["abs_return"] = df["return"].abs()
    df["volume_change"] = df["volume"].pct_change().replace([np.inf, -np.inf], np.nan)

    # FX pairs report volume=0 for every row (no centralized FX volume data), which makes
    # pct_change() NaN for every single row and would otherwise drop the whole ticker.
    # Same fix as Module 3 - treat "no real volume signal" as a neutral 0.
    if (df["volume"] == 0).all():
        df["volume_change"] = 0.0

    # Lagged returns - what the model gets to "see" as of day t
    for lag in range(1, N_LAGS + 1):
        df[f"return_lag{lag}"] = df["return"].shift(lag)

    # Rolling volatility features, computed up to day t (no leakage: rolling window ends at t)
    for window in ROLLING_WINDOWS:
        df[f"rolling_std_{window}d"] = df["return"].rolling(window).std()

    df["volume_change_lag1"] = df["volume_change"].shift(1)

    # Target: next day's realized volatility proxy
    df["target_next_day_abs_return"] = df["abs_return"].shift(-1)

    # Naive baseline forecast: "tomorrow's vol = today's 5-day rolling std"
    df["baseline_forecast"] = df["rolling_std_5d"]

    return df


def train_and_evaluate(df: pd.DataFrame, feature_cols: list) -> dict:
    df = df.dropna(subset=feature_cols + ["target_next_day_abs_return", "baseline_forecast"])

    split_idx = int(len(df) * TRAIN_FRACTION)
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]

    if len(train) < 100 or len(test) < 20:
        return None

    X_train, y_train = train[feature_cols], train["target_next_day_abs_return"]
    X_test, y_test = test[feature_cols], test["target_next_day_abs_return"]

    model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=RANDOM_SEED, n_jobs=-1)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    baseline_predictions = test["baseline_forecast"]

    model_mae = mean_absolute_error(y_test, predictions)
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)
    model_rmse = np.sqrt(mean_squared_error(y_test, predictions))
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_predictions))

    improvement_pct = ((baseline_mae - model_mae) / baseline_mae) * 100 if baseline_mae > 0 else np.nan

    importances = dict(zip(feature_cols, model.feature_importances_.round(4)))

    return {
        "test_size": len(test),
        "model_mae": round(model_mae, 6),
        "baseline_mae": round(baseline_mae, 6),
        "model_rmse": round(model_rmse, 6),
        "baseline_rmse": round(baseline_rmse, 6),
        "mae_improvement_pct": round(improvement_pct, 2),
        "beats_baseline": bool(model_mae < baseline_mae),
        "top_feature": max(importances, key=importances.get),
        "feature_importances": importances,
    }


def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = load_data(engine)
    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers")
    logger.info("Training Random Forest volatility forecaster per ticker (chronological 80/20 split)")

    feature_cols = (
        [f"return_lag{lag}" for lag in range(1, N_LAGS + 1)]
        + [f"rolling_std_{w}d" for w in ROLLING_WINDOWS]
        + ["volume_change_lag1"]
    )

    results = []
    for ticker, group in df.groupby("ticker"):
        feat_df = build_features(group)
        result = train_and_evaluate(feat_df, feature_cols)
        if result is None:
            logger.warning(f"{ticker}: not enough clean data to train/test reliably. Skipping.")
            continue

        result["ticker"] = ticker
        result["asset_name"] = group["asset_name"].iloc[0]
        results.append(result)

        logger.info(
            f"{ticker:<10} | Model MAE: {result['model_mae']:.5f} | Baseline MAE: {result['baseline_mae']:.5f} | "
            f"Improvement: {result['mae_improvement_pct']:>6.2f}% | Beats baseline: {result['beats_baseline']} | "
            f"Top feature: {result['top_feature']}"
        )

    results_df = pd.DataFrame(results)
    export_cols = [c for c in results_df.columns if c != "feature_importances"]

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_df[export_cols].to_csv(EXPORT_DIR / "ml_volatility_forecast_results.csv", index=False)
    results_df[export_cols].to_sql("ml_volatility_forecast_results", engine, if_exists="replace", index=False)

    beat_count = results_df["beats_baseline"].sum()
    logger.info("=" * 100)
    logger.info(f"SUMMARY: Model beat the naive baseline for {beat_count}/{len(results_df)} tickers")
    logger.info(f"Average MAE improvement: {results_df['mae_improvement_pct'].mean():.2f}%")
    logger.info("=" * 100)
    logger.info(f"Results saved to {EXPORT_DIR / 'ml_volatility_forecast_results.csv'}")
    logger.info("Also saved to SQLite table: ml_volatility_forecast_results")


if __name__ == "__main__":
    main()