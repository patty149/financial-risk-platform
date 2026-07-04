"""
Module 1: Data Collection / Ingestion
---------------------------------------
Pulls daily OHLCV data for a fixed universe of assets via yfinance
and stores it in a local SQLite database.

Run:
    python src/ingestion.py
"""

import logging
from pathlib import Path
from datetime import datetime, UTC

import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Ticker -> friendly name (used later for dashboards/reporting)
TICKERS = {
    "SPY": "S&P500 ETF",
    "GLD": "Gold ETF",
    "USO": "Oil ETF",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "JPM": "JPMorgan",
    "TSLA": "Tesla",
    "USDINR=X": "USD-INR",
    "EURUSD=X": "EUR-USD",
}

START_DATE = "2019-01-01"   # ~6+ years of history, enough for vol/VaR/backtesting
END_DATE = None              # None = up to today

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "market_data.db"
TABLE_NAME = "market_data"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def fetch_ticker_data(ticker: str, name: str) -> pd.DataFrame:
    """Fetch OHLCV data for a single ticker and shape it into our schema."""
    logger.info(f"Fetching {ticker} ({name})...")

    df = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        progress=False,
        auto_adjust=False,
    )

    if df.empty:
        logger.warning(f"No data returned for {ticker}. Skipping.")
        return pd.DataFrame()

    # yfinance can return MultiIndex columns for some calls - flatten if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df = df.rename(columns={
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    keep_cols = ["date", "open", "high", "low", "close", "volume"]
    df = df[keep_cols]

    df["ticker"] = ticker
    df["asset_name"] = name
    df["ingested_at"] = datetime.now(UTC).isoformat()

    logger.info(f"  -> {len(df)} rows fetched for {ticker}")
    return df


def load_to_sqlite(df: pd.DataFrame, engine) -> None:
    """Append-or-replace logic: remove existing rows for these tickers/dates, then insert fresh."""
    if df.empty:
        return

    tickers_in_batch = df["ticker"].unique().tolist()

    with engine.begin() as conn:
        # Create table if it doesn't exist yet (first run)
        df.head(0).to_sql(TABLE_NAME, conn, if_exists="append", index=False)

        # Delete existing rows for these tickers so re-runs don't duplicate data
        placeholders = ",".join([f"'{t}'" for t in tickers_in_batch])
        conn.exec_driver_sql(f"DELETE FROM {TABLE_NAME} WHERE ticker IN ({placeholders})")

    df.to_sql(TABLE_NAME, engine, if_exists="append", index=False)


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{DB_PATH}")

    logger.info(f"Starting ingestion for {len(TICKERS)} tickers...")
    logger.info(f"Database location: {DB_PATH}")

    all_frames = []
    failures = []

    for ticker, name in TICKERS.items():
        try:
            df = fetch_ticker_data(ticker, name)
            if not df.empty:
                all_frames.append(df)
            else:
                failures.append(ticker)
        except Exception as e:
            logger.error(f"Failed to fetch {ticker}: {e}")
            failures.append(ticker)

    if not all_frames:
        logger.error("No data fetched for any ticker. Exiting without writing to DB.")
        return

    combined = pd.concat(all_frames, ignore_index=True)
    load_to_sqlite(combined, engine)

    logger.info("=" * 60)
    logger.info(f"Ingestion complete. Total rows written: {len(combined)}")
    logger.info(f"Tickers succeeded: {[t for t in TICKERS if t not in failures]}")
    if failures:
        logger.warning(f"Tickers failed: {failures}")
    logger.info(f"Data stored in table '{TABLE_NAME}' at {DB_PATH}")


if __name__ == "__main__":
    main()