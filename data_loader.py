"""Data fetching, Parquet caching, resampling, and transform utilities."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_TICKERS = ["SPY", "QQQ"]
DATA_DIR = Path(__file__).resolve().parent / "data"
PRICES_PATH = DATA_DIR / "prices.parquet"

_INTERVAL_RULE = {
    "1d": None,
    "1w": "W-FRI",
    "1mo": "ME",
}


def fetch_daily_ohlcv(tickers: list[str]) -> pd.DataFrame:
    """Download maximum available daily OHLCV data for the given tickers."""
    clean_tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not clean_tickers:
        raise ValueError("At least one ticker must be provided.")

    raw = yf.download(
        tickers=clean_tickers,
        period="max",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError(f"No data returned from yfinance for {clean_tickers}.")

    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        for ticker in clean_tickers:
            if ticker not in raw.columns.get_level_values(0):
                continue
            sub = raw[ticker].copy()
            sub = _normalize_ohlcv_frame(sub, ticker)
            frames.append(sub)
    else:
        frames.append(_normalize_ohlcv_frame(raw.copy(), clean_tickers[0]))

    if not frames:
        raise RuntimeError(f"Failed to parse OHLCV columns for {clean_tickers}.")

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    return out


def _normalize_ohlcv_frame(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize yfinance single-ticker OHLCV frame into standard schema."""
    df = df.rename(columns={c: str(c).lower() for c in df.columns})
    df = df.dropna(subset=["close"]).copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df["date"] = idx
    df["ticker"] = ticker
    cols = ["date", "ticker", "open", "high", "low", "close", "volume"]
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
    return df[cols].reset_index(drop=True)


def load_or_fetch_prices(
    tickers: list[str] = DEFAULT_TICKERS,
    force_refresh: bool = False,
    path: Path = PRICES_PATH,
) -> pd.DataFrame:
    """Load daily OHLCV from Parquet cache or fetch missing/all tickers."""
    requested = [t.strip().upper() for t in tickers if t.strip()]
    path.parent.mkdir(parents=True, exist_ok=True)

    if not force_refresh and path.exists():
        cached = pd.read_parquet(path)
        cached["date"] = pd.to_datetime(cached["date"])
        existing = set(cached["ticker"].unique())
        missing = [t for t in requested if t not in existing]
        if not missing:
            return cached[cached["ticker"].isin(requested)].sort_values(["ticker", "date"]).reset_index(drop=True)
        fetched_missing = fetch_daily_ohlcv(missing)
        combined = pd.concat([cached, fetched_missing], ignore_index=True)
        combined = combined.drop_duplicates(subset=["ticker", "date"], keep="last")
        combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)
        combined.to_parquet(path, index=False)
        return combined[combined["ticker"].isin(requested)].reset_index(drop=True)

    fresh = fetch_daily_ohlcv(requested)
    if path.exists():
        cached = pd.read_parquet(path)
        cached["date"] = pd.to_datetime(cached["date"])
        others = cached[~cached["ticker"].isin(requested)]
        fresh = pd.concat([others, fresh], ignore_index=True)
        fresh = fresh.sort_values(["ticker", "date"]).reset_index(drop=True)
    fresh.to_parquet(path, index=False)
    return fresh[fresh["ticker"].isin(requested)].reset_index(drop=True)


def prepare_series(
    df: pd.DataFrame,
    ticker: str,
    interval: str = "1mo",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filter ticker/date range, resample to target interval, and add log transforms."""
    if interval not in _INTERVAL_RULE:
        raise ValueError(f"Unsupported interval '{interval}'. Choose from {list(_INTERVAL_RULE)}.")

    sub = df[df["ticker"] == ticker.upper()].copy()
    if sub.empty:
        raise ValueError(f"No data found for ticker '{ticker}'.")

    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").set_index("date")

    max_date = sub.index.max()
    end_ts = pd.to_datetime(end_date) if end_date is not None else max_date
    start_ts = pd.to_datetime(start_date) if start_date is not None else (end_ts - pd.DateOffset(years=30))
    sub = sub.loc[(sub.index >= start_ts) & (sub.index <= end_ts)]

    if sub.empty:
        raise ValueError(f"No data in range {start_ts.date()} to {end_ts.date()} for {ticker}.")

    rule = _INTERVAL_RULE[interval]
    if rule is not None:
        sub = sub.resample(rule).agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        sub = sub.dropna(subset=["close"])

    sub = sub.reset_index()
    sub["ticker"] = ticker.upper()
    sub["log_close"] = np.log(sub["close"].astype(float))
    sub["log_return"] = sub["log_close"].diff().fillna(0.0)
    return sub[["date", "ticker", "open", "high", "low", "close", "volume", "log_close", "log_return"]]
