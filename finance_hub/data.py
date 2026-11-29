"""Market data access: Yahoo Finance (yfinance), crypto exchanges (ccxt), OpenBB.

Every loader returns a DataFrame indexed by timestamp with lowercase columns
``open, high, low, close, volume``.
"""

from __future__ import annotations

import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]

_PERIOD_DAYS = {"1mo": 31, "3mo": 92, "6mo": 183, "1y": 366, "2y": 731, "5y": 1827, "10y": 3653}


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.lower)
    df = df[[c for c in OHLCV if c in df.columns]].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df.sort_index()


def yahoo_ohlcv(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    import yfinance as yf

    from server import normalize_ticker  # reuse the repo's ticker normalisation

    df = yf.Ticker(normalize_ticker(symbol)).history(
        period=period, interval=interval, auto_adjust=True
    )
    if df.empty:
        raise ValueError(f"No Yahoo data for {symbol!r}")
    return _clean(df)


def ccxt_exchange(exchange: str = "binance"):
    import ccxt

    if not hasattr(ccxt, exchange):
        raise ValueError(f"Unknown ccxt exchange {exchange!r}")
    return getattr(ccxt, exchange)({"enableRateLimit": True})


def crypto_ohlcv(
    symbol: str, exchange: str = "binance", timeframe: str = "1d", period: str = "2y"
) -> pd.DataFrame:
    ex = ccxt_exchange(exchange)
    days = _PERIOD_DAYS.get(period, 731)
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    since = ex.milliseconds() - days * 86_400_000
    rows: list = []
    while since < ex.milliseconds():
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + tf_ms
        if len(batch) < 2:
            break
    if not rows:
        raise ValueError(f"No {exchange} data for {symbol!r}")
    df = pd.DataFrame(rows, columns=["ts", *OHLCV]).drop_duplicates("ts")
    df.index = pd.to_datetime(df.pop("ts"), unit="ms")
    return _clean(df)


def openbb_ohlcv(symbol: str, period: str = "2y", provider: str = "yfinance") -> pd.DataFrame:
    try:
        from openbb import obb
    except ImportError as e:  # pragma: no cover - optional
        raise RuntimeError("OpenBB not installed: run `uv sync --extra openbb`") from e
    start = (pd.Timestamp.today() - pd.Timedelta(days=_PERIOD_DAYS.get(period, 731))).date()
    res = obb.equity.price.historical(symbol, start_date=str(start), provider=provider)
    return _clean(res.to_df())


def load(
    symbol: str,
    source: str = "yahoo",
    period: str = "2y",
    interval: str = "1d",
    exchange: str = "binance",
) -> pd.DataFrame:
    """Load OHLCV. ``source``: yahoo | crypto (ccxt) | openbb."""
    if source == "yahoo":
        return yahoo_ohlcv(symbol, period, interval)
    if source == "crypto":
        return crypto_ohlcv(symbol, exchange, interval, period)
    if source == "openbb":
        return openbb_ohlcv(symbol, period)
    raise ValueError(f"Unknown source {source!r} (yahoo|crypto|openbb)")


def crypto_ticker(symbol: str, exchange: str = "binance") -> dict:
    t = ccxt_exchange(exchange).fetch_ticker(symbol)
    keys = ["symbol", "last", "bid", "ask", "high", "low", "baseVolume", "quoteVolume",
            "percentage", "datetime"]
    return {k: t.get(k) for k in keys}


def crypto_order_book(symbol: str, exchange: str = "binance", depth: int = 20) -> dict:
    ob = ccxt_exchange(exchange).fetch_order_book(symbol, limit=depth)
    bids, asks = ob["bids"][:depth], ob["asks"][:depth]
    spread = (asks[0][0] - bids[0][0]) if bids and asks else None
    return {
        "symbol": symbol,
        "bids": bids,
        "asks": asks,
        "spread": spread,
        "bid_depth": sum(b[1] for b in bids),
        "ask_depth": sum(a[1] for a in asks),
    }


def crypto_exchanges() -> list[str]:
    import ccxt

    return list(ccxt.exchanges)
