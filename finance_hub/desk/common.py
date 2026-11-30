"""Shared helpers: cached Yahoo access and JSON-safe conversion."""

from __future__ import annotations

import datetime as _dt
import math
import threading
import time
from functools import wraps

import numpy as np
import pandas as pd

_CACHE: dict = {}
_LOCK = threading.Lock()


def ttl_cache(seconds: int, keep=None):
    """Small thread-safe TTL cache keyed on positional/keyword args.

    ``keep(value) -> bool`` decides whether a result is cached (failures are retried)."""

    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            key = (fn.__qualname__, args, tuple(sorted(kwargs.items())))
            now = time.time()
            with _LOCK:
                hit = _CACHE.get(key)
                if hit and now - hit[0] < seconds:
                    return hit[1]
            val = fn(*args, **kwargs)
            if keep is None or keep(val):
                with _LOCK:
                    _CACHE[key] = (now, val)
            return val

        return wrapper

    return deco


def norm(symbol: str) -> str:
    from server import normalize_ticker

    return normalize_ticker(symbol.strip())


def ticker(symbol: str):
    import yfinance as yf

    return yf.Ticker(norm(symbol))


def num(v, nd: int | None = None):
    """Float or None (handles NaN, numpy types, strings)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd) if nd is not None else f


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (pd.Timestamp,)):
        return None if pd.isna(o) else str(o.date()) if o == o.normalize() else str(o)
    if isinstance(o, (_dt.date, _dt.datetime)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return num(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is pd.NaT:
        return None
    return o


def frame_records(df: pd.DataFrame | None, limit: int | None = None) -> list[dict]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    d = df.reset_index()
    if limit:
        d = d.head(limit)
    return jsonable(d.to_dict(orient="records"))


def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


@ttl_cache(300)
def _download(symbols: tuple[str, ...], period: str) -> pd.DataFrame:
    import yfinance as yf

    syms = [norm(s) for s in symbols]
    raw = yf.download(syms, period=period, interval="1d", auto_adjust=True, progress=False,
                      group_by="column", threads=True)
    return raw if raw is not None else pd.DataFrame()


def _field(symbols: tuple[str, ...], period: str, field: str) -> pd.DataFrame:
    raw = _download(symbols, period)
    if raw.empty:
        return pd.DataFrame()
    syms = [norm(s) for s in symbols]
    px = raw[field] if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].rename(columns={field: syms[0]})
    px = px.copy()
    px.index = pd.to_datetime(px.index).tz_localize(None) if getattr(px.index, "tz", None) else pd.to_datetime(px.index)
    return px.rename(columns=dict(zip(syms, symbols))).sort_index()


def closes(symbols: tuple[str, ...], period: str = "5y") -> pd.DataFrame:
    """Adjusted daily closes for several symbols (one batched download, cached 5 min)."""
    return _field(symbols, period, "Close")


def opens(symbols: tuple[str, ...], period: str = "5y") -> pd.DataFrame:
    """Adjusted daily opens, same download as closes()."""
    return _field(symbols, period, "Open")


@ttl_cache(900)
def ohlcv(symbol: str, period: str = "5y") -> pd.DataFrame:
    df = ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df.dropna(subset=["close"])
