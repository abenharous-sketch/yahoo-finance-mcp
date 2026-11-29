"""Trading strategies as functions: OHLCV DataFrame + params -> target position.

Each strategy returns a Series of target exposure in [-1, 1] computed from data
available at the bar close. The backtester applies it on the *next* bar, so
there is no look-ahead. ``GRIDS`` holds the default calibration search space.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import indicators as ind


def _hold(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Stateful long position: 1 from an entry signal until an exit signal."""
    state = pd.Series(np.nan, index=entry.index)
    state[entry.fillna(False)] = 1.0
    state[exit_.fillna(False) & ~entry.fillna(False)] = 0.0
    return state.ffill().fillna(0.0)


def buy_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


def sma_cross(df: pd.DataFrame, fast: int = 20, slow: int = 100) -> pd.Series:
    if fast >= slow:
        return pd.Series(0.0, index=df.index)
    c = df["close"]
    return (ind.sma(c, fast) > ind.sma(c, slow)).astype(float)


def ema_cross(df: pd.DataFrame, fast: int = 12, slow: int = 50) -> pd.Series:
    if fast >= slow:
        return pd.Series(0.0, index=df.index)
    c = df["close"]
    return (ind.ema(c, fast) > ind.ema(c, slow)).astype(float)


def macd_trend(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    if fast >= slow:
        return pd.Series(0.0, index=df.index)
    m = ind.macd(df["close"], fast, slow, signal)
    return (m["macd"] > m["signal"]).astype(float)


def rsi_reversion(df: pd.DataFrame, period: int = 14, low: float = 30, high: float = 70) -> pd.Series:
    r = ind.rsi(df["close"], period)
    return _hold(r < low, r > high)


def bollinger_reversion(df: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    b = ind.bollinger(df["close"], n, k)
    c = df["close"]
    return _hold(c < b["lower"], c > b["mid"])


def donchian_breakout(df: pd.DataFrame, entry: int = 55, exit: int = 20) -> pd.Series:
    up = df["high"].rolling(entry).max().shift()
    lo = df["low"].rolling(exit).min().shift()
    return _hold(df["close"] > up, df["close"] < lo)


def momentum(df: pd.DataFrame, lookback: int = 126, threshold: float = 0.0) -> pd.Series:
    return (df["close"].pct_change(lookback) > threshold).astype(float)


STRATEGIES: dict[str, Callable[..., pd.Series]] = {
    "buy_hold": buy_hold,
    "sma_cross": sma_cross,
    "ema_cross": ema_cross,
    "macd_trend": macd_trend,
    "rsi_reversion": rsi_reversion,
    "bollinger_reversion": bollinger_reversion,
    "donchian_breakout": donchian_breakout,
    "momentum": momentum,
}

GRIDS: dict[str, dict[str, list]] = {
    "buy_hold": {},
    "sma_cross": {"fast": [5, 10, 20, 30, 50], "slow": [50, 100, 150, 200]},
    "ema_cross": {"fast": [5, 8, 12, 20, 26], "slow": [30, 50, 100, 150]},
    "macd_trend": {"fast": [8, 12, 16], "slow": [21, 26, 34], "signal": [5, 9, 12]},
    "rsi_reversion": {"period": [2, 5, 14], "low": [10, 20, 30], "high": [55, 70, 80]},
    "bollinger_reversion": {"n": [10, 20, 30], "k": [1.5, 2.0, 2.5]},
    "donchian_breakout": {"entry": [20, 40, 55, 100], "exit": [10, 20, 40]},
    "momentum": {"lookback": [21, 63, 126, 252], "threshold": [0.0, 0.05, 0.1]},
}

DESCRIPTIONS = {
    "buy_hold": "Always invested (benchmark).",
    "sma_cross": "Long when fast SMA > slow SMA (trend following).",
    "ema_cross": "Long when fast EMA > slow EMA (trend following).",
    "macd_trend": "Long when MACD line > signal line.",
    "rsi_reversion": "Buy when RSI < low, sell when RSI > high (mean reversion).",
    "bollinger_reversion": "Buy below lower band, sell back at middle band.",
    "donchian_breakout": "Turtle breakout: buy N-day high, exit M-day low.",
    "momentum": "Long when trailing return over lookback > threshold.",
}


def signal(df: pd.DataFrame, strategy: str, params: dict | None = None) -> pd.Series:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from {list(STRATEGIES)}")
    return STRATEGIES[strategy](df, **(params or {})).reindex(df.index).fillna(0.0)
