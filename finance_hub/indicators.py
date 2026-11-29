"""Technical indicators (pure pandas, no TA-Lib needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(up.notna())


def macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(s, fast) - ema(s, slow)
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(s: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(s, n)
    sd = s.rolling(n, min_periods=n).std()
    return pd.DataFrame({"mid": mid, "upper": mid + k * sd, "lower": mid - k * sd})


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def donchian(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {"upper": df["high"].rolling(n).max(), "lower": df["low"].rolling(n).min()}
    )


def snapshot(df: pd.DataFrame) -> dict:
    """Latest values of the main indicators, for a quick read of an asset."""
    c = df["close"]
    m = macd(c).iloc[-1]
    b = bollinger(c).iloc[-1]
    last = float(c.iloc[-1])

    def f(x):
        return None if pd.isna(x) else round(float(x), 4)

    return {
        "date": str(df.index[-1].date()),
        "close": f(last),
        "sma50": f(sma(c, 50).iloc[-1]),
        "sma200": f(sma(c, 200).iloc[-1]),
        "rsi14": f(rsi(c).iloc[-1]),
        "macd": f(m["macd"]),
        "macd_signal": f(m["signal"]),
        "bb_upper": f(b["upper"]),
        "bb_lower": f(b["lower"]),
        "atr14_pct": f(atr(df).iloc[-1] / last * 100),
        "dist_52w_high_pct": f((last / c.tail(252).max() - 1) * 100),
        "trend": "up" if sma(c, 50).iloc[-1] > sma(c, 200).iloc[-1] else "down",
    }
