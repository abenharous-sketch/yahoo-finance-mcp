"""Cross-sectional factor ranking of a universe (inspired by microsoft/qlib Alpha factors).

For each symbol: multi-horizon momentum, 12-1 momentum, volatility, risk-adjusted
return, drawdown, trend and RSI. A composite z-score ranks the universe.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import indicators as ind

# factor -> weight in the composite (sign: + = higher is better)
WEIGHTS = {
    "mom_3m": 0.15,
    "mom_6m": 0.2,
    "mom_12_1": 0.25,
    "sharpe_1y": 0.2,
    "vol_1y": -0.1,
    "max_dd_1y": 0.1,  # drawdown is negative, so higher (closer to 0) is better
}


def factor_row(df: pd.DataFrame) -> dict:
    c = df["close"]
    r = c.pct_change().dropna()
    last = c.iloc[-1]

    def mom(n):
        return float(last / c.iloc[-n - 1] - 1) if len(c) > n else np.nan

    y = r.tail(252)
    eq = (1 + y).cumprod()
    vol = float(y.std() * math.sqrt(252)) if len(y) > 20 else np.nan
    return {
        "close": float(last),
        "mom_1m": mom(21),
        "mom_3m": mom(63),
        "mom_6m": mom(126),
        "mom_12_1": float(c.iloc[-22] / c.iloc[-253] - 1) if len(c) > 253 else np.nan,
        "vol_1y": vol,
        "sharpe_1y": float(y.mean() * 252 / vol) if vol and vol > 0 else np.nan,
        "max_dd_1y": float((eq / eq.cummax() - 1).min()) if len(eq) else np.nan,
        "rsi14": float(ind.rsi(c).iloc[-1]),
        "above_sma200": bool(last > ind.sma(c, 200).iloc[-1]) if len(c) >= 200 else None,
    }


def rank(frames: dict[str, pd.DataFrame], weights: dict | None = None) -> list[dict]:
    weights = weights or WEIGHTS
    table = pd.DataFrame({s: factor_row(df) for s, df in frames.items()}).T
    score = pd.Series(0.0, index=table.index)
    for f, w in weights.items():
        col = pd.to_numeric(table[f], errors="coerce")
        sd = col.std()
        z = (col - col.mean()) / sd if sd and sd > 0 else col * 0
        score += w * z.fillna(0)
    table["score"] = score
    table = table.sort_values("score", ascending=False)
    table["rank"] = range(1, len(table) + 1)
    out = []
    for sym, row in table.iterrows():
        d = {"symbol": sym}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                d[k] = None if pd.isna(v) else round(float(v), 4)
            else:
                d[k] = v
        out.append(d)
    return out


def correlation(frames: dict[str, pd.DataFrame], lookback: int = 252) -> dict:
    rets = pd.DataFrame({s: df["close"].pct_change() for s, df in frames.items()}).tail(lookback)
    return rets.corr().round(3).to_dict()
