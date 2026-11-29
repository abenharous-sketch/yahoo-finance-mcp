"""Cross-sectional portfolio rotation (qlib-style): hold the top-N assets of a universe.

At every rebalance date, assets are ranked by momentum measured from ``lookback`` days
ago to ``skip`` days ago (skipping the last month avoids short-term reversal). The top
``top_n`` are held, equally weighted or weighted by inverse volatility. With
``abs_filter`` an asset must also have positive momentum, otherwise its slot is held in
cash (absolute/"dual" momentum, which cuts exposure in bear markets).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from . import backtest as bt

DEFAULT_GRID = {"lookback": [63, 126, 189, 252], "skip": [0, 21], "top_n": [1, 2, 3, 5]}


def closes(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Align closes on common dates (inner join: weekends of crypto are dropped)."""
    df = pd.concat({s: f["close"] for s, f in frames.items()}, axis=1, join="inner")
    return df.dropna()


def weights(
    px: pd.DataFrame,
    lookback: int = 126,
    skip: int = 21,
    top_n: int = 3,
    rebalance: int = 21,
    abs_filter: bool = True,
    weighting: str = "equal",
) -> pd.DataFrame:
    top_n = max(1, min(int(top_n), px.shape[1]))
    skip = min(int(skip), int(lookback) - 1)
    mom = px.shift(skip) / px.shift(lookback) - 1
    vol = px.pct_change().rolling(63, min_periods=20).std()
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for i in range(int(lookback), len(px), int(rebalance)):
        m = mom.iloc[i].dropna()
        picks = m.nlargest(top_n)
        if abs_filter:
            picks = picks[picks > 0]
        row = pd.Series(0.0, index=px.columns)
        if len(picks):
            if weighting == "inverse_vol":
                iv = 1 / vol.iloc[i][picks.index].replace(0, np.nan)
                iv = iv.fillna(iv.mean() if iv.notna().any() else 1.0)
                row[picks.index] = iv / iv.sum() * len(picks) / top_n
            else:
                row[picks.index] = 1.0 / top_n  # empty slots stay in cash
        w.iloc[i] = row
    return w.ffill().fillna(0.0)


def run(
    px: pd.DataFrame,
    params: dict | None = None,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    return_series: bool = False,
    **_,
) -> dict:
    params = dict(params or {})
    w = weights(px, **params)
    held = w.shift(1).fillna(0.0)  # decided at close, earns the next bar
    rets_assets = px.pct_change().fillna(0.0)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    rets = (held * rets_assets).sum(axis=1) - turnover * (fee_bps + slippage_bps) / 1e4
    bench = rets_assets.mean(axis=1)  # equal-weight buy & hold of the universe
    ppy = bt.periods_per_year(px.index)
    m = bt.metrics(rets)
    m.update(
        exposure=round(float(held.sum(axis=1).mean()), 4),
        turnover_per_year=round(float(turnover.mean() * ppy), 3),
        avg_holdings=round(float((held > 0).sum(axis=1)[held.sum(axis=1) > 0].mean() or 0), 2),
    )
    last = w.iloc[-1]
    res = {
        "params": params,
        "universe": list(px.columns),
        "metrics": m,
        "benchmark_equal_weight": bt.metrics(bench),
        "current_holdings": {k: round(float(v), 4) for k, v in last[last > 0].items()},
        "start": str(px.index[0].date()),
        "end": str(px.index[-1].date()),
    }
    if return_series:
        res["equity"] = (1 + rets).cumprod()
        res["benchmark_equity"] = (1 + bench).cumprod()
        res["returns"] = rets
    return res


def param_grid(grid: dict | None, n_assets: int) -> list[dict]:
    grid = dict(grid or DEFAULT_GRID)
    if "top_n" in grid:
        grid["top_n"] = sorted({min(int(t), n_assets) for t in grid["top_n"]})
    keys = list(grid)
    combos = [dict(zip(keys, c)) for c in itertools.product(*(grid[k] for k in keys))]
    return [c for c in combos if c.get("skip", 0) < c.get("lookback", 126)]


def optimize(px, grid=None, objective="sharpe", top=10, fixed: dict | None = None, **kw) -> dict:
    rows = []
    combos = param_grid(grid, px.shape[1])
    for p in combos:
        p = {**(fixed or {}), **p}
        rows.append({"params": p, **run(px, p, **kw)["metrics"]})
    rows.sort(key=lambda r: r[objective], reverse=True)
    return {"objective": objective, "tested": len(combos), "best": rows[0] if rows else None,
            "top": rows[:top]}


def walk_forward(px, grid=None, objective="sharpe", folds=5, train_ratio=0.7,
                 fixed: dict | None = None, **kw) -> dict:
    n = len(px)
    test_len = int(n * (1 - train_ratio) / folds)
    if test_len < 21:
        raise ValueError("Not enough data for walk-forward; use a longer period or fewer folds")
    first_test = n - test_len * folds
    windows, oos = [], []
    for f in range(folds):
        t0 = first_test + f * test_len
        t1 = t0 + test_len if f < folds - 1 else n
        train = px.iloc[t0 - first_test : t0]
        best = optimize(train, grid, objective, top=1, fixed=fixed, **kw)["best"]
        params = best["params"] if best else dict(fixed or {})
        seg = run(px.iloc[:t1], params, return_series=True, **kw)["returns"].iloc[t0:t1]
        oos.append(seg)
        sm = bt.metrics(seg)
        windows.append({
            "fold": f + 1,
            "train": [str(train.index[0].date()), str(train.index[-1].date())],
            "test": [str(px.index[t0].date()), str(px.index[t1 - 1].date())],
            "params": params,
            "in_sample": best[objective] if best else None,
            "out_of_sample": sm[objective],
            "oos_return": sm["total_return"],
        })
    oos_rets = pd.concat(oos)
    oos_m = bt.metrics(oos_rets)
    bench = bt.metrics(px.pct_change().fillna(0.0).mean(axis=1).loc[oos_rets.index])
    ins = [w["in_sample"] for w in windows if w["in_sample"] is not None]
    is_mean = float(np.mean(ins)) if ins else 0.0
    distinct = {tuple(sorted(w["params"].items())) for w in windows}
    eff = round(oos_m[objective] / is_mean, 3) if is_mean else None
    return {
        "universe": list(px.columns),
        "objective": objective,
        "windows": windows,
        "oos_metrics": oos_m,
        "oos_benchmark_equal_weight": bench,
        "walk_forward_efficiency": eff,
        "param_stability": round(1 - (len(distinct) - 1) / max(folds - 1, 1), 3),
        "recommended_params": windows[-1]["params"],
        "verdict": bt.verdict(eff, oos_m, bench),
        "oos_equity": (1 + oos_rets).cumprod(),
    }
