"""Backtesting and strategy calibration.

- ``run``          : one backtest (fees, slippage, stop-loss/take-profit, vol targeting).
- ``optimize``     : grid search of strategy parameters (in-sample, like freqtrade hyperopt).
- ``walk_forward`` : rolling in-sample optimisation + out-of-sample test, the honest
                     way to calibrate without overfitting.
- ``monte_carlo``  : bootstrap of trade returns to see the range of outcomes.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from .strategies import GRIDS, signal

OBJECTIVES = ("sharpe", "sortino", "calmar", "cagr", "total_return")


def periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return 252.0
    step = pd.Series(index).diff().median().total_seconds()
    if step >= 6 * 86400:  # weekly or more
        return 365.25 * 86400 / step
    # daily bars: equities ~252, crypto ~365
    per_day = 86400 / step
    days_per_year = 365.0 if (index.dayofweek >= 5).any() else 252.0
    return days_per_year * max(per_day, 1.0)


def _apply_stops(df: pd.DataFrame, pos: pd.Series, sl: float | None, tp: float | None) -> pd.Series:
    """Force flat after a stop-loss / take-profit until the signal resets to 0."""
    if not sl and not tp:
        return pos
    close = df["close"].to_numpy()
    raw = pos.to_numpy()
    out = np.zeros_like(raw)
    entry = None
    blocked = False
    for i in range(len(raw)):
        want = raw[i]
        if want == 0:
            blocked, entry = False, None
        if blocked or want == 0:
            out[i] = 0
            continue
        if entry is None:
            entry = close[i]
        ret = close[i] / entry - 1
        if (sl and ret <= -sl) or (tp and ret >= tp):
            out[i], blocked, entry = 0, True, None
            continue
        out[i] = want
    return pd.Series(out, index=pos.index)


def _trades(pos: pd.Series, rets: pd.Series) -> list[float]:
    trades, cur, in_trade = [], 1.0, False
    for p, r in zip(pos.to_numpy(), rets.to_numpy()):
        if p != 0:
            cur *= 1 + r
            in_trade = True
        elif in_trade:
            trades.append(cur - 1)
            cur, in_trade = 1.0, False
    if in_trade:
        trades.append(cur - 1)
    return trades


def metrics(rets: pd.Series, pos: pd.Series | None = None) -> dict:
    rets = rets.fillna(0.0)
    n = len(rets)
    ppy = periods_per_year(rets.index)
    equity = (1 + rets).cumprod()
    total = float(equity.iloc[-1] - 1) if n else 0.0
    years = n / ppy if n else 0
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
    vol = float(rets.std() * math.sqrt(ppy))
    downside = float(rets[rets < 0].std() * math.sqrt(ppy)) if (rets < 0).any() else 0.0
    mean = float(rets.mean() * ppy)
    dd = equity / equity.cummax() - 1
    mdd = float(dd.min()) if n else 0.0
    out = {
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": mean / vol if vol > 0 else 0.0,
        "sortino": mean / downside if downside > 0 else 0.0,
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else 0.0,
        "bars": n,
    }
    if pos is not None:
        tr = _trades(pos, rets)
        wins = [t for t in tr if t > 0]
        losses = [t for t in tr if t <= 0]
        out.update(
            trades=len(tr),
            win_rate=len(wins) / len(tr) if tr else 0.0,
            avg_trade=float(np.mean(tr)) if tr else 0.0,
            profit_factor=float(sum(wins) / abs(sum(losses))) if losses and sum(losses) else None,
            exposure=float((pos != 0).mean()),
        )
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def run(
    df: pd.DataFrame,
    strategy: str,
    params: dict | None = None,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    vol_target: float | None = None,
    allow_short: bool = False,
    return_series: bool = False,
) -> dict:
    """Backtest one strategy. Costs in basis points per unit of turnover."""
    target = signal(df, strategy, params)
    if not allow_short:
        target = target.clip(lower=0)
    target = _apply_stops(df, target, stop_loss, take_profit)
    asset = df["close"].pct_change().fillna(0.0)
    if vol_target:
        realised = asset.rolling(20).std() * math.sqrt(periods_per_year(df.index))
        target = target * (vol_target / realised).clip(upper=1.0).fillna(0.0)
    pos = target.shift(1).fillna(0.0)  # trade on next bar: no look-ahead
    cost = pos.diff().abs().fillna(pos.abs()) * (fee_bps + slippage_bps) / 1e4
    rets = pos * asset - cost
    res = {
        "strategy": strategy,
        "params": params or {},
        "metrics": metrics(rets, pos),
        "benchmark": metrics(asset),
        "start": str(df.index[0].date()),
        "end": str(df.index[-1].date()),
    }
    if return_series:
        res["equity"] = (1 + rets).cumprod()
        res["benchmark_equity"] = (1 + asset).cumprod()
        res["position"] = pos
    return res


def param_grid(strategy: str, grid: dict | None = None) -> list[dict]:
    grid = grid or GRIDS.get(strategy, {})
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def optimize(
    df: pd.DataFrame,
    strategy: str,
    grid: dict | None = None,
    objective: str = "sharpe",
    min_trades: int = 3,
    top: int = 10,
    **kw,
) -> dict:
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    rows = []
    for p in param_grid(strategy, grid):
        m = run(df, strategy, p, **kw)["metrics"]
        if strategy != "buy_hold" and m.get("trades", 0) < min_trades:
            continue
        rows.append({"params": p, **m})
    rows.sort(key=lambda r: r[objective], reverse=True)
    return {
        "strategy": strategy,
        "objective": objective,
        "tested": len(param_grid(strategy, grid)),
        "valid": len(rows),
        "best": rows[0] if rows else None,
        "top": rows[:top],
    }


def walk_forward(
    df: pd.DataFrame,
    strategy: str,
    grid: dict | None = None,
    objective: str = "sharpe",
    folds: int = 5,
    train_ratio: float = 0.7,
    min_trades: int = 2,
    **kw,
) -> dict:
    """Rolling walk-forward: optimise on a train window, evaluate on the next test slice.

    Warm-up bars before each test slice are included when computing signals so
    that long-lookback indicators are defined, but only test-slice returns count.
    """
    n = len(df)
    test_len = int(n * (1 - train_ratio) / folds)
    if test_len < 20:
        raise ValueError("Not enough data for walk-forward; use a longer period or fewer folds")
    first_test = n - test_len * folds
    windows, oos = [], []
    for f in range(folds):
        t0 = first_test + f * test_len
        t1 = t0 + test_len if f < folds - 1 else n
        train = df.iloc[max(0, t0 - first_test) : t0]
        opt = optimize(train, strategy, grid, objective, min_trades=min_trades, top=1, **kw)
        best = opt["best"]
        params = best["params"] if best else {}
        full = run(df.iloc[:t1], strategy, params, return_series=True, **kw)
        eq = full["equity"]
        seg = eq.pct_change().iloc[t0:t1]
        oos.append(seg)
        windows.append(
            {
                "fold": f + 1,
                "train": [str(train.index[0].date()), str(train.index[-1].date())],
                "test": [str(df.index[t0].date()), str(df.index[t1 - 1].date())],
                "params": params,
                "in_sample": best[objective] if best else None,
                "out_of_sample": metrics(seg)[objective],
                "oos_return": metrics(seg)["total_return"],
            }
        )
    oos_rets = pd.concat(oos)
    oos_m = metrics(oos_rets)
    bench = metrics(df["close"].pct_change().fillna(0.0).loc[oos_rets.index])
    ins = [w["in_sample"] for w in windows if w["in_sample"] is not None]
    is_mean = float(np.mean(ins)) if ins else 0.0
    distinct = {tuple(sorted(w["params"].items())) for w in windows}
    eff = round(oos_m[objective] / is_mean, 3) if is_mean else None
    return {
        "strategy": strategy,
        "objective": objective,
        "windows": windows,
        "oos_metrics": oos_m,
        "oos_benchmark": bench,
        "walk_forward_efficiency": eff,
        "verdict": verdict(eff, oos_m, bench),
        "param_stability": round(1 - (len(distinct) - 1) / max(folds - 1, 1), 3),
        "recommended_params": windows[-1]["params"],
        "oos_equity": (1 + oos_rets).cumprod(),
    }


def verdict(efficiency: float | None, oos: dict, benchmark: dict | None = None) -> str:
    """Plain verdict on a walk-forward result."""
    if efficiency is None or efficiency < 0.5 or oos["sharpe"] <= 0:
        return "fragile (likely overfit)"
    if benchmark and oos["sharpe"] < benchmark["sharpe"]:
        return "robust but does not beat buy & hold on risk-adjusted basis"
    return "robust"


def monte_carlo(trade_returns: list[float], runs: int = 2000, seed: int = 7) -> dict:
    if not trade_returns:
        return {"runs": 0}
    rng = np.random.default_rng(seed)
    arr = np.asarray(trade_returns)
    finals, mdds = [], []
    for _ in range(runs):
        eq = np.cumprod(1 + rng.choice(arr, size=len(arr), replace=True))
        finals.append(eq[-1] - 1)
        mdds.append((eq / np.maximum.accumulate(eq) - 1).min())
    q = lambda a, p: round(float(np.percentile(a, p)), 4)  # noqa: E731
    return {
        "runs": runs,
        "trades": len(arr),
        "final_return": {"p5": q(finals, 5), "p50": q(finals, 50), "p95": q(finals, 95)},
        "max_drawdown": {"p5": q(mdds, 5), "p50": q(mdds, 50), "p95": q(mdds, 95)},
        "prob_loss": round(float(np.mean(np.asarray(finals) < 0)), 4),
    }


def trade_list(res: dict) -> list[float]:
    """Trade returns of a ``run(..., return_series=True)`` result."""
    eq = res["equity"]
    return _trades(res["position"], eq.pct_change().fillna(eq.iloc[0] - 1))


def compare(df: pd.DataFrame, objective: str = "sharpe", **kw) -> list[dict]:
    """Optimise every built-in strategy and rank them (in-sample)."""
    out = []
    for s in GRIDS:
        o = optimize(df, s, objective=objective, top=1, **kw)
        if o["best"]:
            out.append({"strategy": s, **o["best"]})
    return sorted(out, key=lambda r: r[objective], reverse=True)
