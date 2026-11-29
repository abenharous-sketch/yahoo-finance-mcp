"""JSON-friendly service layer shared by the MCP tools and the web dashboard."""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from . import backtest as bt
from . import catalog as cat
from . import data, factors, indicators
from .strategies import DESCRIPTIONS, GRIDS


def _parse(obj):
    if obj is None or obj == "":
        return None
    return json.loads(obj) if isinstance(obj, str) else obj


@lru_cache(maxsize=128)
def _load_cached(symbol, source, period, interval, exchange, _bucket):
    return data.load(symbol, source, period, interval, exchange)


def load(symbol: str, source="yahoo", period="5y", interval="1d", exchange="binance"):
    bucket = pd.Timestamp.now().floor("15min")  # cache for 15 minutes
    return _load_cached(symbol.strip(), source, period, interval, exchange, bucket)


def _series(s: pd.Series, max_points: int = 600) -> dict:
    step = max(1, len(s) // max_points)
    s = s.iloc[::step]
    return {"dates": [str(d.date()) for d in s.index], "values": [None if pd.isna(v) else round(float(v), 5) for v in s]}


def list_strategies() -> list[dict]:
    return [{"name": k, "description": DESCRIPTIONS[k], "default_grid": GRIDS[k]} for k in GRIDS]


def snapshot(symbol, source="yahoo", period="2y", interval="1d", exchange="binance") -> dict:
    df = load(symbol, source, period, interval, exchange)
    return {"symbol": symbol, **indicators.snapshot(df)}


def history(symbol, source="yahoo", period="2y", interval="1d", exchange="binance") -> dict:
    df = load(symbol, source, period, interval, exchange)
    c = df["close"]
    return {
        "symbol": symbol,
        "close": _series(c),
        "sma50": _series(indicators.sma(c, 50)),
        "sma200": _series(indicators.sma(c, 200)),
        "rsi": _series(indicators.rsi(c)),
        "snapshot": indicators.snapshot(df),
    }


def _cost_kw(kw: dict) -> dict:
    keys = ("fee_bps", "slippage_bps", "stop_loss", "take_profit", "vol_target", "allow_short")
    return {k: kw[k] for k in keys if kw.get(k) not in (None, "")}


def backtest(symbol, strategy, params=None, source="yahoo", period="5y", interval="1d",
             exchange="binance", monte_carlo=True, **kw) -> dict:
    df = load(symbol, source, period, interval, exchange)
    res = bt.run(df, strategy, _parse(params), return_series=True, **_cost_kw(kw))
    out = {k: v for k, v in res.items() if k not in ("equity", "benchmark_equity", "position")}
    out["symbol"] = symbol
    out["equity"] = _series(res["equity"])
    out["benchmark_equity"] = _series(res["benchmark_equity"])
    if monte_carlo:
        out["monte_carlo"] = bt.monte_carlo(bt.trade_list(res))
    return out


def optimize(symbol, strategy, grid=None, objective="sharpe", source="yahoo", period="5y",
             interval="1d", exchange="binance", top=10, **kw) -> dict:
    df = load(symbol, source, period, interval, exchange)
    return {"symbol": symbol,
            **bt.optimize(df, strategy, _parse(grid), objective, top=int(top), **_cost_kw(kw))}


def walk_forward(symbol, strategy, grid=None, objective="sharpe", folds=5, train_ratio=0.7,
                 source="yahoo", period="5y", interval="1d", exchange="binance", **kw) -> dict:
    df = load(symbol, source, period, interval, exchange)
    res = bt.walk_forward(df, strategy, _parse(grid), objective, int(folds), float(train_ratio),
                          **_cost_kw(kw))
    res["oos_equity"] = _series(res["oos_equity"])
    eff = res["walk_forward_efficiency"]
    res["verdict"] = (
        "robust" if eff is not None and eff >= 0.5 and res["oos_metrics"]["sharpe"] > 0
        else "fragile (likely overfit)"
    )
    return {"symbol": symbol, **res}


def compare(symbol, objective="sharpe", source="yahoo", period="5y", interval="1d",
            exchange="binance", **kw) -> dict:
    df = load(symbol, source, period, interval, exchange)
    return {"symbol": symbol, "objective": objective,
            "ranking": bt.compare(df, objective, **_cost_kw(kw))}


def _symbols(symbols) -> list[str]:
    if isinstance(symbols, str):
        symbols = symbols.replace(";", ",").split(",")
    return [s.strip() for s in symbols if s.strip()]


def rank(symbols, source="yahoo", period="2y", exchange="binance") -> dict:
    frames, errors = {}, {}
    for s in _symbols(symbols):
        try:
            frames[s] = load(s, source, period, "1d", exchange)
        except Exception as e:  # keep going with the rest of the universe
            errors[s] = str(e)
    return {"ranking": factors.rank(frames) if frames else [], "errors": errors,
            "weights": factors.WEIGHTS}


def correlation(symbols, source="yahoo", period="2y", exchange="binance") -> dict:
    frames = {s: load(s, source, period, "1d", exchange) for s in _symbols(symbols)}
    return factors.correlation(frames)


def finance_catalog(category=None) -> list[dict]:
    return cat.catalog(category)


def crypto_ticker(symbol, exchange="binance") -> dict:
    return data.crypto_ticker(symbol, exchange)


def crypto_order_book(symbol, exchange="binance", depth=20) -> dict:
    return data.crypto_order_book(symbol, exchange, int(depth))


def openbb(route: str, params=None) -> object:
    """Call any OpenBB Platform route, e.g. route='equity.fundamental.metrics'."""
    try:
        from openbb import obb
    except ImportError:
        return {"error": "OpenBB not installed. Run: uv sync --extra openbb"}
    fn = obb
    for part in route.split("."):
        fn = getattr(fn, part)
    res = fn(**(_parse(params) or {}))
    df = res.to_df().reset_index()
    return json.loads(df.head(500).to_json(orient="records", date_format="iso"))
