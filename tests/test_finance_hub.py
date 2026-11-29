"""Offline tests for Finance Hub (synthetic prices, no network)."""

import json

import numpy as np
import pandas as pd
import pytest

from finance_hub import backtest as bt
from finance_hub import catalog, factors, indicators
from finance_hub.strategies import GRIDS, STRATEGIES, signal


def synthetic(n=900, seed=1, drift=0.0004):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n) + 0.01 * np.sin(np.arange(n) / 40)))
    hi, lo = close * 1.01, close * 0.99
    return pd.DataFrame({"open": close, "high": hi, "low": lo, "close": close, "volume": 1e6}, index=idx)


@pytest.fixture(scope="module")
def df():
    return synthetic()


def test_indicators_ranges(df):
    r = indicators.rsi(df["close"]).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    b = indicators.bollinger(df["close"]).dropna()
    assert (b["upper"] >= b["lower"]).all()
    snap = indicators.snapshot(df)
    assert snap["trend"] in ("up", "down") and snap["close"] > 0


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategies_produce_bounded_positions(df, name):
    s = signal(df, name)
    assert len(s) == len(df) and s.between(-1, 1).all()


def test_buy_hold_matches_asset_without_costs(df):
    r = bt.run(df, "buy_hold", fee_bps=0, slippage_bps=0)
    asset = df["close"].iloc[-1] / df["close"].iloc[0] - 1  # signal at close, earns next bar
    assert r["metrics"]["total_return"] == pytest.approx(asset, abs=1e-3)


def test_no_lookahead(df):
    """Changing a future price must not change past returns."""
    a = bt.run(df, "sma_cross", {"fast": 10, "slow": 50}, return_series=True)["equity"]
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("close")] *= 2
    b = bt.run(df2, "sma_cross", {"fast": 10, "slow": 50}, return_series=True)["equity"]
    pd.testing.assert_series_equal(a.iloc[:-1], b.iloc[:-1])


def test_costs_reduce_returns(df):
    cheap = bt.run(df, "rsi_reversion", fee_bps=0, slippage_bps=0)["metrics"]["total_return"]
    dear = bt.run(df, "rsi_reversion", fee_bps=50, slippage_bps=50)["metrics"]["total_return"]
    assert dear < cheap


def test_stop_loss_limits_trade_loss(df):
    res = bt.run(df, "buy_hold", stop_loss=0.05, return_series=True)
    assert min(bt.trade_list(res)) > -0.12


def test_optimize_sorted(df):
    o = bt.optimize(df, "sma_cross", objective="sharpe")
    sharpes = [r["sharpe"] for r in o["top"]]
    assert sharpes == sorted(sharpes, reverse=True)
    assert o["tested"] == len(bt.param_grid("sma_cross"))


def test_walk_forward(df):
    w = bt.walk_forward(df, "sma_cross", folds=4)
    assert len(w["windows"]) == 4
    assert w["oos_metrics"]["bars"] == len(w["oos_equity"])
    assert 0 <= w["param_stability"] <= 1


def test_monte_carlo():
    mc = bt.monte_carlo([0.05, -0.02, 0.03, -0.01, 0.04], runs=200)
    assert mc["final_return"]["p5"] <= mc["final_return"]["p50"] <= mc["final_return"]["p95"]


def test_factor_rank():
    frames = {"UP": synthetic(seed=2, drift=0.002), "FLAT": synthetic(seed=3, drift=0.0),
              "DOWN": synthetic(seed=4, drift=-0.002)}
    ranked = factors.rank(frames)
    assert ranked[0]["symbol"] == "UP" and ranked[-1]["symbol"] == "DOWN"


def test_catalog_over_25k():
    rows = catalog.catalog()
    assert rows and all(r["stars"] > 25000 for r in rows)
    assert {r["repo"] for r in rows} >= {"openbq-org/OpenBB", "ccxt/ccxt", "microsoft/qlib"}


def test_grids_match_strategies():
    assert set(GRIDS) == set(STRATEGIES)


@pytest.mark.asyncio
async def test_tools_registered():
    import server

    names = {t.name for t in await server.yfinance_server.list_tools()}
    for n in ["backtest_strategy", "optimize_strategy", "walk_forward_strategy", "rank_universe",
              "get_crypto_ticker", "openbb_query", "list_finance_tools", "get_historical_stock_prices",
              "robustness_scan", "backtest_rotation", "walk_forward_rotation"]:
        assert n in names
    out = await server.yfinance_server.call_tool("list_finance_tools", {"category": "crypto-data"})
    text = out.content[0].text
    assert json.loads(text)[0]["repo"] == "ccxt/ccxt"


def _universe():
    return {"UP": synthetic(seed=2, drift=0.002), "FLAT": synthetic(seed=3, drift=0.0),
            "DOWN": synthetic(seed=4, drift=-0.002), "MID": synthetic(seed=5, drift=0.0008)}


def test_rotation_picks_winner_and_weights_sum():
    from finance_hub import rotation

    px = rotation.closes(_universe())
    w = rotation.weights(px, lookback=63, skip=0, top_n=1, abs_filter=True)
    assert (w.sum(axis=1) <= 1 + 1e-9).all()
    assert w["UP"].mean() > w["MID"].mean() > w["DOWN"].mean()
    res = rotation.run(px, {"lookback": 63, "skip": 0, "top_n": 2})
    assert res["metrics"]["sharpe"] > res["benchmark_equal_weight"]["sharpe"]
    assert set(res["current_holdings"]) <= set(px.columns)


def test_rotation_no_lookahead():
    from finance_hub import rotation

    px = rotation.closes(_universe())
    a = rotation.run(px, {"lookback": 63, "skip": 0, "top_n": 2}, return_series=True)["returns"]
    px2 = px.copy()
    px2.iloc[-1] *= 3
    b = rotation.run(px2, {"lookback": 63, "skip": 0, "top_n": 2}, return_series=True)["returns"]
    pd.testing.assert_series_equal(a.iloc[:-1], b.iloc[:-1])


def test_rotation_walk_forward():
    from finance_hub import rotation

    px = rotation.closes(_universe())
    wf = rotation.walk_forward(px, {"lookback": [63, 126], "skip": [0], "top_n": [1, 2]}, folds=3)
    assert len(wf["windows"]) == 3 and wf["verdict"]


def test_walk_forward_with_stops_and_vol_target(df):
    plain = bt.walk_forward(df, "sma_cross", folds=3)
    risk = bt.walk_forward(df, "sma_cross", folds=3, stop_loss=0.05, vol_target=0.1)
    assert risk["oos_metrics"]["volatility"] < plain["oos_metrics"]["volatility"]
    assert "verdict" in risk
