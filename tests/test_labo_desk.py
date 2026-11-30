"""Offline tests for Labo Desk (no network)."""

import numpy as np
import pandas as pd

from finance_hub.desk import committee, labo


def _px(n=900, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=n)
    drift = {"AAA": 0.0015, "BBB": 0.0008, "CCC": -0.0005, "DDD": 0.0003, "QQQ": 0.0005}
    return pd.DataFrame({s: 100 * np.exp(np.cumsum(d + 0.015 * rng.standard_normal(n))) for s, d in drift.items()},
                        index=idx)


def test_momentum_backtest_runs_and_prefers_strong_stock():
    px = _px()
    P = labo._params({"top": 1, "qqq_filter": False})
    res = labo._run(labo._Ind(px, P["lookback"]), ["AAA", "BBB", "CCC", "DDD"], P, 260, len(px))
    eq = res["equity"].dropna()
    assert len(eq) > 500 and eq.iloc[-1] > 0
    held = [t["sym"] for t in res["trades"]]
    assert held.count("AAA") >= held.count("CCC")
    m = labo._metrics(eq, res["trades"])
    assert {"cagr", "max_dd", "sharpe", "trades"} <= set(m)


def test_qqq_filter_keeps_cash_when_market_below_average():
    px = _px()
    px["QQQ"] = np.linspace(200, 50, len(px))  # permanent downtrend
    P = labo._params({"top": 2, "qqq_filter": True})
    res = labo._run(labo._Ind(px, P["lookback"]), ["AAA", "BBB"], P, 260, len(px))
    assert res["trades"] == [] and res["equity"].iloc[-1] == P["capital"]


def test_monte_carlo_and_params_parsing():
    m = pd.Series(np.random.default_rng(3).normal(0.01, 0.05, 60), index=pd.date_range("2020-01-31", periods=60, freq="ME"))
    mc = labo._monte_carlo(m)
    assert mc["final"]["p5"] < mc["final"]["p50"] < mc["final"]["p95"]
    assert labo._params({"top": "4", "qqq_filter": "false"}) | {} == {**labo.DEFAULTS, "top": 4, "qqq_filter": False}


def test_committee_scores_quality_growth_stock():
    sheet = {"valuation": {"forwardPE": 18, "trailingPegRatio": 0.8, "fcfYield": 0.03, "trailingPE": 25, "priceToBook": 8},
             "quality": {"returnOnEquity": 0.3, "operatingMargins": 0.35, "debtToEquity": 20, "freeCashflow": 1e9,
                         "grossMargins": 0.6, "profitMargins": 0.25, "currentRatio": 2.5},
             "growth": {"revenueGrowth": 0.3, "earningsGrowth": 0.35, "earningsQuarterlyGrowth": 0.4},
             "analysts": {"upside": 0.2, "recommendationMean": 1.8},
             "technicals": {"perf": {"6m": 0.3}, "vs_sma200": 0.1, "from_high_52w": -0.05, "rel_6m": 0.1, "rsi14": 60,
                            "atr_pct": 0.03, "vol_annual": 0.3, "max_dd_1y": -0.2},
             "short": {"shortPercentOfFloat": 0.02}, "quote": {"beta": 1.1}}
    c = committee.evaluate(sheet)
    names = {p["name"]: p for p in c["personas"]}
    assert names["Warren Buffett"]["score"] >= 80 and names["Philip Fisher"]["signal"] == "achat"
    assert c["risk"]["sizing"]["stop_pct"] == 0.075 and c["consensus"] is not None


def test_last_bar_is_not_a_fake_month_end():
    px = _px(300)
    I = labo._Ind(px, 126)
    nxt = px.index[-1] + pd.offsets.BDay(1)
    assert bool(I.month_end[-1]) == (nxt.month != px.index[-1].month)


def test_forward_run_starts_invested_and_reports_plan():
    px = _px()
    P = labo._params({"top": 2, "qqq_filter": False, "near": 1.0})
    I = labo._Ind(px, P["lookback"])
    d0 = len(px) - 1
    res = labo._run(I, ["AAA", "BBB", "CCC", "DDD"], P, d0, len(px), force_first=True, decide_last=True)
    assert [p["action"] for p in res["planned"]].count("achat") >= 1 and res["positions"] == []
