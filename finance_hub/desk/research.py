"""Stock research sheet: everything Yahoo Finance (and OpenBB/SEC) knows about one ticker."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .. import indicators as ind
from . import committee
from . import openbb_src as ob
from .common import frame_records, jsonable, num, ohlcv, safe, ticker, ttl_cache

INFO_KEYS = {
    "profile": ["longName", "shortName", "sector", "industry", "country", "city", "website",
                "fullTimeEmployees", "longBusinessSummary", "currency", "exchange", "quoteType"],
    "quote": ["currentPrice", "regularMarketPrice", "previousClose", "regularMarketChangePercent",
              "dayLow", "dayHigh", "fiftyTwoWeekLow", "fiftyTwoWeekHigh", "volume", "averageVolume",
              "marketCap", "enterpriseValue", "beta", "sharesOutstanding", "floatShares"],
    "valuation": ["trailingPE", "forwardPE", "trailingPegRatio", "priceToSalesTrailing12Months",
                  "priceToBook", "enterpriseToEbitda", "enterpriseToRevenue", "dividendYield",
                  "payoutRatio", "trailingEps", "forwardEps", "bookValue"],
    "quality": ["grossMargins", "operatingMargins", "profitMargins", "ebitdaMargins", "returnOnEquity",
                "returnOnAssets", "debtToEquity", "currentRatio", "quickRatio", "totalCash", "totalDebt",
                "freeCashflow", "operatingCashflow", "totalRevenue", "ebitda"],
    "growth": ["revenueGrowth", "earningsGrowth", "earningsQuarterlyGrowth"],
    "analysts": ["targetLowPrice", "targetMeanPrice", "targetMedianPrice", "targetHighPrice",
                 "recommendationKey", "recommendationMean", "numberOfAnalystOpinions"],
    "short": ["shortPercentOfFloat", "shortRatio", "sharesShort", "sharesShortPriorMonth",
              "heldPercentInsiders", "heldPercentInstitutions"],
}

INCOME_ROWS = ["Total Revenue", "Gross Profit", "Operating Income", "EBITDA", "Net Income", "Diluted EPS"]
CASH_ROWS = ["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow", "Repurchase Of Capital Stock",
             "Cash Dividends Paid"]
BALANCE_ROWS = ["Cash And Cash Equivalents", "Total Debt", "Net Debt", "Stockholders Equity"]


def _rows(df: pd.DataFrame | None, wanted: list[str], n: int = 5) -> dict:
    """Statement DataFrame (rows=items, cols=dates) -> {dates, rows:{item:[...]}} oldest first."""
    if df is None or df.empty:
        return {"dates": [], "rows": {}}
    cols = sorted(df.columns)[-n:]
    out = {"dates": [str(pd.Timestamp(c).date()) for c in cols], "rows": {}}
    for r in wanted:
        if r in df.index:
            out["rows"][r] = [num(df.at[r, c]) for c in cols]
    return out


def _technicals(df: pd.DataFrame, bench: pd.DataFrame | None) -> dict:
    c = df["close"]
    last = float(c.iloc[-1])

    def perf(days):
        return num(last / float(c.iloc[-days - 1]) - 1, 4) if len(c) > days else None

    ytd = c[c.index >= pd.Timestamp(c.index[-1].year, 1, 1)]
    hi = float(c.tail(252).max())
    rets = c.pct_change().dropna()
    dd = c.tail(252) / c.tail(252).cummax() - 1
    sma50, sma200 = ind.sma(c, 50), ind.sma(c, 200)
    macd = ind.macd(c)
    atr = ind.atr(df, 14)
    out = {
        "perf": {"1s": perf(5), "1m": perf(21), "3m": perf(63), "6m": perf(126), "1a": perf(252),
                 "3a": perf(756), "ytd": num(last / float(ytd.iloc[0]) - 1, 4) if len(ytd) > 1 else None},
        "rsi14": num(ind.rsi(c, 14).iloc[-1], 1),
        "rsi2": num(ind.rsi(c, 2).iloc[-1], 1),
        "sma50": num(sma50.iloc[-1], 2),
        "sma200": num(sma200.iloc[-1], 2),
        "vs_sma50": num(last / sma50.iloc[-1] - 1, 4),
        "vs_sma200": num(last / sma200.iloc[-1] - 1, 4),
        "macd_hist": num(macd["hist"].iloc[-1], 3) if "hist" in macd else None,
        "from_high_52w": num(last / hi - 1, 4),
        "atr_pct": num(atr.iloc[-1] / last, 4),
        "vol_annual": num(rets.tail(63).std() * np.sqrt(252), 4),
        "max_dd_1y": num(dd.min(), 4),
    }
    if bench is not None and not bench.empty:
        b = bench["close"].reindex(c.index).ffill()
        for k, d in (("rel_3m", 63), ("rel_6m", 126), ("rel_1a", 252)):
            if len(c) > d:
                out[k] = num((last / c.iloc[-d - 1]) / (b.iloc[-1] / b.iloc[-d - 1]) - 1, 4)
        joint = pd.concat([rets, b.pct_change()], axis=1).dropna().tail(252)
        if len(joint) > 30:
            out["corr_qqq_1a"] = num(joint.corr().iloc[0, 1], 3)
            out["beta_qqq_1a"] = num(joint.cov().iloc[0, 1] / joint.iloc[:, 1].var(), 2)
    return out


def _chart(df: pd.DataFrame, n: int = 756) -> dict:
    d = df.tail(n + 200)
    c = d["close"]
    s50, s200 = ind.sma(c, 50), ind.sma(c, 200)
    d, c, s50, s200 = d.tail(n), c.tail(n), s50.tail(n), s200.tail(n)
    return {
        "dates": [str(x.date()) for x in d.index],
        "close": [num(v, 2) for v in c],
        "sma50": [num(v, 2) for v in s50],
        "sma200": [num(v, 2) for v in s200],
        "volume": [num(v, 0) for v in d["volume"]],
    }


def _options(t, price: float | None) -> dict:
    exps = list(t.options or [])
    if not exps or not price:
        return {}
    today = pd.Timestamp.today().normalize()
    target = today + pd.Timedelta(days=30)
    exp = min(exps, key=lambda e: abs(pd.Timestamp(e) - target))
    ch = t.option_chain(exp)
    calls, puts = ch.calls, ch.puts
    k = calls.iloc[(calls["strike"] - price).abs().argsort()[:1]]
    kp = puts.iloc[(puts["strike"] - price).abs().argsort()[:1]]
    mid = lambda r: num(((r["bid"] + r["ask"]) / 2).iloc[0]) or num(r["lastPrice"].iloc[0])  # noqa: E731
    straddle = (mid(k) or 0) + (mid(kp) or 0)
    coi, poi = calls["openInterest"].fillna(0).sum(), puts["openInterest"].fillna(0).sum()
    cv, pv = calls["volume"].fillna(0).sum(), puts["volume"].fillna(0).sum()
    # max pain: strike minimising total payout to option holders
    strikes = sorted(set(calls["strike"]).union(puts["strike"]))
    pain = []
    for s in strikes:
        pay = ((s - calls["strike"]).clip(lower=0) * calls["openInterest"].fillna(0)).sum()
        pay += ((puts["strike"] - s).clip(lower=0) * puts["openInterest"].fillna(0)).sum()
        pain.append((pay, s))
    return {
        "expiry": exp,
        "days": int((pd.Timestamp(exp) - today).days),
        "atm_iv": num((k["impliedVolatility"].iloc[0] + kp["impliedVolatility"].iloc[0]) / 2, 4),
        "expected_move": num(straddle / price, 4) if straddle else None,
        "put_call_oi": num(poi / coi, 2) if coi else None,
        "put_call_volume": num(pv / cv, 2) if cv else None,
        "max_pain": num(min(pain)[1], 2) if pain else None,
        "expiries": exps[:12],
    }


def _eps_revisions(t) -> dict:
    """Zacks-like estimate revisions: current EPS estimate vs 7/30/60/90 days ago."""
    tr = t.eps_trend
    if tr is None or tr.empty:
        return {}
    out = {}
    for period in tr.index:
        r = tr.loc[period]
        cur = num(r.get("current"))
        row = {"current": cur}
        for k in ("7daysAgo", "30daysAgo", "60daysAgo", "90daysAgo"):
            old = num(r.get(k))
            row[k] = old
            row[k + "_chg"] = num(cur / old - 1, 4) if cur is not None and old else None
        out[str(period)] = row
    rev = t.eps_revisions
    if rev is not None and not rev.empty:
        for period in rev.index:
            out.setdefault(str(period), {}).update(
                {k: num(v) for k, v in rev.loc[period].items()})
    return out


def _news(t) -> list[dict]:
    items = []
    for n in (t.news or [])[:15]:
        c = n.get("content", n)
        url = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or (c.get("clickThroughUrl") or {}).get("url")
        items.append({
            "title": c.get("title"),
            "summary": c.get("summary") or c.get("description"),
            "publisher": (c.get("provider") or {}).get("displayName") or c.get("publisher"),
            "date": c.get("pubDate") or c.get("displayTime") or c.get("providerPublishTime"),
            "url": url,
        })
    return [i for i in items if i["title"]]


def _calendar(t) -> dict:
    cal = t.calendar or {}
    return jsonable({k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in cal.items()})


@ttl_cache(900)
def sheet(symbol: str) -> dict:
    symbol = symbol.strip().upper()
    t = ticker(symbol)
    jobs = {
        "info": lambda: t.info or {},
        "px": lambda: ohlcv(symbol, "5y"),
        "bench": lambda: ohlcv("QQQ", "5y"),
        "targets": lambda: t.analyst_price_targets,
        "reco": lambda: frame_records(t.recommendations_summary),
        "updown": lambda: frame_records(t.upgrades_downgrades.head(25) if t.upgrades_downgrades is not None else None),
        "earn_hist": lambda: frame_records(t.earnings_history),
        "earn_est": lambda: frame_records(t.earnings_estimate),
        "rev_est": lambda: frame_records(t.revenue_estimate),
        "growth_est": lambda: frame_records(t.growth_estimates),
        "revisions": lambda: _eps_revisions(t),
        "calendar": lambda: _calendar(t),
        "income": lambda: _rows(t.income_stmt, INCOME_ROWS),
        "income_q": lambda: _rows(t.quarterly_income_stmt, INCOME_ROWS, 8),
        "cash": lambda: _rows(t.cashflow, CASH_ROWS),
        "balance": lambda: _rows(t.balance_sheet, BALANCE_ROWS),
        "holders_major": lambda: frame_records(t.major_holders),
        "holders_inst": lambda: frame_records(t.institutional_holders),
        "holders_funds": lambda: frame_records(t.mutualfund_holders),
        "insiders": lambda: frame_records(t.insider_transactions, 30),
        "insider_net": lambda: frame_records(t.insider_purchases),
        "news": lambda: _news(t),
    }
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {k: ex.submit(safe, f) for k, f in jobs.items()}
        R = {k: f.result() for k, f in futs.items()}
    info = R["info"] or {}
    if not info and (R["px"] is None or R["px"].empty):
        raise ValueError(f"Aucune donnée Yahoo pour « {symbol} »")
    sections = {k: {f: num(info.get(f)) if f not in ("longName", "shortName", "sector", "industry", "country",
                                                       "city", "website", "longBusinessSummary", "currency",
                                                       "exchange", "quoteType", "recommendationKey")
                    else info.get(f) for f in keys} for k, keys in INFO_KEYS.items()}
    price = sections["quote"].get("currentPrice") or sections["quote"].get("regularMarketPrice")
    px = R["px"]
    if not price and px is not None and not px.empty:
        price = float(px["close"].iloc[-1])
    sections["quote"]["price"] = price
    fcf, cap = sections["quality"].get("freeCashflow"), sections["quote"].get("marketCap")
    sections["valuation"]["fcfYield"] = num(fcf / cap, 4) if fcf and cap else None
    tm = sections["analysts"].get("targetMeanPrice")
    sections["analysts"]["upside"] = num(tm / price - 1, 4) if tm and price else None

    tech = _technicals(px, R["bench"]) if px is not None and len(px) > 210 else {}
    out = {
        "symbol": symbol,
        **sections,
        "targets": jsonable(R["targets"] or {}),
        "reco_trend": R["reco"] or [],
        "upgrades": R["updown"] or [],
        "earnings_history": R["earn_hist"] or [],
        "earnings_estimate": R["earn_est"] or [],
        "revenue_estimate": R["rev_est"] or [],
        "growth_estimates": R["growth_est"] or [],
        "revisions": R["revisions"] or {},
        "calendar": R["calendar"] or {},
        "income": R["income"], "income_q": R["income_q"], "cash": R["cash"], "balance": R["balance"],
        "holders_major": R["holders_major"] or [],
        "holders_inst": R["holders_inst"] or [],
        "holders_funds": R["holders_funds"] or [],
        "insiders": R["insiders"] or [],
        "insider_net": R["insider_net"] or [],
        "news": R["news"] or [],
        "technicals": tech,
        "chart": _chart(px) if px is not None and not px.empty else {},
        "options": safe(lambda: _options(t, price), {}) or {},
    }
    out["committee"] = committee.evaluate(out)
    return jsonable(out)


@ttl_cache(3600, keep=lambda r: r.get("openbb"))
def sec_bundle(symbol: str) -> dict:
    """OpenBB / SEC extras, loaded separately (slower)."""
    s = symbol.strip().upper()
    with ThreadPoolExecutor(max_workers=4) as ex:
        f = {k: ex.submit(fn, s) for k, fn in (("filings", ob.sec_filings), ("insiders", ob.sec_insiders),
                                                ("ftd", ob.sec_ftd), ("segments", ob.sec_segments))}
        return {"openbb": ob.available(), **{k: v.result() for k, v in f.items()}}


@ttl_cache(300)
def search(q: str) -> list[dict]:
    import yfinance as yf

    res = yf.Search(q, max_results=10, news_count=0)
    return [{"symbol": r.get("symbol"), "name": r.get("shortname") or r.get("longname"),
             "exchange": r.get("exchDisp"), "type": r.get("typeDisp")} for r in (res.quotes or [])]
