"""Market overview and multi-factor screener (qlib-style percentile factors)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import openbb_src as ob
from .common import closes, jsonable, num, safe, ticker, ttl_cache
from .labo import UNIVERSES, universe_symbols

GROUPS = {
    "Indices": [("^GSPC", "S&P 500"), ("^NDX", "Nasdaq 100"), ("^DJI", "Dow Jones"), ("^RUT", "Russell 2000"),
                ("^STOXX50E", "Euro Stoxx 50"), ("^FCHI", "CAC 40"), ("^GDAXI", "DAX"), ("^N225", "Nikkei 225"),
                ("^HSI", "Hang Seng"), ("^KS11", "KOSPI")],
    "Secteurs US": [("XLK", "Technologie"), ("SMH", "Semi-conducteurs"), ("XLC", "Communication"),
                    ("XLY", "Conso. cyclique"), ("XLF", "Finance"), ("XLV", "Santé"), ("XLI", "Industrie"),
                    ("XLE", "Énergie"), ("XLB", "Matériaux"), ("XLP", "Conso. de base"), ("XLU", "Services publics"),
                    ("XLRE", "Immobilier"), ("ITA", "Défense & aéro"), ("URA", "Uranium")],
    "Taux & volatilité": [("^IRX", "Taux US 3 mois"), ("^FVX", "Taux US 5 ans"), ("^TNX", "Taux US 10 ans"),
                          ("^TYX", "Taux US 30 ans"), ("^VIX", "VIX (peur)"), ("TLT", "Oblig. US 20 ans+")],
    "Devises": [("EURUSD=X", "EUR/USD"), ("DX-Y.NYB", "Dollar index"), ("USDJPY=X", "USD/JPY"),
                ("EURGBP=X", "EUR/GBP")],
    "Matières premières": [("GC=F", "Or"), ("SI=F", "Argent"), ("HG=F", "Cuivre"), ("CL=F", "Pétrole WTI"),
                           ("NG=F", "Gaz naturel")],
    "Crypto": [("BTC-USD", "Bitcoin"), ("ETH-USD", "Ether"), ("SOL-USD", "Solana")],
}


def _perf(s: pd.Series) -> dict:
    s = s.dropna()
    if len(s) < 2:
        return {}
    last = float(s.iloc[-1])

    def back(days):
        return num(last / float(s.iloc[-days - 1]) - 1, 4) if len(s) > days else None

    ytd = s[s.index >= pd.Timestamp(s.index[-1].year, 1, 1)]
    sma200 = s.rolling(200).mean().iloc[-1] if len(s) >= 200 else np.nan
    return {"last": num(last, 4), "d1": back(1), "w1": back(5), "m1": back(21), "m3": back(63),
            "ytd": num(last / float(ytd.iloc[0]) - 1, 4) if len(ytd) > 1 else None, "y1": back(252),
            "vs_sma200": num(last / sma200 - 1, 4) if np.isfinite(sma200) else None,
            "spark": [num(v, 4) for v in s.tail(126).iloc[::3]]}


@ttl_cache(600)
def overview() -> dict:
    syms = tuple(s for g in GROUPS.values() for s, _ in g) + ("QQQ",)
    px = closes(syms, "2y")
    out = {}
    for g, items in GROUPS.items():
        out[g] = [{"symbol": s, "name": n, **(_perf(px[s]) if s in px.columns else {})} for s, n in items]
    q = _perf(px["QQQ"]) if "QQQ" in px.columns else {}
    vix = (out["Taux & volatilité"][4] or {}).get("last")
    t10 = (out["Taux & volatilité"][2] or {}).get("last")
    t3m = (out["Taux & volatilité"][0] or {}).get("last")
    sectors = [x for x in out["Secteurs US"] if x.get("vs_sma200") is not None]
    breadth = num(np.mean([x["vs_sma200"] > 0 for x in sectors]), 2) if sectors else None
    regime = {
        "qqq_vs_sma200": q.get("vs_sma200"),
        "vix": vix,
        "curve_10y_3m": num(t10 - t3m, 2) if t10 is not None and t3m is not None else None,
        "sector_breadth": breadth,
    }
    score = 0
    score += 1 if (regime["qqq_vs_sma200"] or 0) > 0 else -1
    score += 1 if vix is not None and vix < 20 else -1 if vix is not None and vix > 28 else 0
    score += 1 if (breadth or 0) >= 0.6 else -1 if breadth is not None and breadth < 0.4 else 0
    score += -1 if regime["curve_10y_3m"] is not None and regime["curve_10y_3m"] < 0 else 0
    regime["label"] = "favorable" if score >= 2 else "défavorable" if score <= -2 else "mitigé"
    return jsonable({"groups": out, "regime": regime, "asof": str(px.index[-1].date()) if len(px) else None})


def macro() -> dict:
    return jsonable({"openbb": ob.available(), "series": ob.macro_series()})


# ---------------- screener ----------------

INFO = ["shortName", "sector", "industry", "marketCap", "forwardPE", "trailingPegRatio", "enterpriseToEbitda",
        "freeCashflow", "returnOnEquity", "operatingMargins", "grossMargins", "debtToEquity", "revenueGrowth",
        "earningsGrowth", "targetMeanPrice", "recommendationMean", "numberOfAnalystOpinions", "shortPercentOfFloat",
        "currentPrice", "regularMarketPrice"]

FACTORS = {  # (field, higher_is_better)
    "Valeur": [("forwardPE", False), ("enterpriseToEbitda", False), ("fcfYield", True)],
    "Qualité": [("returnOnEquity", True), ("operatingMargins", True), ("debtToEquity", False)],
    "Croissance": [("revenueGrowth", True), ("earningsGrowth", True)],
    "Momentum": [("m6", True), ("from_high", True), ("rel6", True)],
    "Analystes": [("upside", True), ("recommendationMean", False)],
}


@ttl_cache(3600 * 6)
def _info(sym: str) -> dict:
    i = safe(lambda: ticker(sym).info, {}) or {}
    return {k: i.get(k) for k in INFO}


def screener(universe: str = "C", symbols: str | None = None, weights: str | None = None) -> dict:
    name, syms = universe_symbols(universe, symbols)
    px = closes(tuple(syms) + ("QQQ",), "2y")
    with ThreadPoolExecutor(max_workers=8) as ex:
        infos = dict(zip(syms, ex.map(_info, syms)))
    rows = []
    q = px["QQQ"].dropna() if "QQQ" in px.columns else None
    for s in syms:
        i = infos.get(s) or {}
        c = px[s].dropna() if s in px.columns else pd.Series(dtype=float)
        price = i.get("currentPrice") or i.get("regularMarketPrice") or (float(c.iloc[-1]) if len(c) else None)
        r = {"symbol": s, "name": i.get("shortName"), "sector": i.get("sector"), "industry": i.get("industry"),
             "price": num(price, 2), "marketCap": num(i.get("marketCap"))}
        for k in INFO[4:18]:
            r[k] = num(i.get(k))
        if r.get("debtToEquity") is not None:
            r["debtToEquity"] = num(r["debtToEquity"] / 100, 3)
        r["fcfYield"] = num(r["freeCashflow"] / r["marketCap"], 4) if r.get("freeCashflow") and r.get("marketCap") else None
        r["upside"] = num(r["targetMeanPrice"] / price - 1, 4) if r.get("targetMeanPrice") and price else None
        if len(c) > 130:
            r["m6"] = num(c.iloc[-1] / c.iloc[-127] - 1, 4)
            r["m1"] = num(c.iloc[-1] / c.iloc[-22] - 1, 4)
            r["from_high"] = num(c.iloc[-1] / c.tail(252).max() - 1, 4)
            r["vs_sma200"] = num(c.iloc[-1] / c.tail(200).mean() - 1, 4) if len(c) >= 200 else None
            if q is not None and len(q) > 130:
                r["rel6"] = num((c.iloc[-1] / c.iloc[-127]) / (q.iloc[-1] / q.iloc[-127]) - 1, 4)
        rows.append(r)
    df = pd.DataFrame(rows).set_index("symbol")
    w = {k: 1.0 for k in FACTORS}
    if weights:
        for part in str(weights).split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                if k in w:
                    w[k] = float(v)
    for f, fields in FACTORS.items():
        ranks = []
        for col, hib in fields:
            if col in df.columns:
                x = pd.to_numeric(df[col], errors="coerce")
                if col in ("forwardPE", "enterpriseToEbitda", "trailingPegRatio"):
                    x = x.where(x > 0)  # negative multiples = losses, not cheap
                ranks.append(x.rank(pct=True, ascending=hib))
        df[f"f_{f}"] = pd.concat(ranks, axis=1).mean(axis=1) * 100 if ranks else np.nan
    fcols = [f"f_{f}" for f in FACTORS]
    tw = sum(w.values()) or 1
    df["score"] = sum(df[f"f_{f}"].fillna(50) * w[f] for f in FACTORS) / tw
    df = df.sort_values("score", ascending=False)
    return jsonable({"universe": name, "factors": list(FACTORS), "weights": w,
                     "rows": df.reset_index().replace({np.nan: None}).to_dict(orient="records"),
                     "universes": {k: v["name"] for k, v in UNIVERSES.items()}, "_cols": fcols})
