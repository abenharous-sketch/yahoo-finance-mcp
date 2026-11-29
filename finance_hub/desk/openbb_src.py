"""Optional OpenBB extras, using only free providers (SEC, Fed, OECD...).

Works with OpenBB 5 (provider namespaces, e.g. ``obb.sec.company_filings``) and
OpenBB 4 (``obb.equity.fundamental.filings(provider="sec")``). Every call is
guarded: if OpenBB is missing or a source is unreachable, the section is empty.
"""

from __future__ import annotations

import threading
import time

import pandas as pd

from .common import frame_records, ttl_cache

_OBB = None
_OBB_FAIL = 0.0
_OBB_LOCK = threading.Lock()


def obb():
    """Import OpenBB lazily; retry 5 minutes after a failed import (first import builds its API)."""
    global _OBB, _OBB_FAIL
    with _OBB_LOCK:
        if _OBB is None and time.time() - _OBB_FAIL > 300:
            try:
                from openbb import obb as o

                _OBB = o
            except Exception:
                _OBB_FAIL = time.time()
    return _OBB


def available() -> bool:
    return obb() is not None


def _route(path: str):
    fn = obb()
    if fn is None:
        return None
    for part in path.split("."):
        fn = getattr(fn, part, None)
        if fn is None:
            return None
    return fn


def _first(candidates: list[tuple[str, dict]]) -> pd.DataFrame | None:
    """Try OpenBB routes in order; return the first non-empty DataFrame."""
    last = None
    for path, kw in candidates:
        fn = _route(path)
        if fn is None:
            continue
        try:
            df = fn(**kw).to_df()
            if df is not None and not df.empty:
                return df
        except Exception as e:  # source down, blocked, wrong version...
            last = e
    if last:
        raise last
    return None


def _try(candidates, limit=None, cols=None) -> dict:
    if not available():
        return {"ok": False, "error": "OpenBB non installé (uv sync --extra openbb)", "rows": []}
    try:
        df = _first(candidates)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e).strip()[:160]}", "rows": []}
    if df is None:
        return {"ok": False, "error": "route indisponible dans cette version d'OpenBB", "rows": []}
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return {"ok": True, "rows": frame_records(df, limit)}


def _ok(r) -> bool:
    return bool(r.get("ok")) or "version" in str(r.get("error"))


@ttl_cache(3600 * 6, keep=_ok)
def sec_filings(symbol: str) -> dict:
    return _try(
        [("sec.company_filings", {"symbol": symbol, "limit": 40}),
         ("equity.fundamental.filings", {"symbol": symbol, "provider": "sec", "limit": 40})],
        limit=40,
        cols=["filing_date", "report_type", "primary_doc_description", "items", "report_url"],
    )


@ttl_cache(3600 * 6, keep=_ok)
def sec_insiders(symbol: str) -> dict:
    return _try(
        [("sec.insider_trading", {"symbol": symbol, "limit": 60}),
         ("equity.ownership.insider_trading", {"symbol": symbol, "provider": "sec", "limit": 60})],
        limit=60,
        cols=["transaction_date", "owner_name", "owner_title", "acquisition_or_disposition",
              "transaction_type", "securities_transacted", "transaction_price", "securities_owned"],
    )


@ttl_cache(3600 * 12, keep=_ok)
def sec_ftd(symbol: str) -> dict:
    r = _try(
        [("sec.equity_ftd", {"symbol": symbol}),
         ("equity.shorts.fails_to_deliver", {"symbol": symbol, "provider": "sec"})],
        cols=["settlement_date", "quantity", "price"],
    )
    if r["ok"]:
        r["rows"] = sorted(r["rows"], key=lambda x: str(x.get("settlement_date")), reverse=True)[:40]
    return r


@ttl_cache(3600 * 24, keep=_ok)
def sec_segments(symbol: str) -> dict:
    """Segment / geography revenue note of the latest 10-Q/10-K (markdown text)."""
    return _try([("sec.segment_revenue", {"symbol": symbol})], cols=["name", "text"])


MACRO = [
    # (key, title, description, unit, candidates)  -- v5 provider routes first, then v4 routes
    ("effr", "Taux directeur de la Fed", "Taux effectif des fonds fédéraux (quotidien).", "pct",
     [("fixedincome.rate.effr", {"provider": "federal_reserve"})]),
    ("cpi", "Inflation US sur 1 an", "Indice des prix à la consommation, OCDE (mensuel).", "pct",
     [("oecd.cpi", {"country": "united_states"}),
      ("economy.cpi", {"country": "united_states", "provider": "oecd"})]),
    ("unemployment", "Chômage US", "Taux de chômage, OCDE (mensuel).", "pct",
     [("oecd.unemployment", {"country": "united_states"}),
      ("economy.unemployment", {"country": "united_states", "provider": "oecd"})]),
    ("cli", "Indicateur avancé OCDE", "Au-dessus de 100 et en hausse : l'activité accélère dans 6 à 9 mois.", "num",
     [("oecd.composite_leading_indicator", {"country": "united_states"}),
      ("economy.composite_leading_indicator", {"country": "united_states", "provider": "oecd"})]),
    ("gdpnow", "GDPNow (Atlanta Fed)", "Croissance du PIB US du trimestre estimée en temps réel.", "num",
     [("federal_reserve.atlanta.gdpnow", {})]),
    ("inflation_nowcast", "Inflation en temps réel (Cleveland Fed)", "Prévision de l'inflation du mois en cours.", "num",
     [("federal_reserve.cleveland.inflation_nowcast", {})]),
]


@ttl_cache(3600 * 6, keep=lambda v: any(x["ok"] for x in v))
def macro_series() -> list[dict]:
    out = []
    for key, title, desc, unit, cands in MACRO:
        r = _try(cands)
        rows = r["rows"]
        if rows:
            date_col = next((c for c in ("date", "index") if c in rows[0]), None)
            if date_col:
                rows = sorted(rows, key=lambda x: str(x.get(date_col)))
            rows = rows[-36:]
        out.append({"key": key, "title": title, "desc": desc, "unit": unit, "ok": r["ok"] and bool(rows),
                    "error": r.get("error"), "rows": rows})
    return out
