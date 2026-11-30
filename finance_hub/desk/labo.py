"""Labo: "Goulot + Momentum" monthly rotation, same rules as the Labo trading artifact.

Each month: rank the universe by N-month return, keep stocks above their 200-day
average and within X % of their 1-year high, buy the top N in equal parts.
Sell when the close drops under the 200-day average (or a trailing stop), or at
the next rebalance if the stock leaves the ranking. Optional QQQ filter: stay in
cash while the Nasdaq 100 is under its 200-day average.

Extras inspired by GitHub projects:
- freqtrade hyperopt -> parameter grid validated out-of-sample (walk-forward)
- qlib / nautilus -> Monte Carlo on monthly returns, correlation of the picks
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .common import closes, jsonable, num, ttl_cache

UNIVERSES = {
    "C": {"name": "Chaîne IA + quantique",
          "syms": ["NVDA", "AMD", "AVGO", "MRVL", "TSM", "ASML", "MU", "WDC", "STX", "SNDK", "ANET", "VRT",
                   "ETN", "CEG", "VST", "ORCL", "IONQ", "RGTI", "QBTS", "QTUM"]},
    "A": {"name": "Mes lignes + Shaked",
          "syms": ["NVDA", "MU", "APP", "BKNG", "ADYEY", "SE", "NU", "STRL", "WDC", "NVT", "NBIX", "KGC",
                   "STX", "SNDK"]},
    "B": {"name": "Grandes valeurs US",
          "syms": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "JPM", "V", "MA", "LLY",
                   "UNH", "XOM", "COST", "WMT", "HD", "PG", "JNJ", "NFLX", "ORCL", "AMD", "ADBE", "CRM", "KO",
                   "PEP", "MRK", "ABBV", "CSCO", "LIN"]},
}

DEFAULTS = {"top": 3, "lookback": 126, "near": 0.15, "qqq_filter": True, "trail": 0.0, "capital": 3000.0,
            "fee_bps": 5.0}


def _params(p: dict | None) -> dict:
    out = dict(DEFAULTS)
    for k, v in (p or {}).items():
        if k in out and v not in (None, ""):
            out[k] = (str(v).lower() in ("1", "true", "on", "yes")) if isinstance(out[k], bool) else float(v)
    out["top"], out["lookback"] = int(out["top"]), int(out["lookback"])
    return out


def universe_symbols(universe: str = "C", symbols: str | None = None) -> tuple[str, list[str]]:
    if symbols:
        syms = [s.strip().upper() for s in str(symbols).replace(";", ",").split(",") if s.strip()]
        return "Liste perso", list(dict.fromkeys(syms))
    u = UNIVERSES.get(universe, UNIVERSES["C"])
    return u["name"], u["syms"]


@ttl_cache(900)
def _prices(syms: tuple[str, ...]) -> pd.DataFrame:
    px = closes(tuple(sorted(set(syms) | {"QQQ"})), "10y")
    return px.dropna(how="all").ffill(limit=5)


class _Ind:
    def __init__(self, px: pd.DataFrame, lookback: int, po: pd.DataFrame | None = None):
        self.px = px
        self.c = px.to_numpy(dtype=float)
        # fill prices: next-session open when known (what a person can really get), else close
        self.f = self.c if po is None else po.reindex(index=px.index, columns=px.columns).to_numpy(dtype=float)
        self.sma200 = px.rolling(200, min_periods=200).mean().to_numpy()
        self.hi252 = px.rolling(252, min_periods=120).max().to_numpy()
        self.mom = (px / px.shift(lookback) - 1).to_numpy()
        self.cols = list(px.columns)
        self.qi = self.cols.index("QQQ")
        idx = px.index
        # last bar: month end only if the next weekday falls in a new month (otherwise a
        # live test would rebalance every day on the latest close)
        nxt = idx[-1] + pd.offsets.BDay(1)
        self.month_end = np.r_[idx[1:].month != idx[:-1].month, nxt.month != idx[-1].month]


def _rank(I: _Ind, d: int, syms: list[str], P: dict) -> list[dict]:
    out = []
    for s in syms:
        j = I.cols.index(s)
        c, m, s2, hi = I.c[d, j], I.mom[d, j], I.sma200[d, j], I.hi252[d, j]
        if not (np.isfinite(c) and np.isfinite(m) and np.isfinite(s2) and np.isfinite(hi)):
            continue
        ok_trend, ok_near = c > s2, c >= hi * (1 - P["near"])
        out.append({"sym": s, "mom": m, "price": c, "sma200": s2, "from_high": c / hi - 1,
                    "above_sma200": bool(ok_trend), "near_high": bool(ok_near), "eligible": bool(ok_trend and ok_near)})
    out.sort(key=lambda r: r["mom"], reverse=True)
    return out


def _run(I: _Ind, syms: list[str], P: dict, d0: int, d1: int, record: bool = True,
         force_first: bool = False, decide_last: bool = False) -> dict:
    """Daily simulation. Decisions taken on a close are filled at the next close.

    force_first: take the first ranking decision on day d0 (forward tests start invested).
    decide_last: also decide on the last day and report the orders planned for the next close."""
    n = len(I.cols)
    fee = P["fee_bps"] / 1e4
    cash, sh, peak, entry = P["capital"], np.zeros(n), np.zeros(n), {}
    eq, trades, pending = np.full(d1 - d0, np.nan), [], None
    to_sell: set[int] = set()
    for k, d in enumerate(range(d0, d1)):
        c = I.c[d]
        fp = np.where(np.isfinite(I.f[d]), I.f[d], c)  # fill price for orders decided yesterday
        # execute yesterday's decisions (at today's open when available, else close)
        for j in list(to_sell):
            if sh[j] > 0 and np.isfinite(fp[j]):
                val = sh[j] * fp[j]
                cash += val * (1 - fee)
                e = entry.pop(j)
                if record:
                    trades.append({"sym": I.cols[j], "entry_date": e[0], "exit_date": str(I.px.index[d].date()),
                                   "entry": e[1], "exit": fp[j], "ret": fp[j] / e[1] - 1, "why": e[2]})
                sh[j] = 0
        to_sell.clear()
        if pending is not None:
            held = [j for j in range(n) if sh[j] > 0]
            new = [j for j in pending if sh[j] == 0 and np.isfinite(fp[j])]
            if new:
                equity = cash + float(np.nansum(sh * np.nan_to_num(fp)))
                slot = equity / max(P["top"], 1)
                each = min(slot, cash / len(new)) if cash > 0 else 0
                for j in new:
                    if each <= 1:
                        break
                    sh[j] = each * (1 - fee) / fp[j]
                    cash -= each
                    peak[j] = fp[j]
                    entry[j] = (str(I.px.index[d].date()), fp[j], "")
            pending = None
            _ = held
        equity = cash + float(np.nansum(sh * np.nan_to_num(c)))
        eq[k] = equity
        # daily exits
        for j in range(n):
            if sh[j] <= 0 or not np.isfinite(c[j]):
                continue
            peak[j] = max(peak[j], c[j])
            if np.isfinite(I.sma200[d, j]) and c[j] < I.sma200[d, j]:
                to_sell.add(j)
                entry[j] = entry[j][:2] + ("sous moy. 200 j",)
            elif P["trail"] > 0 and c[j] < peak[j] * (1 - P["trail"]):
                to_sell.add(j)
                entry[j] = entry[j][:2] + (f"stop suiveur −{P['trail']:.0%}",)
        # monthly rebalance decision
        if (I.month_end[d] or (force_first and k == 0)) and (d < d1 - 1 or decide_last):
            risk_off = P["qqq_filter"] and not (I.c[d, I.qi] > I.sma200[d, I.qi])
            ranked = [] if risk_off else [r for r in _rank(I, d, syms, P) if r["eligible"]][: P["top"]]
            want = {I.cols.index(r["sym"]) for r in ranked}
            for j in range(n):
                if sh[j] > 0 and j not in want and j not in to_sell:
                    to_sell.add(j)
                    entry[j] = entry[j][:2] + ("feu QQQ rouge" if risk_off else "sort du classement",)
            pending = sorted(want)
    s = pd.Series(eq, index=I.px.index[d0:d1]).ffill()
    last = I.c[d1 - 1]
    positions = [{"sym": I.cols[j], "entry_date": entry[j][0], "entry": entry[j][1], "price": last[j],
                  "ret": last[j] / entry[j][1] - 1, "value": sh[j] * last[j]}
                 for j in range(n) if sh[j] > 0]
    planned = [{"sym": I.cols[j], "action": "vente", "why": entry[j][2]} for j in sorted(to_sell) if sh[j] > 0]
    planned += [{"sym": I.cols[j], "action": "achat", "why": "entre dans le classement"}
                for j in (pending or []) if sh[j] == 0]
    return {"equity": s, "trades": trades, "positions": positions, "planned": planned, "cash": cash}


def _metrics(eq: pd.Series, trades: list | None = None) -> dict:
    eq = eq.dropna()
    if len(eq) < 20:
        return {}
    r = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    total = eq.iloc[-1] / eq.iloc[0] - 1
    mdd = float((eq / eq.cummax() - 1).min())
    m = eq.resample("ME").last().pct_change().dropna()
    out = {
        "total": num(total, 4),
        "cagr": num((1 + total) ** (1 / years) - 1, 4) if years > 0.2 else None,
        "max_dd": num(mdd, 4),
        "sharpe": num(r.mean() / r.std() * np.sqrt(252), 2) if r.std() > 0 else None,
        "vol": num(r.std() * np.sqrt(252), 4),
        "months_up": num((m > 0).mean(), 3) if len(m) else None,
        "best_month": num(m.max(), 4) if len(m) else None,
        "worst_month": num(m.min(), 4) if len(m) else None,
    }
    if out["cagr"] is not None and mdd < 0:
        out["calmar"] = num(out["cagr"] / -mdd, 2)
    if trades is not None:
        rets = [t["ret"] for t in trades]
        out.update({"trades": len(rets), "win_rate": num(np.mean([x > 0 for x in rets]), 3) if rets else None,
                    "avg_trade": num(np.mean(rets), 4) if rets else None})
    return out


def _monte_carlo(monthly: pd.Series, horizon: int = 12, runs: int = 5000, seed: int = 11) -> dict:
    m = monthly.dropna().to_numpy()
    if len(m) < 12:
        return {}
    rng = np.random.default_rng(seed)
    paths = np.cumprod(1 + rng.choice(m, size=(runs, horizon), replace=True), axis=1)
    finals = paths[:, -1] - 1
    dd = (paths / np.maximum.accumulate(np.c_[np.ones(runs), paths], axis=1)[:, 1:] - 1).min(axis=1)
    pct = lambda a, p: num(np.percentile(a, p), 4)  # noqa: E731
    fan = {f"p{p}": [num(np.percentile(paths[:, i], p) - 1, 4) for i in range(horizon)] for p in (5, 25, 50, 75, 95)}
    return {"horizon_months": horizon, "runs": runs, "sample_months": int(len(m)),
            "final": {f"p{p}": pct(finals, p) for p in (5, 25, 50, 75, 95)},
            "max_dd": {f"p{p}": pct(dd, p) for p in (5, 50, 95)},
            "prob_loss": num((finals < 0).mean(), 3), "prob_minus20": num((finals < -0.2).mean(), 3),
            "fan": fan}


def _corr(px: pd.DataFrame, syms: list[str]) -> dict:
    syms = [s for s in syms if s in px.columns]
    if len(syms) < 2:
        return {"symbols": syms, "matrix": []}
    r = px[syms].tail(253).pct_change().dropna(how="all")
    cm = r.corr()
    pairs = [(a, b, cm.at[a, b]) for i, a in enumerate(syms) for b in syms[i + 1:]]
    avg = float(np.nanmean([p[2] for p in pairs])) if pairs else None
    return {"symbols": syms, "matrix": [[num(cm.at[a, b], 2) for b in syms] for a in syms],
            "average": num(avg, 2),
            "most_linked": [{"a": a, "b": b, "corr": num(v, 2)} for a, b, v in sorted(pairs, key=lambda p: -p[2])[:3]]}


def _orders(I: _Ind, syms: list[str], P: dict) -> dict:
    d = len(I.px) - 1
    ranked = _rank(I, d, syms, P)
    q_on = bool(I.c[d, I.qi] > I.sma200[d, I.qi])
    picks = [] if (P["qqq_filter"] and not q_on) else [r for r in ranked if r["eligible"]][: P["top"]]
    budget = P["capital"] / max(P["top"], 1)
    for r in picks:
        r["budget"] = num(budget, 2)
        r["shares_whole"] = int(budget // r["price"])
        r["shares_fraction"] = num(budget / r["price"], 4)
        r["stop"] = num(max(r["sma200"], r["price"] * (1 - P["trail"])) if P["trail"] else r["sma200"], 2)
        r["risk_to_stop"] = num(r["stop"] / r["price"] - 1, 4)
    return {"date": str(I.px.index[d].date()), "qqq_above_sma200": q_on,
            "qqq_vs_sma200": num(I.c[d, I.qi] / I.sma200[d, I.qi] - 1, 4),
            "picks": jsonable(picks), "ranking": jsonable(ranked)}


def run(universe: str = "C", symbols: str | None = None, years: float = 5, **params) -> dict:
    P = _params(params)
    years = float(years)
    name, syms = universe_symbols(universe, symbols)
    px = _prices(tuple(syms))
    syms = [s for s in syms if s in px.columns and px[s].notna().sum() > 260]
    if not syms:
        raise ValueError("Aucun cours disponible pour cet univers")
    I = _Ind(px, P["lookback"])
    N = len(px)
    d0 = max(260, N - int(years * 252))
    res = _run(I, syms, P, d0, N)
    eq = res["equity"]
    q = px["QQQ"].iloc[d0:N]
    bench = q / q.iloc[0] * P["capital"]
    monthly = eq.resample("ME").last().pct_change().dropna()
    qm = bench.resample("ME").last().pct_change().dropna()
    step = max(1, len(eq) // 700)
    return jsonable({
        "universe": name, "symbols": syms, "params": P,
        "period": [str(eq.index[0].date()), str(eq.index[-1].date())],
        "metrics": _metrics(eq, res["trades"]), "benchmark": _metrics(bench),
        "curve": {"dates": [str(x.date()) for x in eq.index[::step]],
                  "strategy": [num(v, 2) for v in eq.iloc[::step]], "qqq": [num(v, 2) for v in bench.iloc[::step]]},
        "monthly": [{"month": str(i.date())[:7], "ret": num(v, 4), "qqq": num(qm.get(i), 4)} for i, v in monthly.items()],
        "trades": res["trades"][-200:],
        "monte_carlo": _monte_carlo(monthly),
        "orders": _orders(I, syms, P),
        "correlation": _corr(px, [r["sym"] for r in _orders(I, syms, P)["ranking"][:8]]),
        "excluded": [s for s in universe_symbols(universe, symbols)[1] if s not in syms],
    })


GRID = {"top": [2, 3, 5], "lookback": [63, 126, 252], "near": [0.10, 0.15, 0.25, 1.0], "qqq_filter": [True, False]}


def walk_forward(universe: str = "C", symbols: str | None = None, years: float = 8, train: float = 0.6,
                 **params) -> dict:
    """freqtrade-style hyperopt, but judged on data the optimiser never saw."""
    base = _params(params)
    years, train = float(years), float(train)
    name, syms = universe_symbols(universe, symbols)
    px = _prices(tuple(syms))
    syms = [s for s in syms if s in px.columns and px[s].notna().sum() > 260]
    N = len(px)
    d0 = max(260, N - int(years * 252))
    split = d0 + int((N - d0) * train)
    cache: dict[int, _Ind] = {}
    rows = []
    for top, lb, near, filt in itertools.product(*GRID.values()):
        P = {**base, "top": top, "lookback": lb, "near": near, "qqq_filter": filt}
        I = cache.setdefault(lb, _Ind(px, lb))
        ins = _metrics(_run(I, syms, P, d0, split, record=False)["equity"])
        rows.append({"params": {"top": top, "lookback": lb, "near": near, "qqq_filter": filt}, "in": ins})
    rows = [r for r in rows if r["in"].get("sharpe") is not None]
    rows.sort(key=lambda r: r["in"]["sharpe"], reverse=True)
    top_rows = rows[:10]
    for r in top_rows:
        P = {**base, **r["params"]}
        r["out"] = _metrics(_run(cache[r["params"]["lookback"]], syms, P, split, N, record=False)["equity"])
    q = px["QQQ"]
    cur = {**base}
    cur_in = _metrics(_run(_Ind(px, base["lookback"]), syms, cur, d0, split, record=False)["equity"])
    cur_out = _metrics(_run(_Ind(px, base["lookback"]), syms, cur, split, N, record=False)["equity"])
    for r in top_rows:
        r["robust"] = (r["out"].get("cagr") or -1) > 0 and (r["out"].get("max_dd") or -1) > -0.40
    ok = [r for r in top_rows if r["robust"]] or top_rows
    best = max(ok, key=lambda r: r["out"].get("sharpe") or -9) if ok else None
    eff = None
    if best and best["in"].get("sharpe"):
        eff = num((best["out"].get("sharpe") or 0) / best["in"]["sharpe"], 2)
    return jsonable({
        "universe": name, "tested": len(rows),
        "train": [str(px.index[d0].date()), str(px.index[split - 1].date())],
        "test": [str(px.index[split].date()), str(px.index[N - 1].date())],
        "qqq_test": _metrics(q.iloc[split:N] / q.iloc[split]),
        "current": {"params": {k: base[k] for k in GRID}, "in": cur_in, "out": cur_out},
        "top": top_rows, "best": best, "efficiency": eff,
    })


def compare_universes(**params) -> list[dict]:
    out = []
    for key, u in UNIVERSES.items():
        try:
            r = run(universe=key, **params)
            out.append({"key": key, "name": u["name"], "metrics": r["metrics"], "benchmark": r["benchmark"]})
        except Exception as e:  # noqa: BLE001
            out.append({"key": key, "name": u["name"], "error": str(e)})
    return out
