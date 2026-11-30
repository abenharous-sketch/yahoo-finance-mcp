"""Forward test ("simulation en direct"): every strategy runs on prices that did not exist
when the test started, with fake money, and is compared with what its own past made
look normal over the same number of sessions.

Stateless: the only stored thing is the test configuration (start date, universe,
capital). Results are recomputed from prices, so they cannot drift or be edited.
Decisions are taken on a close and filled at the next session's OPEN, as a person would do it
(the past expectations use the same rule, so the comparison stays fair).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import indicators as ind
from . import labo
from .common import jsonable, num, ttl_cache

CONFIG = Path.home() / ".labo_desk" / "live.json"

MOMENTUM = [
    ("mom-base", "Momentum top 3 · feu QQQ (tes réglages)", {"top": 3, "lookback": 126, "near": 0.15, "qqq_filter": True}),
    ("mom-nofeu", "Momentum top 3 · sans feu", {"top": 3, "lookback": 126, "near": 0.15, "qqq_filter": False}),
    ("mom-top2", "Momentum top 2 · sans feu", {"top": 2, "lookback": 126, "near": 0.15, "qqq_filter": False}),
    ("mom-top5", "Momentum top 5 · sans feu", {"top": 5, "lookback": 126, "near": 0.15, "qqq_filter": False}),
    ("mom-63", "Momentum 3 mois · top 3 · sans feu", {"top": 3, "lookback": 63, "near": 0.15, "qqq_filter": False}),
    ("mom-trail", "Momentum top 3 · sans feu · stop suiveur −15 %", {"top": 3, "lookback": 126, "near": 0.15, "qqq_filter": False, "trail": 0.15}),
]
REPLI = [
    ("repli-feu", "Repli en tendance · feu QQQ", {"qqq_filter": True}),
    ("repli-nofeu", "Repli en tendance · sans feu", {"qqq_filter": False}),
]
REPLI_DEFAULTS = {"rsi_thr": 10.0, "stop": 0.08, "max_days": 7, "max_pos": 3, "risk": 0.02, "qqq_filter": True}


# ---------------- configuration ----------------

def _next_session(day: pd.Timestamp) -> pd.Timestamp:
    day = day.normalize()
    while day.weekday() >= 5:
        day += pd.Timedelta(days=1)
    return day


def get_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {"start": str(_next_session(pd.Timestamp.now(tz="America/New_York").tz_localize(None)).date()),
               "universe": "C", "capital": 3000.0}
        save_config(cfg)
        return cfg


def save_config(cfg: dict) -> None:
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def restart(universe: str = "C", capital: float = 3000, start: str | None = None) -> dict:
    """Start a new forward test (the previous one is kept in live-archive.json)."""
    old = get_config()
    arch = CONFIG.with_name("live-archive.json")
    try:
        hist = json.loads(arch.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        hist = []
    hist.append(old)
    arch.write_text(json.dumps(hist, indent=2), encoding="utf-8")
    day = pd.Timestamp(start) if start else pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    cfg = {"start": str(_next_session(day).date()), "universe": universe, "capital": float(capital)}
    save_config(cfg)
    return cfg


# ---------------- "repli en tendance" (pullback) strategy ----------------

class _Repli:
    def __init__(self, I: labo._Ind):
        px = I.px
        self.rsi2 = px.apply(lambda s: ind.rsi(s, 2)).to_numpy()
        self.sma5 = px.rolling(5).mean().to_numpy()


def _run_repli(I: labo._Ind, R: _Repli, syms: list[str], P: dict, d0: int, d1: int, decide_last: bool) -> dict:
    cols = [I.cols.index(s) for s in syms]
    cash, fee = P["capital"], 5 / 1e4
    pos: dict[int, dict] = {}
    eq, trades = np.full(d1 - d0, np.nan), []
    to_sell: dict[int, str] = {}
    pending: list[int] = []
    for k, d in enumerate(range(d0, d1)):
        c = I.c[d]
        fp = np.where(np.isfinite(I.f[d]), I.f[d], c)
        for j, why in list(to_sell.items()):
            if j in pos and np.isfinite(fp[j]):
                p = pos.pop(j)
                cash += p["sh"] * fp[j] * (1 - fee)
                trades.append({"sym": I.cols[j], "entry_date": p["date"], "exit_date": str(I.px.index[d].date()),
                               "entry": p["px"], "exit": fp[j], "ret": fp[j] / p["px"] - 1, "why": why})
        to_sell = {}
        equity = cash + sum(p["sh"] * fp[j] for j, p in pos.items())
        for j in pending:
            if j in pos or not np.isfinite(fp[j]) or len(pos) >= P["max_pos"]:
                continue
            value = min(equity * P["risk"] / P["stop"], equity / P["max_pos"], cash)
            if value < 1:
                break
            pos[j] = {"sh": value * (1 - fee) / fp[j], "px": fp[j], "date": str(I.px.index[d].date()), "days": 0}
            cash -= value
        pending = []
        eq[k] = cash + sum(p["sh"] * c[j] for j, p in pos.items())
        if d >= d1 - 1 and not decide_last:
            continue
        for j, p in pos.items():
            p["days"] += 1
            if c[j] <= p["px"] * (1 - P["stop"]):
                to_sell[j] = f"stop −{P['stop']:.0%}"
            elif np.isfinite(R.sma5[d, j]) and c[j] > R.sma5[d, j]:
                to_sell[j] = "rebond : clôture > moy. 5 j"
            elif p["days"] >= P["max_days"]:
                to_sell[j] = f"durée max {P['max_days']} j"
        free = P["max_pos"] - (len(pos) - len(to_sell))
        q_ok = (not P["qqq_filter"]) or I.c[d, I.qi] > I.sma200[d, I.qi]
        if free > 0 and q_ok:
            cand = [(R.rsi2[d, j], j) for j in cols
                    if j not in pos and np.isfinite(R.rsi2[d, j]) and np.isfinite(I.sma200[d, j])
                    and c[j] > I.sma200[d, j] and R.rsi2[d, j] < P["rsi_thr"]]
            pending = [j for _, j in sorted(cand)[:free]]
    last = I.c[d1 - 1]
    positions = [{"sym": I.cols[j], "entry_date": p["date"], "entry": p["px"], "price": last[j],
                  "ret": last[j] / p["px"] - 1, "value": p["sh"] * last[j]} for j, p in pos.items()]
    planned = [{"sym": I.cols[j], "action": "vente", "why": w} for j, w in to_sell.items()]
    planned += [{"sym": I.cols[j], "action": "achat", "why": f"RSI 2 j = {R.rsi2[d1 - 1, j]:.0f}, sous {P['rsi_thr']:.0f}"}
                for j in pending]
    return {"equity": pd.Series(eq, index=I.px.index[d0:d1]).ffill(), "trades": trades,
            "positions": positions, "planned": planned, "cash": cash}


# ---------------- expectations from the past ----------------

def _expectation(hist: pd.Series, n: int) -> dict:
    """What the strategy's own past made normal over n sessions."""
    hist = hist.dropna()
    if len(hist) < 260 or n < 1:
        return {}
    years = (hist.index[-1] - hist.index[0]).days / 365.25
    cagr = (hist.iloc[-1] / hist.iloc[0]) ** (1 / years) - 1
    w = (hist.shift(-n) / hist - 1).dropna().to_numpy()
    return {"sessions": n, "prorata": num((1 + cagr) ** (n / 252) - 1, 4), "cagr": num(cagr, 4),
            "p10": num(np.percentile(w, 10), 4), "p50": num(np.percentile(w, 50), 4),
            "p90": num(np.percentile(w, 90), 4), "prob_up": num((w > 0).mean(), 3)}


def _verdict(ret: float | None, exp: dict, started: bool) -> str:
    if not started or ret is None or not exp:
        return "en attente"
    if ret > exp["p90"]:
        return "mieux que d'habitude"
    if ret < exp["p10"]:
        return "pire que d'habitude"
    return "dans la norme"


@ttl_cache(300)
def _compute(start: str, universe: str, capital: float) -> dict:
    name, syms = labo.universe_symbols(universe)
    px = closes_live(tuple(syms))
    po = opens_live(tuple(syms))
    syms = [s for s in syms if s in px.columns and px[s].notna().sum() > 260]
    idx = px.index
    start_ts = pd.Timestamp(start)
    s0 = int(np.searchsorted(idx, start_ts)) - 1  # decision day = last close before the start
    if s0 < 260:
        raise ValueError("Pas assez d'historique avant le début du test")
    N = len(idx)
    started = N - 1 > s0  # at least one session since the decision day
    sessions = max(0, N - 1 - s0)
    now_ny = pd.Timestamp.now(tz="America/New_York")
    live_bar = idx[-1].date() == now_ny.date() and (now_ny.hour, now_ny.minute) < (16, 0)
    h0 = max(260, s0 - 5 * 252)
    horizon = sessions if sessions else 10
    rows = []
    inds: dict[int, labo._Ind] = {}

    def add(key, label, family, res_live, res_hist):
        eq = res_live["equity"]
        ret = num(eq.iloc[-1] / capital - 1, 4) if started else None
        exp = _expectation(res_hist["equity"], horizon)
        rows.append({"key": key, "name": label, "family": family, "ret": ret, "value": num(eq.iloc[-1], 2),
                     "max_dd": num(float((eq / eq.cummax() - 1).min()), 4),
                     "expected": exp, "verdict": _verdict(ret, exp, started),
                     "positions": res_live["positions"], "planned": res_live["planned"],
                     "trades": res_live["trades"], "cash": num(res_live["cash"], 2),
                     "curve": [num(v, 2) for v in eq]})

    for key, label, over in MOMENTUM:
        P = labo._params({**over, "capital": capital})
        P["trail"] = over.get("trail", 0.0)
        I = inds.setdefault(P["lookback"], labo._Ind(px, P["lookback"], po))
        live_res = labo._run(I, syms, P, s0, N, force_first=True, decide_last=True)
        hist_res = labo._run(I, syms, P, h0, s0 + 1, record=False)
        add(key, label, "momentum", live_res, hist_res)
    I = inds.setdefault(126, labo._Ind(px, 126, po))
    R = _Repli(I)
    for key, label, over in REPLI:
        P = {**REPLI_DEFAULTS, **over, "capital": capital}
        add(key, label, "repli", _run_repli(I, R, syms, P, s0, N, True), _run_repli(I, R, syms, P, h0, s0 + 1, False))

    # references: QQQ kept, and the whole universe in equal parts, bought at the first fill
    def hold(cols_):
        sub = px[cols_].iloc[s0:N]
        base = po[cols_].iloc[s0 + 1] if N - 1 > s0 else sub.iloc[0]
        rel = (sub / base).mean(axis=1)
        rel.iloc[0] = 1.0
        return rel * capital

    def hold_hist(cols_):
        sub = px[cols_].iloc[h0:s0 + 1]
        return (sub / sub.iloc[0]).mean(axis=1) * capital

    for key, label, cols_ in (("qqq", "QQQ gardé (référence)", ["QQQ"]), ("univers", "Tout l'univers à parts égales", syms)):
        eq = hold(cols_)
        add(key, label, "référence", {"equity": eq, "trades": [], "positions": [], "planned": [], "cash": 0.0},
            {"equity": hold_hist(cols_)})

    rows.sort(key=lambda r: (r["ret"] is None, -(r["ret"] or 0)))
    return {
        "config": {"start": start, "universe": universe, "universe_name": name, "capital": capital},
        "decision_day": str(idx[s0].date()), "last_date": str(idx[-1].date()), "live_bar": bool(live_bar),
        "sessions": sessions, "started": started, "horizon": horizon,
        "dates": [str(x.date()) for x in idx[s0:N]],
        "qqq_above_sma200": bool(inds[126].c[N - 1, inds[126].qi] > inds[126].sma200[N - 1, inds[126].qi]),
        "rows": rows, "symbols": syms,
    }


def opens_live(syms: tuple[str, ...]) -> pd.DataFrame:
    from .common import opens

    return opens(tuple(sorted(set(syms) | {"QQQ"})), "10y")


@ttl_cache(300)
def closes_live(syms: tuple[str, ...]) -> pd.DataFrame:
    """Like labo._prices but refreshed every 5 minutes (includes today's bar during the session)."""
    from .common import closes

    px = closes(tuple(sorted(set(syms) | {"QQQ"})), "10y")
    return px.dropna(how="all").ffill(limit=5)


def status(universe: str | None = None) -> dict:
    cfg = get_config()
    u = universe if universe in labo.UNIVERSES else cfg.get("universe", "C")
    out = _compute(cfg["start"], u, float(cfg["capital"]))
    out["universes"] = {k: v["name"] for k, v in labo.UNIVERSES.items()}
    return jsonable(out)
