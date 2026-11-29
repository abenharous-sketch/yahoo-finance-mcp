"""Investor committee, inspired by virattt/ai-hedge-fund (persona agents) and
TauricResearch/TradingAgents (analysts + risk manager).

Unlike those projects, no LLM or API key is needed: each persona is a set of
explicit, checkable rules applied to the research sheet. Every rule says what
was measured, so the verdict can be audited.
"""

from __future__ import annotations


def _g(d: dict, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


class Card:
    def __init__(self, name: str, style: str):
        self.name, self.style = name, style
        self.points, self.max, self.reasons = 0.0, 0.0, []

    def rule(self, value, ok, label: str, fmt: str = "{:.2f}", weight: float = 1.0, partial=None):
        """ok(value)->bool; partial(value)->bool gives half points."""
        if value is None:
            self.reasons.append({"ok": None, "text": f"{label} : n/d"})
            return
        self.max += weight
        shown = fmt.format(value)
        if ok(value):
            self.points += weight
            self.reasons.append({"ok": True, "text": f"{label} : {shown}"})
        elif partial and partial(value):
            self.points += weight / 2
            self.reasons.append({"ok": "half", "text": f"{label} : {shown}"})
        else:
            self.reasons.append({"ok": False, "text": f"{label} : {shown}"})

    def result(self) -> dict:
        score = round(100 * self.points / self.max) if self.max else None
        signal = None if score is None else "achat" if score >= 65 else "vente" if score < 40 else "neutre"
        return {"name": self.name, "style": self.style, "score": score, "signal": signal,
                "coverage": round(self.max), "reasons": self.reasons}


pct = "{:.0%}"


def evaluate(s: dict) -> dict:
    v, q, gr, an, tc = s.get("valuation", {}), s.get("quality", {}), s.get("growth", {}), \
        s.get("analysts", {}), s.get("technicals", {})
    sh, quote = s.get("short", {}), s.get("quote", {})
    de = q.get("debtToEquity")
    de = de / 100 if de is not None else None  # Yahoo gives D/E in percent
    cards = []

    c = Card("Warren Buffett", "qualité durable à prix raisonnable")
    c.rule(q.get("returnOnEquity"), lambda x: x > 0.15, "ROE > 15 %", pct, 1.5)
    c.rule(q.get("operatingMargins"), lambda x: x > 0.20, "Marge opérationnelle > 20 %", pct, partial=lambda x: x > 0.12)
    c.rule(de, lambda x: x < 0.5, "Dette / fonds propres < 0,5", partial=lambda x: x < 1)
    c.rule(q.get("freeCashflow"), lambda x: x > 0, "Free cash-flow positif", "{:,.0f}")
    c.rule(v.get("forwardPE"), lambda x: 0 < x < 25, "PER prévisionnel < 25", "{:.1f}", partial=lambda x: 0 < x < 35)
    cards.append(c.result())

    c = Card("Benjamin Graham", "valeur décotée, marge de sécurité")
    pe, pb = v.get("trailingPE"), v.get("priceToBook")
    c.rule(pe, lambda x: 0 < x < 15, "PER < 15", "{:.1f}", partial=lambda x: 0 < x < 20)
    c.rule(pb, lambda x: 0 < x < 1.5, "Prix / actif net < 1,5", "{:.1f}", partial=lambda x: 0 < x < 3)
    c.rule(pe * pb if pe and pb else None, lambda x: 0 < x < 22.5, "PER × P/B < 22,5 (nombre de Graham)", "{:.1f}")
    c.rule(q.get("currentRatio"), lambda x: x > 2, "Ratio de liquidité > 2", "{:.1f}", partial=lambda x: x > 1.5)
    c.rule(v.get("dividendYield"), lambda x: x > 0, "Verse un dividende", "{:.2f} %")
    cards.append(c.result())

    c = Card("Peter Lynch", "croissance à prix raisonnable (GARP)")
    c.rule(v.get("trailingPegRatio"), lambda x: 0 < x < 1, "PEG < 1", "{:.2f}", 1.5, partial=lambda x: 0 < x < 1.6)
    c.rule(gr.get("earningsGrowth"), lambda x: 0.15 <= x <= 0.6, "Croissance BPA 15–60 %", pct, partial=lambda x: x > 0.08)
    c.rule(gr.get("revenueGrowth"), lambda x: x > 0.10, "Croissance CA > 10 %", pct)
    c.rule(de, lambda x: x < 0.8, "Dette maîtrisée (D/E < 0,8)")
    cards.append(c.result())

    c = Card("Philip Fisher", "croissance de qualité, innovation")
    c.rule(gr.get("revenueGrowth"), lambda x: x > 0.20, "Croissance CA > 20 %", pct, 1.5, partial=lambda x: x > 0.10)
    c.rule(q.get("grossMargins"), lambda x: x > 0.50, "Marge brute > 50 %", pct, partial=lambda x: x > 0.35)
    c.rule(q.get("profitMargins"), lambda x: x > 0.15, "Marge nette > 15 %", pct, partial=lambda x: x > 0.05)
    c.rule(gr.get("earningsQuarterlyGrowth"), lambda x: x > 0.15, "Bénéfice trimestriel en hausse > 15 %", pct)
    cards.append(c.result())

    c = Card("Stanley Druckenmiller", "momentum et tendance")
    p = tc.get("perf", {}) if tc else {}
    c.rule(p.get("6m"), lambda x: x > 0.15, "Hausse 6 mois > 15 %", pct, 1.5, partial=lambda x: x > 0)
    c.rule(tc.get("vs_sma200"), lambda x: x > 0, "Au-dessus de la moyenne 200 j", pct)
    c.rule(tc.get("from_high_52w"), lambda x: x > -0.15, "À moins de 15 % du plus haut 1 an", pct)
    c.rule(tc.get("rel_6m"), lambda x: x > 0, "Bat le Nasdaq (QQQ) sur 6 mois", pct)
    c.rule(tc.get("rsi14"), lambda x: 45 <= x <= 75, "RSI 14 entre 45 et 75 (ni épuisé ni suracheté)", "{:.0f}")
    cards.append(c.result())

    c = Card("Michael Burry", "contrarien, cash-flow pas cher")
    c.rule(v.get("fcfYield"), lambda x: x > 0.08, "Rendement FCF > 8 %", pct, 1.5, partial=lambda x: x > 0.04)
    c.rule(v.get("enterpriseToEbitda"), lambda x: 0 < x < 8, "VE / EBITDA < 8", "{:.1f}", partial=lambda x: 0 < x < 14)
    c.rule(tc.get("from_high_52w"), lambda x: x < -0.25, "Décroché du plus haut (> 25 %)", pct)
    c.rule(sh.get("heldPercentInsiders"), lambda x: x > 0.05, "Dirigeants actionnaires > 5 %", pct)
    cards.append(c.result())

    c = Card("Analystes", "consensus, objectifs et révisions")
    c.rule(an.get("upside"), lambda x: x > 0.15, "Potentiel vers objectif moyen > 15 %", pct, 1.5, partial=lambda x: x > 0.05)
    c.rule(an.get("recommendationMean"), lambda x: x <= 2.0, "Recommandation moyenne ≤ 2 (achat)", "{:.2f}",
           partial=lambda x: x <= 2.5)
    rev = (s.get("revisions") or {}).get("+1y") or (s.get("revisions") or {}).get("0y") or {}
    c.rule(rev.get("30daysAgo_chg"), lambda x: x > 0, "Estimation BPA relevée sur 30 j", pct, 1.5)
    beats = [r for r in s.get("earnings_history", []) if r.get("surprisePercent") is not None]
    c.rule(sum(1 for r in beats if r["surprisePercent"] > 0) if beats else None, lambda x: x >= 3,
           "Résultats au-dessus des attentes (sur 4)", "{:.0f}")
    cards.append(c.result())

    # Risk manager (TradingAgents-style): sizing, not a vote
    risk = Card("Gestionnaire de risque", "taille de position, pas un vote")
    risk.rule(tc.get("vol_annual"), lambda x: x < 0.40, "Volatilité annualisée < 40 %", pct, partial=lambda x: x < 0.60)
    risk.rule(tc.get("max_dd_1y"), lambda x: x > -0.30, "Pire baisse 1 an moins de 30 %", pct)
    risk.rule(sh.get("shortPercentOfFloat"), lambda x: x < 0.05, "Vendeurs à découvert < 5 % du flottant", pct,
              partial=lambda x: x < 0.10)
    risk.rule(quote.get("beta"), lambda x: x < 1.5, "Bêta < 1,5", "{:.2f}")
    rr = risk.result()
    atr = tc.get("atr_pct")
    if atr:
        stop = 2.5 * atr
        rr["sizing"] = {"stop_pct": round(stop, 4), "weight_for_1pct_risk": round(min(0.25, 0.01 / stop), 4)}

    voters = [x for x in cards if x["score"] is not None and x["coverage"] >= 3]
    avg = round(sum(x["score"] for x in voters) / len(voters)) if voters else None
    return {
        "personas": cards,
        "risk": rr,
        "consensus": avg,
        "votes": {k: sum(1 for x in voters if x["signal"] == k) for k in ("achat", "neutre", "vente")},
        "note": "Règles explicites inspirées d'ai-hedge-fund et TradingAgents ; aucune IA, aucun avis personnalisé.",
    }
