"""Catalog of open-source finance projects on GitHub with more than 25k stars.

Star counts were collected from the GitHub search API on 2026-11-29.
``integration`` describes how the project is wired into Finance Hub:

- ``native``   : used directly as a Python dependency by the MCP server/dashboard.
- ``optional`` : Python package, enabled when installed (``uv sync --extra <name>``).
- ``inspired`` : its method is re-implemented natively (e.g. factor ranking à la qlib).
- ``external`` : standalone app/agent; clone it with ``scripts/clone_finance_repos.sh``
                 and run it beside the hub (often has its own MCP / API).
"""

from __future__ import annotations

CATALOG: list[dict] = [
    {"repo": "TauricResearch/TradingAgents", "stars": 124090, "category": "llm-agents",
     "what": "Multi-agent LLM trading firm (analysts, researchers, trader, risk manager).",
     "integration": "external", "pip": None},
    {"repo": "openbq-org/OpenBB", "stars": 75853, "category": "data-platform",
     "what": "Open data platform: equities, ETFs, macro, fixed income, options, crypto, news.",
     "integration": "optional", "pip": "openbb"},
    {"repo": "ZhuLinsen/daily_stock_analysis", "stars": 75282, "category": "llm-agents",
     "what": "LLM-driven multi-market daily stock analysis with decision dashboard.",
     "integration": "external", "pip": None},
    {"repo": "virattt/ai-hedge-fund", "stars": 64899, "category": "llm-agents",
     "what": "AI hedge fund team: investor-persona agents (Buffett, Munger, ...), risk & PM.",
     "integration": "external", "pip": None},
    {"repo": "freqtrade/freqtrade", "stars": 57384, "category": "trading-bot",
     "what": "Crypto trading bot with backtesting and hyperopt (parameter optimisation).",
     "integration": "inspired", "pip": None},
    {"repo": "microsoft/qlib", "stars": 50685, "category": "quant-research",
     "what": "AI-oriented quant platform: alpha factors, models, portfolio backtests.",
     "integration": "inspired", "pip": "pyqlib"},
    {"repo": "shiyu-coder/Kronos", "stars": 48290, "category": "forecasting",
     "what": "Foundation model for financial candlesticks (K-line forecasting).",
     "integration": "external", "pip": None},
    {"repo": "vnpy/vnpy", "stars": 46548, "category": "trading-platform",
     "what": "Python quant trading platform (CTA strategies, many brokers, China focus).",
     "integration": "external", "pip": "vnpy"},
    {"repo": "ccxt/ccxt", "stars": 45029, "category": "crypto-data",
     "what": "Unified API for 100+ crypto exchanges and prediction markets.",
     "integration": "native", "pip": "ccxt"},
    {"repo": "anthropics/financial-services", "stars": 41582, "category": "claude-plugins",
     "what": "Anthropic's financial-services plugins/skills for Claude.",
     "integration": "external", "pip": None},
    {"repo": "HKUDS/Vibe-Trading", "stars": 39270, "category": "llm-agents",
     "what": "Personal trading agent: natural-language strategy to backtest.",
     "integration": "external", "pip": None},
    {"repo": "Fincept-Corporation/FinceptTerminal", "stars": 34328, "category": "terminal",
     "what": "Bloomberg-style open terminal (analytics, research, economics).",
     "integration": "external", "pip": None},
    {"repo": "nautechsystems/nautilus_trader", "stars": 31905, "category": "backtest-engine",
     "what": "Production-grade event-driven trading/backtest engine (Rust + Python).",
     "integration": "optional", "pip": "nautilus_trader"},
    {"repo": "wilsonfreitas/awesome-quant", "stars": 30974, "category": "resources",
     "what": "Curated list of quant libraries and resources.",
     "integration": "external", "pip": None},
    {"repo": "virattt/dexter", "stars": 28045, "category": "llm-agents",
     "what": "Autonomous agent for deep financial research.",
     "integration": "external", "pip": None},
    {"repo": "ranaroussi/yfinance", "stars": 26042, "category": "market-data",
     "what": "Yahoo! Finance market data downloader.",
     "integration": "native", "pip": "yfinance"},
    # Personal-finance apps (budgeting, not strategy research) — listed for completeness.
    {"repo": "maybe-finance/maybe", "stars": 54180, "category": "personal-finance",
     "what": "Personal finance app.", "integration": "external", "pip": None},
    {"repo": "actualbudget/actual", "stars": 30533, "category": "personal-finance",
     "what": "Local-first budgeting app.", "integration": "external", "pip": None},
    {"repo": "firefly-iii/firefly-iii", "stars": 25368, "category": "personal-finance",
     "what": "Personal finances manager.", "integration": "external", "pip": None},
]


def installed(module: str | None) -> bool:
    if not module:
        return False
    import importlib.util

    name = {"pyqlib": "qlib", "nautilus_trader": "nautilus_trader"}.get(module, module)
    return importlib.util.find_spec(name) is not None


def catalog(category: str | None = None) -> list[dict]:
    rows = [r for r in CATALOG if category in (None, "", r["category"])]
    out = []
    for r in sorted(rows, key=lambda r: -r["stars"]):
        out.append({**r, "url": f"https://github.com/{r['repo']}", "installed": installed(r["pip"])})
    return out
