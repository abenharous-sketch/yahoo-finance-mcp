"""Register Finance Hub tools on the MCP server (see server.py)."""

from __future__ import annotations

import json

from . import service as svc
from .backtest import OBJECTIVES

COMMON = """
    source: "yahoo" (stocks/ETF/FX/indices/crypto like BTC-USD), "crypto" (ccxt exchange,
            symbol like "BTC/USDT"), or "openbb" (needs the openbb extra).
    period: 1y, 2y, 5y, 10y (default 5y).  interval: 1d, 1wk, 1h ...
    exchange: ccxt exchange id when source="crypto" (binance, kraken, coinbase, bybit, ...).
    fee_bps / slippage_bps: costs per trade in basis points (default 10 / 5).
    stop_loss / take_profit: fractions, e.g. 0.08 = 8%. vol_target: annual vol, e.g. 0.15."""


def _dump(fn, *a, **kw) -> str:
    try:
        return json.dumps(fn(*a, **kw), default=str)
    except Exception as e:  # tools must return text, never raise
        return f"Error: {type(e).__name__}: {e}"


def register(server) -> None:
    @server.tool(name="list_finance_tools", description="""List the GitHub finance projects
with more than 25k stars integrated in Finance Hub (OpenBB, ccxt, qlib, freqtrade,
TradingAgents, ai-hedge-fund, Kronos, nautilus_trader...), with how each is wired in.
Args: category (optional): llm-agents, data-platform, crypto-data, quant-research, ...""")
    async def list_finance_tools(category: str = "") -> str:
        return _dump(svc.finance_catalog, category or None)

    @server.tool(name="list_strategies", description="List built-in trading strategies and their default calibration grids.")
    async def list_strategies() -> str:
        return _dump(svc.list_strategies)

    @server.tool(name="get_technical_snapshot", description=f"""Latest technical indicators
for a symbol: SMA50/200, RSI14, MACD, Bollinger, ATR%, distance to 52w high, trend.
Args: symbol, source, period, interval, exchange.{COMMON}""")
    async def get_technical_snapshot(symbol: str, source: str = "yahoo", period: str = "2y",
                                     interval: str = "1d", exchange: str = "binance") -> str:
        return _dump(svc.snapshot, symbol, source, period, interval, exchange)

    @server.tool(name="backtest_strategy", description=f"""Backtest a strategy on a symbol with
costs, optional stops and volatility targeting. Returns metrics (CAGR, Sharpe, Sortino,
max drawdown, Calmar, win rate, profit factor, exposure), the buy & hold benchmark and a
Monte Carlo bootstrap of trades.
Args: symbol, strategy (see list_strategies), params (JSON, e.g. '{{"fast":20,"slow":100}}').{COMMON}""")
    async def backtest_strategy(symbol: str, strategy: str, params: str = "",
                                source: str = "yahoo", period: str = "5y", interval: str = "1d",
                                exchange: str = "binance", fee_bps: float = 10.0,
                                slippage_bps: float = 5.0, stop_loss: float | None = None,
                                take_profit: float | None = None,
                                vol_target: float | None = None) -> str:
        def go():
            r = svc.backtest(symbol, strategy, params, source, period, interval, exchange,
                             fee_bps=fee_bps, slippage_bps=slippage_bps, stop_loss=stop_loss,
                             take_profit=take_profit, vol_target=vol_target)
            r.pop("equity"), r.pop("benchmark_equity")
            return r
        return _dump(go)

    @server.tool(name="optimize_strategy", description=f"""Calibrate a strategy: grid search
of its parameters (in-sample), ranked by objective ({", ".join(OBJECTIVES)}).
Args: symbol, strategy, grid (JSON of lists, optional: defaults from list_strategies),
objective, top.{COMMON}
Warning: in-sample results overfit; confirm with walk_forward_strategy.""")
    async def optimize_strategy(symbol: str, strategy: str, grid: str = "",
                                objective: str = "sharpe", source: str = "yahoo",
                                period: str = "5y", interval: str = "1d",
                                exchange: str = "binance", top: int = 10,
                                fee_bps: float = 10.0, slippage_bps: float = 5.0,
                                stop_loss: float | None = None,
                                take_profit: float | None = None,
                                vol_target: float | None = None) -> str:
        return _dump(svc.optimize, symbol, strategy, grid, objective, source, period, interval,
                     exchange, top, fee_bps=fee_bps, slippage_bps=slippage_bps,
                     stop_loss=stop_loss, take_profit=take_profit, vol_target=vol_target)

    @server.tool(name="walk_forward_strategy", description=f"""Robust calibration: rolling
walk-forward. For each fold, optimise parameters on the training window then test them on
the next unseen window. Stops and volatility targeting are applied in BOTH the optimisation
and the test, so they are validated out-of-sample too. Returns per-fold params,
out-of-sample metrics vs buy & hold, walk-forward efficiency (OOS/IS, >0.5 is good),
parameter stability, recommended params and a verdict.
Args: symbol, strategy, grid (JSON, optional), objective, folds (default 5),
train_ratio (default 0.7). Prefer period="10y" so each test window has enough trades.{COMMON}""")
    async def walk_forward_strategy(symbol: str, strategy: str, grid: str = "",
                                    objective: str = "sharpe", folds: int = 5,
                                    train_ratio: float = 0.7, source: str = "yahoo",
                                    period: str = "10y", interval: str = "1d",
                                    exchange: str = "binance", fee_bps: float = 10.0,
                                    slippage_bps: float = 5.0, stop_loss: float | None = None,
                                    take_profit: float | None = None,
                                    vol_target: float | None = None) -> str:
        def go():
            r = svc.walk_forward(symbol, strategy, grid, objective, folds, train_ratio, source,
                                 period, interval, exchange, fee_bps=fee_bps,
                                 slippage_bps=slippage_bps, stop_loss=stop_loss,
                                 take_profit=take_profit, vol_target=vol_target)
            r.pop("oos_equity")
            return r
        return _dump(go)

    @server.tool(name="robustness_scan", description=f"""Run the walk-forward of ONE strategy
on MANY symbols to tell a real edge from luck: a rule that is "robust" on most assets is
credible, one that only works on a single stock is probably noise.
Args: symbols (comma-separated), strategy, objective, folds, period (default 10y),
stop_loss, take_profit, vol_target, fee_bps, slippage_bps.{COMMON}""")
    async def robustness_scan(symbols: str, strategy: str, objective: str = "sharpe",
                              folds: int = 5, source: str = "yahoo", period: str = "10y",
                              exchange: str = "binance", fee_bps: float = 10.0,
                              slippage_bps: float = 5.0, stop_loss: float | None = None,
                              take_profit: float | None = None,
                              vol_target: float | None = None) -> str:
        return _dump(svc.robustness_scan, symbols, strategy, objective, folds, source, period,
                     exchange, fee_bps=fee_bps, slippage_bps=slippage_bps, stop_loss=stop_loss,
                     take_profit=take_profit, vol_target=vol_target)

    @server.tool(name="backtest_rotation", description="""Backtest a portfolio ROTATION
(qlib-style cross-sectional momentum): every `rebalance` days hold the `top_n` assets of the
universe ranked by momentum from `lookback` to `skip` days ago. With abs_filter, assets with
negative momentum are replaced by cash. Returns metrics vs an equal-weight buy & hold of the
universe, turnover, and CURRENT holdings (what the rule would hold today).
Args: symbols (comma-separated, e.g. "AAPL,MSFT,NVDA,AMZN,GOOGL,META,SPY,GLD,TLT,BTC-USD"),
params (JSON, e.g. '{"lookback":126,"skip":21,"top_n":3}'), period (default 10y),
rebalance (days, default 21), abs_filter (default true), weighting ("equal"|"inverse_vol"),
fee_bps, slippage_bps.""")
    async def backtest_rotation(symbols: str, params: str = "", source: str = "yahoo",
                                period: str = "10y", exchange: str = "binance",
                                rebalance: int = 21, abs_filter: bool = True,
                                weighting: str = "equal", fee_bps: float = 10.0,
                                slippage_bps: float = 5.0) -> str:
        def go():
            r = svc.rotation_backtest(symbols, params, source, period, exchange, rebalance,
                                      abs_filter, weighting, fee_bps=fee_bps,
                                      slippage_bps=slippage_bps)
            r.pop("equity"), r.pop("benchmark_equity")
            return r
        return _dump(go)

    @server.tool(name="walk_forward_rotation", description="""Walk-forward validation of the
portfolio rotation: on each fold, choose lookback/skip/top_n on the training window, then
test on the next unseen window. Returns OOS metrics vs equal-weight universe, efficiency,
stability, recommended params and a verdict.
Args: symbols (comma-separated), grid (JSON, default
{"lookback":[63,126,189,252],"skip":[0,21],"top_n":[1,2,3,5]}), objective, folds,
period (default 10y), rebalance, abs_filter, weighting, fee_bps, slippage_bps.""")
    async def walk_forward_rotation(symbols: str, grid: str = "", objective: str = "sharpe",
                                    folds: int = 5, train_ratio: float = 0.7,
                                    source: str = "yahoo", period: str = "10y",
                                    exchange: str = "binance", rebalance: int = 21,
                                    abs_filter: bool = True, weighting: str = "equal",
                                    fee_bps: float = 10.0, slippage_bps: float = 5.0) -> str:
        def go():
            r = svc.rotation_walk_forward(symbols, grid, objective, folds, train_ratio, source,
                                          period, exchange, rebalance, abs_filter, weighting,
                                          fee_bps=fee_bps, slippage_bps=slippage_bps)
            r.pop("oos_equity")
            return r
        return _dump(go)

    @server.tool(name="compare_strategies", description=f"""Optimise every built-in strategy
on one symbol and rank them by objective (in-sample).
Args: symbol, objective.{COMMON}""")
    async def compare_strategies(symbol: str, objective: str = "sharpe", source: str = "yahoo",
                                 period: str = "5y", interval: str = "1d",
                                 exchange: str = "binance") -> str:
        return _dump(svc.compare, symbol, objective, source, period, interval, exchange)

    @server.tool(name="rank_universe", description="""Rank a list of symbols with a
qlib-style multi-factor score (momentum 3m/6m/12-1, 1y Sharpe, volatility, drawdown),
plus RSI and SMA200 trend. Args: symbols (comma-separated, e.g. "AAPL,MSFT,NVDA,BTC-USD"),
source, period, exchange.""")
    async def rank_universe(symbols: str, source: str = "yahoo", period: str = "2y",
                            exchange: str = "binance") -> str:
        return _dump(svc.rank, symbols, source, period, exchange)

    @server.tool(name="correlation_matrix", description="""1-year correlation of daily
returns between symbols (comma-separated) for diversification checks.""")
    async def correlation_matrix(symbols: str, source: str = "yahoo", period: str = "2y",
                                 exchange: str = "binance") -> str:
        return _dump(svc.correlation, symbols, source, period, exchange)

    @server.tool(name="get_crypto_ticker", description="""Live crypto ticker from any of
100+ exchanges via ccxt. Args: symbol like "BTC/USDT", exchange (default binance).""")
    async def get_crypto_ticker(symbol: str, exchange: str = "binance") -> str:
        return _dump(svc.crypto_ticker, symbol, exchange)

    @server.tool(name="get_crypto_order_book", description="""Order book (bids/asks, spread,
depth) from a ccxt exchange. Args: symbol, exchange, depth.""")
    async def get_crypto_order_book(symbol: str, exchange: str = "binance", depth: int = 20) -> str:
        return _dump(svc.crypto_order_book, symbol, exchange, depth)

    @server.tool(name="openbb_query", description="""Call any OpenBB Platform route
(requires `uv sync --extra openbb`). Args: route like "equity.fundamental.metrics",
"economy.cpi", "equity.estimates.consensus", "derivatives.options.chains"; params JSON,
e.g. '{"symbol":"AAPL","provider":"yfinance"}'.""")
    async def openbb_query(route: str, params: str = "") -> str:
        return _dump(svc.openbb, route, params)
