"""Finance Hub web dashboard (Starlette). Run: ``uv run finance-hub-dashboard``."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import service as svc

STATIC = Path(__file__).parent / "static"


def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def endpoint(fn):
    async def handler(request: Request) -> Response:
        params = dict(request.query_params)
        if request.method == "POST":
            params.update(await request.json())
        for k in ("fee_bps", "slippage_bps", "stop_loss", "take_profit", "vol_target"):
            if params.get(k) not in (None, ""):
                params[k] = float(params[k])
            else:
                params.pop(k, None)
        try:
            result = await run_in_threadpool(fn, **params)
            return Response(json.dumps(_clean(result), default=str), media_type="application/json")
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)

    return handler


async def index(_: Request) -> Response:
    return FileResponse(STATIC / "index.html")


routes = [
    Route("/", index),
    Route("/api/catalog", endpoint(svc.finance_catalog)),
    Route("/api/strategies", endpoint(svc.list_strategies)),
    Route("/api/history", endpoint(svc.history)),
    Route("/api/backtest", endpoint(svc.backtest), methods=["GET", "POST"]),
    Route("/api/optimize", endpoint(svc.optimize), methods=["GET", "POST"]),
    Route("/api/walkforward", endpoint(svc.walk_forward), methods=["GET", "POST"]),
    Route("/api/compare", endpoint(svc.compare)),
    Route("/api/scan", endpoint(svc.robustness_scan), methods=["GET", "POST"]),
    Route("/api/rotation/backtest", endpoint(svc.rotation_backtest), methods=["GET", "POST"]),
    Route("/api/rotation/walkforward", endpoint(svc.rotation_walk_forward), methods=["GET", "POST"]),
    Route("/api/rank", endpoint(svc.rank)),
    Route("/api/correlation", endpoint(svc.correlation)),
    Route("/api/crypto/ticker", endpoint(svc.crypto_ticker)),
    Route("/api/crypto/orderbook", endpoint(svc.crypto_order_book)),
    Route("/api/openbb", endpoint(svc.openbb), methods=["GET", "POST"]),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
]

app = Starlette(routes=routes)


def main() -> None:
    import uvicorn

    host = os.environ.get("FINANCE_HUB_HOST", "127.0.0.1")
    port = int(os.environ.get("FINANCE_HUB_PORT", "8765"))
    print(f"Finance Hub dashboard on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
