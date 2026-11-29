"""Labo Desk web app. Run: ``uv run labo-desk`` (http://127.0.0.1:8800)."""

from __future__ import annotations

import json
import os
import threading
import webbrowser
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import catalog
from . import labo, market, research
from . import openbb_src as ob
from .common import jsonable

STATIC = Path(__file__).parent / "static"
SHARED = Path(__file__).parent.parent / "dashboard" / "static"


def endpoint(fn):
    async def handler(request: Request) -> Response:
        params = dict(request.query_params)
        if request.method == "POST":
            params.update(await request.json())
        try:
            result = await run_in_threadpool(fn, **params)
            return Response(json.dumps(jsonable(result), default=str, allow_nan=False),
                            media_type="application/json")
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)

    return handler


def sources() -> dict:
    return {"openbb": ob.available(), "catalog": catalog.catalog()}


async def index(_: Request) -> Response:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


routes = [
    Route("/", index),
    Route("/api/search", endpoint(research.search)),
    Route("/api/sheet", endpoint(research.sheet)),
    Route("/api/sec", endpoint(research.sec_bundle)),
    Route("/api/labo", endpoint(labo.run)),
    Route("/api/labo/walkforward", endpoint(labo.walk_forward)),
    Route("/api/labo/compare", endpoint(labo.compare_universes)),
    Route("/api/market", endpoint(market.overview)),
    Route("/api/macro", endpoint(market.macro)),
    Route("/api/screener", endpoint(market.screener)),
    Route("/api/sources", endpoint(sources)),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
    Mount("/shared", StaticFiles(directory=SHARED), name="shared"),
]

app = Starlette(routes=routes)


def main() -> None:
    import uvicorn

    host = os.environ.get("LABO_DESK_HOST", "127.0.0.1")
    port = int(os.environ.get("LABO_DESK_PORT", "8800"))
    url = f"http://{host}:{port}"
    print(f"Labo Desk sur {url}  (Ctrl+C pour arrêter)")
    if os.environ.get("LABO_DESK_NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
