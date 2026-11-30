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
from . import labo, live, market, research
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


NAME = os.environ.get("LABO_DESK_NAME", "Labo Desk")
NO_STORE = {"Cache-Control": "no-store"}


async def index(_: Request) -> Response:
    html = (STATIC / "index.html").read_text(encoding="utf-8").replace("Labo Desk", NAME)
    return Response(html, media_type="text/html", headers=NO_STORE)


async def manifest(_: Request) -> Response:
    short = NAME if len(NAME) <= 12 else NAME.split()[0]
    return JSONResponse({
        "name": NAME, "short_name": short, "start_url": "/", "scope": "/", "display": "standalone",
        "background_color": "#0c0d10", "theme_color": "#0c0d10", "lang": "fr",
        "icons": [{"src": "/static/icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}],
    }, media_type="application/manifest+json", headers=NO_STORE)


async def touch_icon(_: Request) -> Response:
    return FileResponse(STATIC / "apple-touch-icon.png")


routes = [
    Route("/", index),
    Route("/manifest.webmanifest", manifest),
    Route("/apple-touch-icon.png", touch_icon),
    Route("/api/search", endpoint(research.search)),
    Route("/api/sheet", endpoint(research.sheet)),
    Route("/api/sec", endpoint(research.sec_bundle)),
    Route("/api/labo", endpoint(labo.run)),
    Route("/api/labo/walkforward", endpoint(labo.walk_forward)),
    Route("/api/labo/compare", endpoint(labo.compare_universes)),
    Route("/api/live", endpoint(live.status)),
    Route("/api/live/restart", endpoint(live.restart), methods=["POST"]),
    Route("/api/market", endpoint(market.overview)),
    Route("/api/macro", endpoint(market.macro)),
    Route("/api/screener", endpoint(market.screener)),
    Route("/api/sources", endpoint(sources)),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
    Mount("/shared", StaticFiles(directory=SHARED), name="shared"),
]

app = Starlette(routes=routes)


def _lan_ips() -> list[str]:
    import socket

    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
            sk.connect(("192.0.2.1", 80))  # no packet is sent; picks the LAN interface
            ips.add(sk.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main() -> None:
    import uvicorn

    lan = os.environ.get("LABO_DESK_LAN") == "1"
    host = os.environ.get("LABO_DESK_HOST", "0.0.0.0" if lan else "127.0.0.1")
    port = int(os.environ.get("LABO_DESK_PORT", "8800"))
    url = f"http://127.0.0.1:{port}"
    print(f"{NAME} sur {url}  (Ctrl+C pour arrêter)")
    if host == "0.0.0.0":
        ips = _lan_ips()
        print("Depuis ton téléphone (même Wi-Fi) :")
        for ip in ips or ["<adresse IP du PC>"]:
            print(f"    http://{ip}:{port}")
        print("Si Windows demande l'accès au réseau, coche « Réseaux privés » et autorise.")
    if os.environ.get("LABO_DESK_NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
