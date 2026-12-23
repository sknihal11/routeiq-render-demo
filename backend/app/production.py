"""Serve the compiled dashboard and API together on the demo host."""
import os
from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.main import app

os.environ.setdefault("ROUTEIQ_OFFLINE_ONLY", "1")
dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")


def dashboard() -> FileResponse:
    return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})


for route in ("/", "/dashboard", "/optimizer", "/simulation", "/analytics",
              "/history", "/driver", "/fleet", "/depots", "/deliveries"):
    app.add_api_route(route, dashboard, methods=["GET", "HEAD"], include_in_schema=False)
