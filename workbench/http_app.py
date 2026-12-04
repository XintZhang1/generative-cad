"""Local designer UI and transport. Model secrets and native file paths stay in the host."""

import hmac
import json
from pathlib import Path
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from intranet.compiler import Rejection
from intranet.chat_types import ProviderError


def create_ui_app(workbench, token):
    assets = Path(__file__).resolve().parent / "assets"

    async def index(request):
        return FileResponse(
            assets / "index.html",
            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
        )

    async def api(request):
        key = request.headers.get("x-cad-session", "")
        origin = request.headers.get("origin")
        if not hmac.compare_digest(key.encode(), token.encode()) or (
            origin and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse(
                {"error": "本地会话已过期，请重新打开工作台。"}, status_code=403
            )
        action = request.path_params["action"]
        try:
            data = {}
            if request.method == "POST":
                chunks = bytearray()
                async for chunk in request.stream():
                    if len(chunks) + len(chunk) > 12_000_000:
                        raise Rejection("PROJECT_TOO_LARGE")
                    chunks.extend(chunk)
                data = json.loads(chunks or b"{}")

            def perform():
                if request.method == "GET":
                    if action == "state":
                        return workbench.state()
                    if action == "project":
                        with workbench.lock:
                            return workbench.file()
                    if action == "step":
                        q = request.query_params
                        return workbench.export_step(
                            q.getlist("part"), int(q["revision"]), q["project"]
                        )
                    if action == "mesh":
                        q = request.query_params
                        return workbench.mesh(
                            int(q["revision"]),
                            q["project"],
                            q["kind"],
                            q["key"],
                            q.get("round", ""),
                        )
                else:
                    if action == "generate":
                        return workbench.generate(data["revision"], data["project"])
                    if action == "accept":
                        return workbench.accept(
                            data["revision"],
                            data["project"],
                            data["round"],
                            data["key"],
                        )
                    if action == "pick":
                        return workbench.pick(data["revision"], data["project"], data["body"], data["triangle"])
                    if action == "new":
                        return workbench.create(data)
                    if action == "recent":
                        return workbench.recent(data["id"])
                    if action == "maintain":
                        return workbench.repair()
                    if action in ("edit", "datum"):
                        return workbench.edit(
                            data["instruction"],
                            data.get("bindings", {}),
                            data["revision"],
                            data["project"],
                            define=action == "datum",
                        )
                    if action == "configure":
                        return workbench.configure(data)
                    if action == "open":
                        return workbench.open(data)
                    if action == "example":
                        return workbench.open(workbench.example())
                raise Rejection("UNKNOWN_ROUTE")

            value = await run_in_threadpool(perform)
            if isinstance(value, tuple):
                name, blob = value
                return Response(
                    blob,
                    media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'},
                )
            return JSONResponse(value, headers={"Cache-Control": "no-store"})
        except (Rejection, ProviderError, ValueError, KeyError, TypeError) as exc:
            code = exc.code if isinstance(exc, Rejection) else type(exc).__name__
            return JSONResponse(
                {"error": str(exc)[:300], "code": code},
                status_code=409 if code == "STALE" else 422,
            )

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/api/{action}", api, methods=["GET", "POST"]),
            Mount("/assets", app=StaticFiles(directory=assets)),
        ]
    )
    app.add_middleware(GZipMiddleware, minimum_size=2500)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"]
    )
    return app
