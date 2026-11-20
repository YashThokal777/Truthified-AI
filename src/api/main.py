import logging
import re
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import scoring, collection, chat, details, research


def _timing_log() -> None:
    """Show the per-stage timing lines (src.api.services._StageClock) in the
    server console -- uvicorn only configures its own loggers."""
    log = logging.getLogger("truthified.timing")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s timing  %(message)s", "%H:%M:%S"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False


# The built frontend (`npm run build` in frontend/). When it exists, the API
# also serves it -- one process to deploy -- with the fallback a client-side
# router needs: any non-API path that isn't a real file gets index.html, so
# /product/<id>/research?title=... can be opened or reloaded directly.
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"

# Pages a crawler must not index even if it ignores robots.txt and never runs
# the page's own <meta name="robots">: a product page starts a live scrape.
_NOINDEX_PREFIXES = ("product/", "browse")


SESSION_COOKIE = "tsid"
SESSION_COOKIE_MAX_AGE = 6 * 60 * 60  # same as services._ASSESS_CACHE_TTL_S
_SID_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")


def _product_preview_html(html: str, path: str, title: str, origin: str) -> str:
    """index.html with og:/twitter: title and image pointed at this product
    (GET /api/product/{id}/share.png, which only ever draws from cache)."""
    from html import escape
    from urllib.parse import quote

    product_id = path.split("/")[1]
    image = f"{origin}/api/product/{quote(product_id)}/share.png?title={quote(title)}"
    heading = f"{title}: can you trust the reviews?"

    def meta(html: str, attr: str, key: str, value: str) -> str:
        return re.sub(rf'(<meta {attr}="{re.escape(key)}" content=")[^"]*(")',
                      lambda m: m.group(1) + escape(value, quote=True) + m.group(2), html, count=1)

    for attr, key, value in (("property", "og:title", heading), ("name", "twitter:title", heading),
                             ("property", "og:image", image), ("name", "twitter:image", image),
                             ("property", "og:image:alt", f"Review Trust and Product Score for {title}")):
        html = meta(html, attr, key, value)
    return html


def _serve_frontend(app: FastAPI, dist: Path) -> None:
    from fastapi.responses import FileResponse, HTMLResponse
    from fastapi.staticfiles import StaticFiles

    dist = dist.resolve()
    if (dist / "assets").is_dir():
        # Vite gives these content-hashed names, so a new build never collides.
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str, request: Request):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Not found")
        target = (dist / path).resolve()
        if path and target.is_file() and dist in target.parents:
            return FileResponse(target)
        headers = {"Cache-Control": "no-cache"}
        if path.startswith(_NOINDEX_PREFIXES):
            headers["X-Robots-Tag"] = "noindex, nofollow"
        title = request.query_params.get("title")
        if path.startswith("product/") and title:
            # Link previews don't run JavaScript, so a shared product link
            # gets its own title and score image in the HTML itself.
            html = _product_preview_html((dist / "index.html").read_text(encoding="utf-8"),
                                         path, title, str(request.base_url).rstrip("/"))
            return HTMLResponse(html, headers=headers)
        return FileResponse(dist / "index.html", headers=headers)


@asynccontextmanager
async def _lifespan(app):
    from src.api.warmup import start_warmup

    start_warmup()
    yield


def build_app(frontend_dist: Path | None = FRONTEND_DIST):
    _timing_log()
    app = FastAPI(title="Truthified AI", version="1.0", lifespan=_lifespan)

    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
        allow_headers=["*"]
    )

    @app.middleware("http")
    async def _session_cookie(request, call_next):
        # One random id per browser, so "products you checked" and the
        # session rank only show what THIS visitor opened (see
        # services._SESSION_VIEWS). Not a login and not tracking: it holds
        # no personal data and lives only in this process's memory.
        sid = request.cookies.get(SESSION_COOKIE)
        new = not (sid and _SID_RE.fullmatch(sid))
        if new:
            sid = secrets.token_urlsafe(16)
        request.state.sid = sid
        response = await call_next(request)
        if new and request.url.path.startswith("/api/"):
            response.set_cookie(SESSION_COOKIE, sid, max_age=SESSION_COOKIE_MAX_AGE,
                                httponly=True, samesite="lax")
        return response

    app.include_router(scoring.router)
    app.include_router(collection.router)
    app.include_router(chat.router)
    app.include_router(details.router)
    app.include_router(research.router)

    # Last, so every API route above wins over the catch-all.
    if frontend_dist is not None and (frontend_dist / "index.html").is_file():
        _serve_frontend(app, frontend_dist)

    return app

app = None
try:
    app = build_app()
except ImportError as e:
    # Never silently: `uvicorn src.api.main:app` would otherwise fail later
    # with an unhelpful "app is None". Usually a missing dependency --
    # `pip install -r requirements.txt`.
    logging.getLogger("truthified").error("Could not build the API app: %s", e)
