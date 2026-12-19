"""
main.py — FastAPI application entry point.

Registers all routers, configures CORS, and handles startup logic.
Contains no business logic — only wiring.

CORS is required because the frontend (a file opened in the browser or
served from a different port) makes requests to this API from a different
origin. Without CORS headers, the browser blocks every request.

Development:  allow all origins (*)
Production:   replace * with your actual frontend domain
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    import os
    logger.info(f"Starting {settings.app_name}")
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.vector_store_path, exist_ok=True)
    logger.info(f"Upload dir   : {settings.upload_dir}")
    logger.info(f"Vector store : {settings.vector_store_path}")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=settings.app_name,
    description=(
        "A RAG-based assistant that answers questions grounded in your uploaded "
        "technical documents. Upload PDFs, then ask questions — answers are "
        "sourced from the documents, not the LLM's training data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────
# Why: The frontend is a static HTML file opened from disk (file://) or
# served from a different port (e.g. 5500). Browsers enforce the Same-Origin
# Policy and block cross-origin requests unless the server explicitly allows
# them via these headers.
#
# allow_origins=["*"]   — allow any origin (fine for local development)
# allow_methods=[...]   — allow GET, POST (what our API uses)
# allow_headers=[...]   — allow Content-Type (required for JSON POST body)
#
# For production: replace "*" with your deployed frontend URL, e.g.:
#   allow_origins=["https://your-app.vercel.app"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

# ── Routers ───────────────────────────────────────────────────────────────
from app.api.health import router as health_router       # noqa: E402
from app.api.documents import router as documents_router # noqa: E402
from app.api.ask import router as ask_router             # noqa: E402

app.include_router(health_router,    tags=["Health"])
app.include_router(documents_router, prefix="/documents", tags=["Documents"])
app.include_router(ask_router,       tags=["Query"])


@app.get("/api", include_in_schema=False)
async def api_info():
    return {"app": settings.app_name, "docs": "/docs", "health": "/health"}


# ── Serve the frontend from the same origin ───────────────────────────────
# One URL for UI + API: works from any device, no CORS or API-URL setup.
# Mounted last so it never shadows /health, /ask, /documents or /docs.
from pathlib import Path as _Path                          # noqa: E402
from fastapi.staticfiles import StaticFiles                # noqa: E402

_FRONTEND = _Path(__file__).resolve().parent.parent / "frontend"
if _FRONTEND.is_dir():
    app.mount("/", StaticFiles(directory=_FRONTEND, html=True), name="frontend")
