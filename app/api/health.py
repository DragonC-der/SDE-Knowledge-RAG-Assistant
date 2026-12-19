"""
api/health.py — GET /health endpoint.

Extracted into its own file so each file owns exactly one endpoint.
Health checks are read-only, fast, and have no dependencies on pipeline
components — they only inspect the vector store's in-memory state.

HTTP method: GET (read-only, idempotent, no side effects)
Always returns 200 — even when the index is empty.
An empty index is not a service failure; it's a valid first-run state.
Load balancers use this to decide whether to route traffic here.
"""

from fastapi import APIRouter

from app.models.schemas import HealthResponse
from app.rag.vector_store import vector_store

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description=(
        "Returns service status and vector index statistics. "
        "Used by load balancers, monitoring systems, and Docker HEALTHCHECK."
    ),
)
async def health_check() -> HealthResponse:
    """
    Return service health and index statistics.

    Always 200 if the process is running.
    index_loaded=False means no documents have been uploaded yet.
    """
    return HealthResponse(
        status="ok",
        index_loaded=vector_store.is_ready,
        total_chunks=vector_store.total_chunks,
    )


@router.get("/documents", summary="List indexed documents")
async def list_documents() -> list[dict]:
    """Documents currently in the index (used by the UI to sync its sidebar)."""
    return vector_store.list_documents()


@router.delete("/documents/reset", summary="Delete all indexed data")
async def reset_documents() -> dict:
    """Wipe the vector index. Handy for demos; irreversible."""
    vector_store.reset()
    return {"message": "Index reset.", "total_chunks": 0}
