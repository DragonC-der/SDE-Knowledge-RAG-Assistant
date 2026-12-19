"""
api/ask.py — POST /ask

HTTP concerns only:
  - Validate request body (Pydantic AskRequest)
  - Guard: index must be non-empty before querying
  - Delegate to RAGService.answer_question()
  - Map AnswerResult → AskResponse
  - Map exceptions to HTTP status codes

All pipeline logic lives in app/services/rag_service.py.
"""

import logging

from fastapi import APIRouter, HTTPException, status
from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.models.schemas import AskRequest, AskResponse, SourceDocument
from app.rag.vector_store import vector_store
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)
router = APIRouter()

_rag_service = RAGService()


@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question about uploaded documents",
    description=(
        "Submit a question. The system retrieves the most relevant chunks "
        "from uploaded documents and generates a grounded answer. "
        "At least one document must be uploaded first."
    ),
)
async def ask_question(body: AskRequest) -> AskResponse:
    """
    Answer a question using the RAG pipeline.

    Request body: { "question": "...", "top_k": 4 }  (top_k optional)
    Response:     { "answer": "...", "sources": [...], "question": "...", "chunks_retrieved": N }

    Status codes:
      200 — answer generated (even "I don't know" is a valid 200)
      422 — Pydantic validation failure (question missing/too short/too long)
      500 — embedding or LLM API failure
      503 — no documents uploaded yet
    """

    # Guard: 503 if index is empty
    # 503 (Service Unavailable) is more accurate than 400 here —
    # the request is valid but the service can't fulfil it until docs are uploaded.
    if not vector_store.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "No documents have been uploaded yet. "
                "Upload at least one PDF via POST /documents/upload first."
            ),
        )

    top_k = body.top_k or settings.top_k

    try:
        result = await run_in_threadpool(
            _rag_service.answer_question,
            question=body.question,
            top_k=top_k,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )

    # Map service SourceDocument → schema SourceDocument
    sources = [
        SourceDocument(
            document_name=s.document_name,
            page_number=s.page_number,
            chunk_index=s.chunk_index,
        )
        for s in result.sources
    ]

    return AskResponse(
        answer=result.answer,
        sources=sources,
        question=body.question,
        chunks_retrieved=result.chunks_retrieved,
    )
