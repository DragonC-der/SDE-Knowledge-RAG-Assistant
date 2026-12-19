"""
api/documents.py — POST /documents/upload

HTTP concerns only:
  - Validate file type and size
  - Save to disk temporarily
  - Delegate to RAGService.ingest_document()
  - Map results/exceptions to HTTP responses
  - Clean up temp file

All pipeline logic lives in app/services/rag_service.py.
"""

import logging
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, status
from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.models.schemas import UploadResponse
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)
router = APIRouter()

# One service instance reused across requests — holds embedding model connection
_rag_service = RAGService()


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a PDF document",
    description=(
        "Upload a PDF file. The system extracts text, chunks it, embeds the chunks, "
        "and stores them in the vector index. Once ingested, the document is "
        "searchable via POST /ask."
    ),
)
async def upload_document(
    file: UploadFile = File(..., description="PDF file to ingest."),
) -> UploadResponse:
    """
    Ingest a PDF into the vector store.

    Request:  multipart/form-data, field "file" (PDF)
    Response: UploadResponse (201 Created)

    Status codes:
      201 — successfully ingested
      400 — not a PDF / empty / too large / no extractable text / corrupted
      500 — embedding API failure or disk error
    """

    # --- Validate content type ---
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid file type: '{file.content_type}'. "
                "Only PDF files are accepted."
            ),
        )

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must have a .pdf extension.",
        )

    # --- Read and size-check ---
    file_bytes = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"File size ({len(file_bytes) / 1024 / 1024:.1f} MB) exceeds "
                f"the {settings.max_upload_size_mb} MB limit."
            ),
        )

    # --- Save to disk (PyMuPDF requires a file path, not a byte stream) ---
    safe_filename = Path(file.filename).name.replace(' ', '_')  # strip spaces — spaces break temp path handling
    temp_path = Path(settings.upload_dir) / safe_filename

    try:
        Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
        with open(temp_path, "wb") as f:
            f.write(file_bytes)
        logger.info(f"Saved upload: {temp_path} ({len(file_bytes)} bytes)")
    except OSError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {e}",
        )

    # --- Delegate to service layer ---
    try:
        # Blocking work (PDF parse + embedding API calls) must not run on the event loop,
        # or /health stops answering and Render restarts the instance.
        result = await run_in_threadpool(_rag_service.ingest_document, temp_path)

        return UploadResponse(
            message="Document ingested successfully.",
            document_name=result.document_name,
            chunks_created=result.chunks_created,
            pages_processed=result.pages_processed,
        )

    except ValueError as e:
        # No extractable text, scanned PDF, zero chunks
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    except RuntimeError as e:
        # PyMuPDF parse failure or OpenAI embedding failure
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )

    finally:
        # Always clean up temp file — success or failure
        if temp_path.exists():
            os.remove(temp_path)
            logger.debug(f"Cleaned up temp file: {temp_path}")
