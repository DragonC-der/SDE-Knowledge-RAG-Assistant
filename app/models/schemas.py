"""
schemas.py — Pydantic models defining API request and response shapes.

Why Pydantic?
- Automatic validation: wrong types are rejected with clear error messages
- Automatic serialization: Python objects → JSON responses
- Self-documenting: FastAPI reads these to generate OpenAPI/Swagger docs
- Single source of truth: the schema IS the contract

Each schema has a Config class with json_schema_extra showing a realistic example.
FastAPI uses this to populate the Swagger UI "Example Value" fields.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ---------------------------------------------------------------------------
# Shared sub-models
# ---------------------------------------------------------------------------

class SourceDocument(BaseModel):
    """Metadata about a chunk that was retrieved and used in the answer."""

    document_name: str = Field(description="Original filename of the uploaded PDF.")
    page_number: Optional[int] = Field(
        default=None,
        description="1-indexed page number the chunk came from. None if unavailable."
    )
    chunk_index: int = Field(
        description="0-indexed position of this chunk within the document."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "document_name": "Operating_Systems.pdf",
                "page_number": 42,
                "chunk_index": 17
            }
        }
    }


# ---------------------------------------------------------------------------
# POST /documents/upload
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    """
    Response returned after successfully ingesting a document.
    Tells the caller what was extracted and stored.
    """

    message: str = Field(description="Human-readable success message.")
    document_name: str = Field(description="The filename as stored.")
    chunks_created: int = Field(
        description=(
            "Number of chunks the document was split into. "
            "Each chunk becomes one vector in the FAISS index."
        )
    )
    pages_processed: int = Field(description="Number of PDF pages that contained text.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Document ingested successfully.",
                "document_name": "Operating_Systems.pdf",
                "chunks_created": 87,
                "pages_processed": 34
            }
        }
    }


# ---------------------------------------------------------------------------
# POST /ask
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    """Request body for the question-answering endpoint."""

    question: str = Field(
        min_length=3,
        max_length=1000,
        description="The question to answer using the uploaded documents."
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description=(
            "Override the default number of chunks to retrieve. "
            "If omitted, the server default (from config) is used."
        )
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What is the difference between a semaphore and a mutex?",
                "top_k": 4
            }
        }
    }


class AskResponse(BaseModel):
    """
    Response from the question-answering endpoint.

    The answer is grounded in the retrieved chunks.
    Sources tell the caller which documents/pages were used.
    """

    answer: str = Field(
        description=(
            "The LLM-generated answer, grounded in the retrieved context. "
            "If context was insufficient, the answer will say so explicitly."
        )
    )
    sources: list[SourceDocument] = Field(
        description="The chunks that were retrieved and provided as context to the LLM."
    )
    question: str = Field(description="Echo of the original question.")
    chunks_retrieved: int = Field(
        description="Number of chunks actually retrieved (may be less than top_k if index is small)."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "answer": (
                    "A mutex is a locking mechanism that ensures only one thread can "
                    "access a resource at a time. A semaphore is a signaling mechanism "
                    "that can allow multiple threads up to a defined count..."
                ),
                "sources": [
                    {"document_name": "Operating_Systems.pdf", "page_number": 42, "chunk_index": 17},
                    {"document_name": "Operating_Systems.pdf", "page_number": 43, "chunk_index": 18}
                ],
                "question": "What is the difference between a semaphore and a mutex?",
                "chunks_retrieved": 4
            }
        }
    }


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Health check response. Used by load balancers and monitoring systems."""

    status: str = Field(description="'ok' if the service is running normally.")
    index_loaded: bool = Field(
        description="True if the FAISS index is loaded and has at least one vector."
    )
    total_chunks: int = Field(
        description="Total number of chunks currently stored in the vector index."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "ok",
                "index_loaded": True,
                "total_chunks": 342
            }
        }
    }
