
"""
document_ingestion.py — End-to-end PDF ingestion for the Agensi skill.

Pipeline:
  PDF → Text extraction → Chunking → Local embeddings → FAISS storage

This module orchestrates the existing standalone components.
It does not generate answers or depend on the live application.
"""

import logging
from pathlib import Path

from pdf_parser import extract_text_from_pdf, get_pdf_info
from ingestion import chunk_pages
from embeddings import EmbeddingModel
from vector_store import VectorStore

logger = logging.getLogger(__name__)
MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024


class DocumentIngestionPipeline:
    """Process PDFs and store their chunks in a workspace-specific index."""

    def __init__(
        self,
        workspace_dir: str | Path,
        embedding_model: EmbeddingModel | None = None,
    ):
        if workspace_dir is None or not str(workspace_dir).strip():
            raise ValueError("A workspace directory is required.")

        self._workspace_dir = Path(workspace_dir).expanduser().resolve()

        if self._workspace_dir.exists() and not self._workspace_dir.is_dir():
            raise ValueError("Workspace path must be a directory.")

        self._workspace_dir.mkdir(parents=True, exist_ok=True)

        if not self._workspace_dir.is_dir():
            raise ValueError("Workspace path must be a directory.")

        self._embedding_model = embedding_model or EmbeddingModel()

        self._vector_store = VectorStore(
            self._workspace_dir / "vector_store"
        )

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> dict:
        """Extract, chunk, embed, and store a PDF."""

        pdf_path = Path(pdf_path).expanduser()
        
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")

        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
            raise ValueError("chunk_overlap must be a non-negative integer.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller than chunk_size."
            )

        if not pdf_path.is_absolute():
            pdf_path = self._workspace_dir / pdf_path

        pdf_path = pdf_path.resolve()

        if not pdf_path.is_relative_to(self._workspace_dir):
            raise ValueError("PDF must be located inside the assigned workspace.")

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if not pdf_path.is_file():
            raise ValueError("PDF path must point to a regular file.")

        if pdf_path.stat().st_size > MAX_PDF_SIZE_BYTES:
            raise ValueError("PDF exceeds the maximum allowed size of 20 MB.")

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF documents are supported.")

        # 1. Read PDF metadata.
        pdf_info = get_pdf_info(pdf_path)

        # 2. Extract text while preserving page numbers.
        pages = extract_text_from_pdf(pdf_path)

        # 3. Split pages into overlapping chunks.
        chunks = chunk_pages(
            pages,
            document_name=pdf_path.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            raise ValueError(f"No chunks generated from '{pdf_path.name}'.")

        # 4. Generate local embeddings.
        vectors = self._embedding_model.embed_texts(
            [chunk.text for chunk in chunks]
        )

        # 5. Add chunks and vectors to FAISS.
        self._vector_store.add_document(
            document_name=pdf_path.name,
            chunks=chunks,
            vectors=vectors,
        )

        result = {
            "document_name": pdf_path.name,
            "pages_in_pdf": pdf_info["page_count"],
            "pages_extracted": len(pages),
            "chunks_added": len(chunks),
            "total_chunks_in_workspace": self._vector_store.total_chunks,
            "embedding_model": self._embedding_model.model_name,
            "embedding_dimension": self._embedding_model.embedding_dimension,
        }

        logger.info("Document ingestion completed: %s", result)

        return result

    @property
    def vector_store(self) -> VectorStore:
        """Expose the workspace vector store for retrieval."""
        return self._vector_store