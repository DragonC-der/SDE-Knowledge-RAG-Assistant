"""
rag_service.py — Service layer orchestrating the full RAG pipelines.

Responsibility:
  Coordinate all RAG components for both the ingestion and query pipelines.
  API handlers delegate to this service; they handle only HTTP concerns.

Why a service layer?
  Without it, API handlers directly call chunk_pages(), embed_texts(),
  vector_store.add_chunks(), retrieval.retrieve(), generator.generate()
  in sequence — mixing HTTP concerns with business logic.

  With it:
    api/documents.py  →  rag_service.ingest_document()  →  rag/*
    api/ask.py        →  rag_service.answer_question()  →  rag/*

  Benefits:
    - API handlers stay thin (validate input → call service → return response)
    - Full pipeline is testable without spinning up an HTTP server
    - Future: reuse service from a CLI tool, background job, or websocket handler
    - Single place to add cross-cutting concerns (logging, metrics, caching)

Ingestion pipeline:
  file_path → pdf_parser → chunker → embedder → vector_store

Query pipeline:
  question → retrieval_pipeline → source_tracker → generator → answer
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.rag.pdf_parser import extract_text_from_pdf
from app.rag.ingestion import chunk_pages, DocumentChunk
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import vector_store, VectorStore
from app.rag.retrieval import RetrievalPipeline
from app.rag.generation import AnswerGenerator
from app.rag.source_tracking import extract_sources, filter_by_score, SourceDocument

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Summary returned after successfully ingesting a document."""
    document_name: str
    chunks_created: int
    pages_processed: int


@dataclass
class AnswerResult:
    """Full answer result returned to the API layer."""
    answer: str
    sources: list[SourceDocument]
    chunks_retrieved: int


class RAGService:
    """
    Orchestrates the ingestion and query RAG pipelines.

    Dependencies are injected for testability — tests can pass mock
    components without touching the real OpenAI API or FAISS index.

    Usage:
        service = RAGService()

        # Ingest
        result = service.ingest_document("path/to/file.pdf")

        # Query
        result = service.answer_question("What is a semaphore?")
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        store: VectorStore | None = None,
        generator: AnswerGenerator | None = None,
    ):
        self._embedding_model = embedding_model or EmbeddingModel()
        self._store = store or vector_store
        self._generator = generator or AnswerGenerator()
        self._retrieval = RetrievalPipeline(
            embedding_model=self._embedding_model,
            store=self._store,
        )

    # -------------------------------------------------------------------------
    # Ingestion pipeline
    # -------------------------------------------------------------------------

    def ingest_document(self, file_path: str | Path) -> IngestionResult:
        """
        Run the full ingestion pipeline for a PDF file.

        Pipeline:
          1. Extract text per page (PyMuPDF)
          2. Split into overlapping chunks (RecursiveCharacterTextSplitter)
          3. Embed all chunks in batches (OpenAI Embeddings API)
          4. Store vectors + metadata in FAISS (VectorStore)

        Args:
            file_path: Path to the saved PDF file on disk.

        Returns:
            IngestionResult with document name, chunk count, page count.

        Raises:
            ValueError:   PDF has no extractable text (scanned/image-only).
            RuntimeError: PyMuPDF parse failure or OpenAI API error.
        """
        file_path = Path(file_path)
        document_name = file_path.name

        logger.info(f"Starting ingestion: {document_name}")

        # Step 1: Extract text
        pages = extract_text_from_pdf(file_path)
        logger.info(f"Extracted {len(pages)} pages from {document_name}")

        # Step 2: Chunk
        chunks: list[DocumentChunk] = chunk_pages(pages, document_name=document_name)
        if not chunks:
            raise ValueError(
                f"Document '{document_name}' produced no chunks after processing."
            )
        logger.info(f"Created {len(chunks)} chunks from {document_name}")

        # Step 3: Embed
        texts = [chunk.text for chunk in chunks]
        vectors = self._embedding_model.embed_texts(texts)
        logger.info(f"Embedded {len(vectors)} chunk vectors")

        # Step 4: Store
        self._store.add_chunks(chunks, vectors)
        logger.info(
            f"Ingestion complete: {document_name} → "
            f"{len(chunks)} chunks, {len(pages)} pages"
        )

        return IngestionResult(
            document_name=document_name,
            chunks_created=len(chunks),
            pages_processed=len(pages),
        )

    # -------------------------------------------------------------------------
    # Query pipeline
    # -------------------------------------------------------------------------

    def answer_question(
        self,
        question: str,
        top_k: int | None = None,
    ) -> AnswerResult:
        """
        Run the full query pipeline and return a grounded answer.

        Pipeline:
          1. Retrieve top-K relevant chunks (embed question → similarity search)
          2. Filter low-relevance chunks (optional score threshold)
          3. Extract and deduplicate source documents
          4. Generate grounded answer (prompt construction → LLM)

        Args:
            question: The user's question string.
            top_k:    Number of chunks to retrieve. Defaults to settings.top_k.

        Returns:
            AnswerResult with answer text, deduplicated sources, chunk count.

        Raises:
            ValueError:   Question is empty.
            RuntimeError: Vector store empty, embedding failure, or LLM failure.
        """
        top_k = top_k or settings.top_k

        logger.info(f"Answering: {question[:80]}")

        # Step 1: Retrieve
        chunks = self._retrieval.retrieve(question, top_k=top_k)

        # Step 2: Filter (default threshold=0.0 means no filtering)
        # Raise threshold (e.g. 0.5) in production to avoid low-quality context
        chunks = filter_by_score(chunks, min_score=0.0)

        # Step 3: Extract sources
        sources = extract_sources(chunks)

        # Step 4: Generate
        # If chunks is empty after filtering, generate() handles it gracefully:
        # the system prompt instructs the LLM to say context is insufficient.
        answer = self._generator.generate(question=question, chunks=chunks)

        logger.info(
            f"Answer generated ({len(answer)} chars) "
            f"from {len(chunks)} chunks, {len(sources)} sources"
        )

        return AnswerResult(
            answer=answer,
            sources=sources,
            chunks_retrieved=len(chunks),
        )
