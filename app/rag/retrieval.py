"""
retrieval.py — Query-side retrieval orchestration.

Responsibility:
  Given a user question (string), produce a ranked list of RetrievedChunks.

  This module owns the retrieval *pipeline*:
    question (str)
      → embed via EmbeddingModel
      → similarity search via VectorStore
      → list[RetrievedChunk]

  It does NOT own:
    - Storage (VectorStore in vector_store.py)
    - Source formatting (source_tracking.py)
    - Answer generation (generation.py)

Why separate retrieval.py from vector_store.py?
  vector_store.py = storage concern  (add vectors, search by vector)
  retrieval.py    = pipeline concern (question → embedding → search → chunks)

  This separation means:
    - VectorStore is testable with raw vectors (no embedding model needed)
    - Retrieval pipeline is testable by mocking VectorStore and EmbeddingModel
    - Swapping the embedding model only touches retrieval.py
    - Swapping the vector store only touches vector_store.py
"""

import logging

from app.config import settings
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import VectorStore, RetrievedChunk, vector_store

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """
    Orchestrates the query-side RAG pipeline.

    Usage:
        pipeline = RetrievalPipeline()
        chunks = pipeline.retrieve("What is a semaphore?", top_k=4)
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        store: VectorStore | None = None,
    ):
        # Accept injected dependencies for testability.
        # Default to module-level singletons for production use.
        self._embedding_model = embedding_model or EmbeddingModel()
        self._store = store or vector_store

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the most relevant chunks for a user question.

        Pipeline:
          1. Embed the question → query vector (same model as ingestion)
          2. Similarity search in VectorStore → top-K RetrievedChunks
          3. Return chunks ordered by similarity (best first)

        Args:
            question: The user's raw question string.
            top_k:    Number of chunks to retrieve. Defaults to settings.top_k.

        Returns:
            List of RetrievedChunk ordered by similarity score descending.

        Raises:
            ValueError:  If question is empty.
            RuntimeError: If embedding fails or vector store is empty.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        top_k = top_k or settings.top_k

        logger.info(f"Retrieving top-{top_k} chunks for: {question[:80]}")

        # Step 1: Embed the question
        # Must use the same model that embedded the documents at ingestion time.
        # Different models → incompatible vector spaces → meaningless similarity scores.
        try:
            query_vector = self._embedding_model.embed_text(question)
        except RuntimeError as e:
            raise RuntimeError(f"Failed to embed question: {e}") from e

        # Step 2: Search
        try:
            chunks = self._store.search(query_vector, top_k=top_k)
        except RuntimeError as e:
            raise RuntimeError(f"Vector store search failed: {e}") from e

        logger.info(
            f"Retrieved {len(chunks)} chunks. "
            f"Top score: {chunks[0].similarity_score:.4f}" if chunks else
            "Retrieved 0 chunks."
        )

        return chunks
