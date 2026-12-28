
"""
retrieval.py — Local semantic retrieval for the SDE Interview Preparation skill.

Pipeline:
  1. Accept a user's question.
  2. Generate a local embedding using Sentence Transformers.
  3. Search the workspace's FAISS vector store.
  4. Return the top-K relevant chunks with source metadata.

The agent handles reasoning and answer generation.
"""

import logging
from pathlib import Path

from embeddings import EmbeddingModel
from vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """Orchestrates local embedding generation and FAISS retrieval."""

    def __init__(
        self,
        index_dir: str | Path,
        embedding_model: EmbeddingModel | None = None,
        vector_store: VectorStore | None = None,
    ):
        self._embedding_model = embedding_model or EmbeddingModel()
        self._vector_store = vector_store or VectorStore(index_dir)

    def retrieve(
        self,
        question: str,
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Return the top-K chunks ranked by cosine similarity."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not self._vector_store.is_ready:
            raise RuntimeError(
                "Retrieval index is empty. Ingest documents before querying."
            )

        query_vector = self._embedding_model.embed_text(question.strip())

        results = self._vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
        )

        logger.info(
            "Retrieved %d chunks for question.",
            len(results),
        )

        return results