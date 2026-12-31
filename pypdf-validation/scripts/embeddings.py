
"""
embeddings.py — Local semantic embedding model for the Agensi skill.

Uses Sentence Transformers instead of external embedding APIs.
Default model: all-MiniLM-L6-v2 (384 dimensions).
"""

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32


class EmbeddingModel:
    """Generate normalized semantic embeddings locally."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self._model_name = model_name

        try:
            self._model = SentenceTransformer(model_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load local embedding model '{model_name}': {e}"
            ) from e

        self._dimension = self._model.get_embedding_dimension()

        logger.info(
            "Local embedding model initialized: model=%s, dimensions=%s",
            self._model_name,
            self._dimension,
        )

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text.")

        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts in batches."""
        if not texts:
            raise ValueError("texts list cannot be empty.")

        empty = [i for i, text in enumerate(texts) if not text or not text.strip()]
        if empty:
            raise ValueError(f"Empty texts at indices {empty}.")

        try:
            vectors = self._model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            vectors = np.asarray(vectors, dtype=np.float32)

            return vectors.tolist()

        except Exception as e:
            raise RuntimeError(f"Local embedding generation failed: {e}") from e

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dimension(self) -> int:
        return self._dimension


def get_embedding_dimension(model_name: str = DEFAULT_MODEL_NAME) -> int:
    """Return the embedding dimension for the selected model."""
    try:
        model = SentenceTransformer(model_name)
        return model.get_sentence_embedding_dimension()
    except Exception as e:
        raise RuntimeError(
            f"Could not determine embedding dimension for '{model_name}': {e}"
        ) from e