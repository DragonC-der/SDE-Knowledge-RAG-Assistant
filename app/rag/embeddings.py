"""
embeddings.py — Embedding model wrapper supporting OpenAI and Google Gemini.

Gemini free tier: 1500 requests/day, no credit card needed.
Uses google-genai SDK with default api_version (v1beta) which supports
text-embedding-004 and batchEmbedContents.

Provider selected via LLM_PROVIDER in .env:
  LLM_PROVIDER=gemini  → text-embedding-004 (768 dims)
  LLM_PROVIDER=openai  → text-embedding-3-small (1536 dims)
"""

import logging
from app.config import settings

logger = logging.getLogger(__name__)

BATCH_SIZE = 100


class EmbeddingModel:

    def __init__(self):
        self._provider = settings.llm_provider.lower()

        if self._provider == "gemini":
            self._setup_gemini()
        else:
            self._setup_openai()

        logger.info(
            f"EmbeddingModel initialized: provider={self._provider}, "
            f"model={self._model}"
        )

    def _setup_openai(self):
        from openai import OpenAI
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.embedding_model

    def _setup_gemini(self):
        from google import genai
        from google.genai import types as _types
        # Use default api_version (v1beta) — text-embedding-004 is only
        # available on v1beta, not v1.
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=_types.HttpOptions(timeout=60_000),  # ms; never hang forever
        )
        self._model = settings.gemini_embedding_model

    def embed_text(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text.")
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            raise ValueError("texts list cannot be empty.")
        empty = [i for i, t in enumerate(texts) if not t or not t.strip()]
        if empty:
            raise ValueError(f"Empty texts at indices {empty}.")

        if self._provider == "gemini":
            return self._embed_gemini(texts)
        return self._embed_openai(texts)

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        from openai import APIError, RateLimitError, APITimeoutError

        all_vectors = []
        for batch_start in range(0, len(texts), BATCH_SIZE):
            batch = texts[batch_start: batch_start + BATCH_SIZE]
            try:
                response = self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                    encoding_format="float",
                )
            except RateLimitError as e:
                raise RuntimeError(f"OpenAI rate limit hit: {e}") from e
            except APITimeoutError as e:
                raise RuntimeError(f"OpenAI API timed out: {e}") from e
            except APIError as e:
                raise RuntimeError(f"OpenAI API error: {e}") from e

            sorted_embeddings = sorted(response.data, key=lambda e: e.index)
            all_vectors.extend([emb.embedding for emb in sorted_embeddings])

        return all_vectors

    def _embed_gemini(self, texts: list[str]) -> list[list[float]]:
        """
        Gemini batch embedding via batchEmbedContents (v1beta).
        Passes list directly — SDK handles batching internally.
        text-embedding-004 produces 768-dimensional vectors.
        """
        BATCH_SIZE = 100  # Gemini rejects more than 100 texts per request
        try:
            vectors: list[list[float]] = []
            for i in range(0, len(texts), BATCH_SIZE):
                result = self._client.models.embed_content(
                    model=self._model,
                    contents=texts[i:i + BATCH_SIZE],
                )
                vectors.extend(e.values for e in result.embeddings)
            return vectors
        except Exception as e:
            raise RuntimeError(f"Gemini embedding error: {e}") from e

    @property
    def model_name(self) -> str:
        return self._model


def get_embedding_dimension(model: str = None) -> int:
    model = model or (
        settings.gemini_embedding_model
        if settings.llm_provider == "gemini"
        else settings.embedding_model
    )
    dimensions = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
        "text-embedding-004":      768,
        "gemini-embedding-001":    768,
    }
    if model not in dimensions:
        raise ValueError(f"Unknown embedding model: '{model}'.")
    return dimensions[model]
