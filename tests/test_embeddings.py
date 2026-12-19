"""
test_embeddings.py — Unit tests for EmbeddingModel.

Key testing principle: we NEVER call the real OpenAI API in unit tests.
Reasons:
  1. Cost — every test run charges real money
  2. Flakiness — tests would fail if OpenAI has an outage
  3. Speed — API calls add seconds; unit tests should run in milliseconds
  4. Determinism — real API could return slightly different vectors over time

We mock `openai.OpenAI` and control exactly what it returns.
The tests verify OUR logic: batching, sorting, error handling, validation.
They do NOT test that OpenAI's API works — that's OpenAI's job.
"""

import pytest
from unittest.mock import MagicMock, patch

from app.rag.embeddings import EmbeddingModel, get_embedding_dimension, BATCH_SIZE


# ---------------------------------------------------------------------------
# Helpers — build mock OpenAI response objects
# ---------------------------------------------------------------------------

def make_mock_embedding(index: int, dim: int = 8) -> MagicMock:
    """
    Create a mock Embedding object as returned by the OpenAI SDK.
    We use dim=8 instead of 1536 — tests don't care about real dimensions,
    just the structure.
    """
    emb = MagicMock()
    emb.index = index
    emb.embedding = [float(index) * 0.1] * dim  # Distinct value per index for testing
    return emb


def make_mock_response(count: int, dim: int = 8) -> MagicMock:
    """Create a mock CreateEmbeddingResponse with `count` embeddings."""
    response = MagicMock()
    response.data = [make_mock_embedding(i, dim) for i in range(count)]
    return response


def make_model_with_mock_client() -> tuple[EmbeddingModel, MagicMock]:
    """
    Create an EmbeddingModel with a mocked OpenAI client.
    Returns (model, mock_create_fn) so tests can configure return values.
    """
    with patch("app.rag.embeddings.settings") as ms, patch("openai.OpenAI") as MockOpenAI:
        ms.llm_provider = "openai"
        ms.openai_api_key = "fake"
        ms.embedding_model = "text-embedding-3-small"
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client
        model = EmbeddingModel()
    return model, mock_client.embeddings.create


# ---------------------------------------------------------------------------
# Tests: embed_text
# ---------------------------------------------------------------------------

class TestEmbedText:

    def test_returns_vector_for_valid_text(self):
        model, mock_create = make_model_with_mock_client()
        mock_create.return_value = make_mock_response(count=1)

        result = model.embed_text("What is a mutex?")

        assert isinstance(result, list)
        assert all(isinstance(v, float) for v in result)
        mock_create.assert_called_once()

    def test_raises_on_empty_string(self):
        model, _ = make_model_with_mock_client()
        with pytest.raises(ValueError, match="Cannot embed empty text"):
            model.embed_text("")

    def test_raises_on_whitespace_only(self):
        model, _ = make_model_with_mock_client()
        with pytest.raises(ValueError, match="Cannot embed empty text"):
            model.embed_text("   \n  ")

    def test_single_text_calls_api_once(self):
        model, mock_create = make_model_with_mock_client()
        mock_create.return_value = make_mock_response(count=1)

        model.embed_text("Some question here.")

        assert mock_create.call_count == 1


# ---------------------------------------------------------------------------
# Tests: embed_texts (batching)
# ---------------------------------------------------------------------------

class TestEmbedTexts:

    def test_returns_one_vector_per_input(self):
        model, mock_create = make_model_with_mock_client()
        texts = ["mutex", "semaphore", "deadlock"]
        mock_create.return_value = make_mock_response(count=3)

        results = model.embed_texts(texts)

        assert len(results) == 3

    def test_empty_list_raises(self):
        model, _ = make_model_with_mock_client()
        with pytest.raises(ValueError, match="texts list cannot be empty"):
            model.embed_texts([])

    def test_empty_string_in_list_raises(self):
        model, _ = make_model_with_mock_client()
        with pytest.raises(ValueError, match="indices"):
            model.embed_texts(["valid text", "", "another valid"])

    def test_batching_splits_into_multiple_api_calls(self):
        """
        If we have more texts than BATCH_SIZE, multiple API calls must be made.
        This verifies our batching logic works correctly.
        """
        model, mock_create = make_model_with_mock_client()

        # Create exactly BATCH_SIZE + 1 texts to force 2 batches
        texts = [f"text number {i}" for i in range(BATCH_SIZE + 1)]

        # First call returns BATCH_SIZE embeddings, second returns 1
        mock_create.side_effect = [
            make_mock_response(count=BATCH_SIZE),
            make_mock_response(count=1),
        ]

        results = model.embed_texts(texts)

        # Should have made exactly 2 API calls
        assert mock_create.call_count == 2
        # Should have collected all vectors
        assert len(results) == BATCH_SIZE + 1

    def test_vectors_sorted_by_index(self):
        """
        The API may return embeddings out of order.
        We must sort by .index to return vectors in input order.
        """
        model, mock_create = make_model_with_mock_client()

        # Return embeddings in REVERSE order — index 1 before index 0
        response = MagicMock()
        emb0 = make_mock_embedding(index=0)
        emb0.embedding = [1.0, 0.0]  # Distinctive value for index 0
        emb1 = make_mock_embedding(index=1)
        emb1.embedding = [0.0, 1.0]  # Distinctive value for index 1
        response.data = [emb1, emb0]  # Reversed order
        mock_create.return_value = response

        results = model.embed_texts(["first text", "second text"])

        # Despite reversed API response, results must be in input order:
        # index 0 first, index 1 second
        assert results[0] == [1.0, 0.0], "First vector should correspond to first input"
        assert results[1] == [0.0, 1.0], "Second vector should correspond to second input"


# ---------------------------------------------------------------------------
# Tests: error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:

    def test_rate_limit_raises_runtime_error(self):
        from openai import RateLimitError
        model, mock_create = make_model_with_mock_client()
        mock_create.side_effect = RateLimitError(
            message="Rate limit exceeded",
            response=MagicMock(status_code=429),
            body={}
        )
        with pytest.raises(RuntimeError, match="rate limit"):
            model.embed_texts(["some text"])

    def test_api_timeout_raises_runtime_error(self):
        from openai import APITimeoutError
        model, mock_create = make_model_with_mock_client()
        mock_create.side_effect = APITimeoutError(request=MagicMock())
        with pytest.raises(RuntimeError, match="timed out"):
            model.embed_texts(["some text"])


# ---------------------------------------------------------------------------
# Tests: get_embedding_dimension
# ---------------------------------------------------------------------------

class TestGetEmbeddingDimension:

    def test_known_model_returns_correct_dimension(self):
        assert get_embedding_dimension("text-embedding-3-small") == 1536
        assert get_embedding_dimension("text-embedding-3-large") == 3072
        assert get_embedding_dimension("text-embedding-ada-002") == 1536

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown embedding model"):
            get_embedding_dimension("gpt-4o-mini")  # Not an embedding model
