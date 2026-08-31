"""
test_retrieval.py — Tests for VectorStore (vector_store.py) and RetrievalPipeline (retrieval.py).

VectorStore tests use real FAISS with tiny 4-dim vectors (no API calls).
RetrievalPipeline tests mock both EmbeddingModel and VectorStore.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from app.rag.vector_store import VectorStore, RetrievedChunk
from app.rag.retrieval import RetrievalPipeline
from app.rag.ingestion import DocumentChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_chunk(text="chunk", doc="test.pdf", page=1, idx=0):
    return DocumentChunk(text=text, document_name=doc, page_number=page, chunk_index=idx)


def unit_vector(values):
    arr = np.array(values, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


# ---------------------------------------------------------------------------
# VectorStore tests
# ---------------------------------------------------------------------------

class TestVectorStore:

    def test_add_single_chunk(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        store.add_chunks([make_chunk()], [unit_vector([1, 0, 0, 0])])
        assert store.total_chunks == 1
        assert store.is_ready is True

    def test_add_multiple_chunks(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        chunks = [make_chunk(idx=i) for i in range(3)]
        vectors = [unit_vector([float(i+1), 0, 0, 0]) for i in range(3)]
        store.add_chunks(chunks, vectors)
        assert store.total_chunks == 3

    def test_mismatched_lengths_raises(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        with pytest.raises(ValueError, match="equal length"):
            store.add_chunks([make_chunk()], [unit_vector([1,0,0,0]), unit_vector([0,1,0,0])])

    def test_dimension_mismatch_raises(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        store.add_chunks([make_chunk(idx=0)], [unit_vector([1,0,0,0])])
        with pytest.raises(ValueError, match="dimension mismatch"):
            store.add_chunks([make_chunk(idx=1)], [unit_vector([1,0,0])])

    def test_empty_add_does_nothing(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        store.add_chunks([], [])
        assert store.total_chunks == 0

    def test_search_returns_most_similar_first(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        chunks = [make_chunk(f"text {i}", idx=i) for i in range(3)]
        vectors = [
            unit_vector([1,0,0,0]),
            unit_vector([0,1,0,0]),
            unit_vector([0,0,1,0]),
        ]
        store.add_chunks(chunks, vectors)
        results = store.search(unit_vector([1,0,0,0]), top_k=3)
        assert results[0].text == "text 0"
        assert results[0].similarity_score > 0.99

    def test_search_respects_top_k(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        chunks = [make_chunk(idx=i) for i in range(5)]
        vectors = [unit_vector([float(i+1),0,0,0]) for i in range(5)]
        store.add_chunks(chunks, vectors)
        results = store.search(unit_vector([1,0,0,0]), top_k=2)
        assert len(results) == 2

    def test_search_clamps_top_k_when_fewer_vectors(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        store.add_chunks([make_chunk()], [unit_vector([1,0,0,0])])
        results = store.search(unit_vector([1,0,0,0]), top_k=100)
        assert len(results) == 1

    def test_search_empty_store_raises(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        with pytest.raises(RuntimeError, match="empty"):
            store.search(unit_vector([1,0,0,0]))

    def test_results_ordered_by_score_descending(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        chunks = [make_chunk(idx=i) for i in range(3)]
        vectors = [unit_vector([1,0,0,0]), unit_vector([0,1,0,0]), unit_vector([0,0,1,0])]
        store.add_chunks(chunks, vectors)
        results = store.search(unit_vector([1,1,0,0]), top_k=3)
        scores = [r.similarity_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_correct_metadata_returned(self, tmp_path):
        store = VectorStore(index_dir=str(tmp_path))
        chunk = DocumentChunk(text="Deadlock text.", document_name="OS.pdf", page_number=9, chunk_index=3)
        store.add_chunks([chunk], [unit_vector([1,0,0,0])])
        result = store.search(unit_vector([1,0,0,0]), top_k=1)[0]
        assert result.document_name == "OS.pdf"
        assert result.page_number == 9
        assert result.chunk_index == 3
        assert result.text == "Deadlock text."

    def test_index_persists_across_instances(self, tmp_path):
        chunk = DocumentChunk(text="Persistent chunk.", document_name="OS.pdf", page_number=1, chunk_index=0)
        store1 = VectorStore(index_dir=str(tmp_path))
        store1.add_chunks([chunk], [unit_vector([1,0,0,0])])

        store2 = VectorStore(index_dir=str(tmp_path))
        assert store2.total_chunks == 1
        result = store2.search(unit_vector([1,0,0,0]), top_k=1)[0]
        assert result.text == "Persistent chunk."


# ---------------------------------------------------------------------------
# RetrievalPipeline tests
# ---------------------------------------------------------------------------

class TestRetrievalPipeline:

    def _make_pipeline(self):
        mock_embed = MagicMock()
        mock_store = MagicMock()
        pipeline = RetrievalPipeline(embedding_model=mock_embed, store=mock_store)
        return pipeline, mock_embed, mock_store

    def _make_chunk(self, text="context", score=0.9):
        return RetrievedChunk(
            text=text, document_name="OS.pdf", page_number=1,
            chunk_index=0, similarity_score=score
        )

    def test_embeds_question_before_search(self):
        pipeline, mock_embed, mock_store = self._make_pipeline()
        mock_embed.embed_text.return_value = [0.1] * 4
        mock_store.search.return_value = [self._make_chunk()]

        pipeline.retrieve("What is a mutex?")

        mock_embed.embed_text.assert_called_once_with("What is a mutex?")

    def test_passes_embedding_to_store_search(self):
        pipeline, mock_embed, mock_store = self._make_pipeline()
        query_vec = [0.5, 0.5, 0.0, 0.0]
        mock_embed.embed_text.return_value = query_vec
        mock_store.search.return_value = [self._make_chunk()]

        pipeline.retrieve("What is a mutex?", top_k=3)

        mock_store.search.assert_called_once_with(query_vec, top_k=3)

    def test_returns_retrieved_chunks(self):
        pipeline, mock_embed, mock_store = self._make_pipeline()
        mock_embed.embed_text.return_value = [0.1] * 4
        expected = [self._make_chunk("result 1"), self._make_chunk("result 2")]
        mock_store.search.return_value = expected

        result = pipeline.retrieve("question?")
        assert result == expected

    def test_empty_question_raises(self):
        pipeline, _, _ = self._make_pipeline()
        with pytest.raises(ValueError, match="empty"):
            pipeline.retrieve("")

    def test_embedding_failure_raises_runtime_error(self):
        pipeline, mock_embed, _ = self._make_pipeline()
        mock_embed.embed_text.side_effect = RuntimeError("API error")
        with pytest.raises(RuntimeError, match="embed"):
            pipeline.retrieve("What is a mutex?")

    def test_store_failure_raises_runtime_error(self):
        pipeline, mock_embed, mock_store = self._make_pipeline()
        mock_embed.embed_text.return_value = [0.1] * 4
        mock_store.search.side_effect = RuntimeError("Store empty")
        with pytest.raises(RuntimeError, match="search"):
            pipeline.retrieve("What is a mutex?")
