"""QdrantVectorStore against Qdrant's in-process ':memory:' engine (no account needed)."""
import numpy as np
import pytest
from qdrant_client import QdrantClient

from app.rag.ingestion import DocumentChunk
from app.rag.vector_store import QdrantVectorStore, VectorStore, create_vector_store

DIM = 8


def chunk(doc, page, idx, text):
    return DocumentChunk(text=text, document_name=doc, page_number=page, chunk_index=idx)


def basis(i):
    v = np.zeros(DIM, dtype="float32"); v[i] = 1.0
    return v.tolist()


@pytest.fixture
def store():
    return QdrantVectorStore(client=QdrantClient(":memory:"), collection="t")


def test_empty_store_state(store):
    assert store.total_chunks == 0 and not store.is_ready and store.list_documents() == []
    with pytest.raises(RuntimeError, match="empty"):
        store.search(basis(0))


def test_add_and_search_returns_best_match_first(store):
    store.add_chunks([chunk("a.pdf", 1, 0, "alpha"), chunk("a.pdf", 2, 1, "beta"), chunk("b.pdf", 1, 0, "gamma")],
                     [basis(0), basis(1), basis(2)])
    assert store.total_chunks == 3 and store.is_ready
    res = store.search(basis(1), top_k=2)
    assert len(res) == 2
    assert (res[0].text, res[0].document_name, res[0].page_number, res[0].chunk_index) == ("beta", "a.pdf", 2, 1)
    assert res[0].similarity_score == pytest.approx(1.0, abs=1e-5)
    assert res[0].similarity_score >= res[1].similarity_score


def test_scores_match_faiss(store, tmp_path):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(10, DIM)).tolist()
    chunks = [chunk("a.pdf", 1, i, f"t{i}") for i in range(10)]
    faiss_store = VectorStore(index_dir=str(tmp_path))
    faiss_store.add_chunks(chunks, vecs); store.add_chunks(chunks, vecs)
    q = rng.normal(size=DIM).tolist()
    f = [(r.text, round(r.similarity_score, 4)) for r in faiss_store.search(q, 4)]
    qd = [(r.text, round(r.similarity_score, 4)) for r in store.search(q, 4)]
    assert f == qd


def test_multiple_uploads_never_overwrite(store):
    for n in range(3):
        store.add_chunks([chunk(f"d{n}.pdf", 1, 0, f"x{n}"), chunk(f"d{n}.pdf", 1, 1, f"y{n}")], [basis(n), basis(n + 3)])
    assert store.total_chunks == 6


def test_more_than_one_batch(store):
    n = 250
    rng = np.random.default_rng(1)
    store.add_chunks([chunk("big.pdf", i // 10 + 1, i, f"c{i}") for i in range(n)], rng.normal(size=(n, DIM)).tolist())
    assert store.total_chunks == n
    assert store.list_documents() == [{"name": "big.pdf", "pages": 25, "chunks": n}]


def test_list_documents(store):
    store.add_chunks([chunk("a.pdf", 1, 0, "p"), chunk("a.pdf", 2, 1, "q"), chunk("b.pdf", 1, 0, "r")],
                     [basis(0), basis(1), basis(2)])
    docs = {d["name"]: d for d in store.list_documents()}
    assert docs["a.pdf"] == {"name": "a.pdf", "pages": 2, "chunks": 2}
    assert docs["b.pdf"] == {"name": "b.pdf", "pages": 1, "chunks": 1}


def test_reset_then_reuse_with_new_dimension(store):
    store.add_chunks([chunk("a.pdf", 1, 0, "p")], [basis(0)])
    store.reset()
    assert store.total_chunks == 0 and not store.is_ready
    store.reset()  # idempotent
    store.add_chunks([chunk("a.pdf", 1, 0, "p")], [[1.0, 0.0, 0.0]])  # new dimension is fine after reset
    assert store.total_chunks == 1


def test_dimension_mismatch_rejected(store):
    store.add_chunks([chunk("a.pdf", 1, 0, "p")], [basis(0)])
    with pytest.raises(ValueError, match="dimension"):
        store.add_chunks([chunk("a.pdf", 1, 1, "q")], [[1.0, 0.0]])


def test_length_mismatch_and_empty_input(store):
    with pytest.raises(ValueError):
        store.add_chunks([chunk("a.pdf", 1, 0, "p")], [])
    store.add_chunks([], [])
    assert store.total_chunks == 0


def test_factory_selection(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "vector_store_provider", "qdrant")
    monkeypatch.setattr(settings, "qdrant_url", ":memory:")
    assert isinstance(create_vector_store(), QdrantVectorStore)
    monkeypatch.setattr(settings, "vector_store_provider", "nope")
    with pytest.raises(ValueError, match="Unknown"):
        create_vector_store()


def test_qdrant_without_url_fails_clearly(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "qdrant_url", "")
    with pytest.raises(RuntimeError, match="QDRANT_URL"):
        QdrantVectorStore()


def test_unreachable_qdrant_does_not_crash_health():
    from unittest.mock import MagicMock
    c = MagicMock(); c.collection_exists.side_effect = ConnectionError("down")
    s = QdrantVectorStore(client=c, collection="t")
    assert s.total_chunks == 0 and not s.is_ready
