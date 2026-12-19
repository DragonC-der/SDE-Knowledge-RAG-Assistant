"""
Local end-to-end smoke test: real FastAPI app, real PDF parsing, real chunking,
real FAISS store on a temp dir. Only the paid network calls (embeddings + LLM)
are replaced with deterministic fakes. If this passes, the local flow
upload -> index -> ask -> sources works.
"""
import hashlib
import re

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

DIM = 64


class FakeEmbedder:
    """Bag-of-words hashing embedder: shared words => higher cosine similarity."""
    def embed_text(self, text):
        return self.embed_texts([text])[0]

    def embed_texts(self, texts):
        out = []
        for t in texts:
            v = np.zeros(DIM, dtype="float32")
            for w in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
            out.append(v.tolist())
        return out


class FakeGenerator:
    def generate(self, question, chunks):
        return f"ANSWER based on {len(chunks)} chunks"


def make_pdf(text: str, pages: int = 2) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), f"{text} (page {i+1})", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def client(tmp_path, monkeypatch):
    from app.config import settings
    from app.rag.vector_store import VectorStore
    from app.services.rag_service import RAGService
    import app.api.documents as docs_api
    import app.api.ask as ask_api
    from app.main import app

    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))  # deliberately NOT created
    store = VectorStore(index_dir=str(tmp_path / "vs"))
    svc = RAGService(embedding_model=FakeEmbedder(), store=store, generator=FakeGenerator())
    monkeypatch.setattr(docs_api, "_rag_service", svc)
    monkeypatch.setattr(ask_api, "_rag_service", svc)
    monkeypatch.setattr(ask_api, "vector_store", store)
    return TestClient(app), store, tmp_path


def test_health(client):
    c, _, _ = client
    assert c.get("/health").status_code == 200


def test_ask_before_upload_is_503(client):
    c, _, _ = client
    assert c.post("/ask", json={"question": "What is a semaphore?"}).status_code == 503


def test_upload_then_ask_returns_answer_and_sources(client):
    c, store, tmp = client
    pdf = make_pdf("A semaphore is a synchronization primitive used by operating systems to control access to shared resources.")
    r = c.post("/documents/upload", files={"file": ("OS notes.pdf", pdf, "application/pdf")})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["document_name"] == "OS_notes.pdf"  # spaces replaced
    assert body["pages_processed"] == 2 and body["chunks_created"] >= 1
    assert store.is_ready
    assert not list((tmp / "uploads").glob("*.pdf")), "temp upload not cleaned up"

    a = c.post("/ask", json={"question": "What is a semaphore?"})
    assert a.status_code == 200, a.text
    data = a.json()
    assert data["answer"].startswith("ANSWER")
    assert data["sources"] and data["sources"][0]["document_name"] == "OS_notes.pdf"


def test_index_persists_across_restart(client):
    from app.rag.vector_store import VectorStore
    c, store, tmp = client
    c.post("/documents/upload", files={"file": ("a.pdf", make_pdf("heap memory allocation"), "application/pdf")})
    reloaded = VectorStore(index_dir=str(tmp / "vs"))
    assert reloaded.total_chunks == store.total_chunks > 0


def test_non_pdf_rejected(client):
    c, _, _ = client
    r = c.post("/documents/upload", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_large_document_embeds_in_batches(client):
    """>100 chunks must not blow up (Gemini limit is 100 texts/request)."""
    c, store, _ = client
    r = c.post("/documents/upload", files={"file": ("big.pdf", make_pdf("word " * 400, pages=60), "application/pdf")})
    assert r.status_code == 201, r.text
    assert store.total_chunks > 100


def test_documents_list_and_reset(client, monkeypatch):
    import app.api.health as health_api
    c, store, tmp = client
    monkeypatch.setattr(health_api, "vector_store", store)
    c.post("/documents/upload", files={"file": ("a b.pdf", make_pdf("kernel scheduler"), "application/pdf")})
    docs = c.get("/documents").json()
    assert docs == [{"name": "a_b.pdf", "pages": 2, "chunks": store.total_chunks}]
    assert c.delete("/documents/reset").status_code == 200
    assert c.get("/documents").json() == []
    assert not store.is_ready and c.get("/health").json()["total_chunks"] == 0
    from app.rag.vector_store import VectorStore
    assert not VectorStore(index_dir=str(tmp / "vs")).is_ready  # files removed too
    assert c.post("/ask", json={"question": "kernel scheduler?"}).status_code == 503


def test_frontend_served_and_does_not_shadow_api(client):
    c, _, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower() and "const API" in r.text
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/docs").status_code == 200


def test_full_flow_on_qdrant_backend(tmp_path, monkeypatch):
    """Same upload -> ask -> reset flow with Qdrant (in-memory engine) as the store."""
    from qdrant_client import QdrantClient
    from app.config import settings
    from app.rag.vector_store import QdrantVectorStore
    from app.services.rag_service import RAGService
    import app.api.documents as docs_api, app.api.ask as ask_api, app.api.health as health_api
    from app.main import app

    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "up"))
    store = QdrantVectorStore(client=QdrantClient(":memory:"), collection="e2e")
    svc = RAGService(embedding_model=FakeEmbedder(), store=store, generator=FakeGenerator())
    monkeypatch.setattr(docs_api, "_rag_service", svc)
    monkeypatch.setattr(ask_api, "_rag_service", svc)
    monkeypatch.setattr(ask_api, "vector_store", store)
    monkeypatch.setattr(health_api, "vector_store", store)
    c = TestClient(app)

    assert c.post("/ask", json={"question": "What is paging?"}).status_code == 503
    r = c.post("/documents/upload", files={"file": ("vm.pdf", make_pdf("Paging maps virtual pages to physical frames in memory."), "application/pdf")})
    assert r.status_code == 201, r.text
    assert c.get("/health").json()["total_chunks"] == store.total_chunks > 0
    a = c.post("/ask", json={"question": "What is paging?"})
    assert a.status_code == 200 and a.json()["sources"][0]["document_name"] == "vm.pdf"
    assert c.get("/documents").json()[0]["name"] == "vm.pdf"
    assert c.delete("/documents/reset").status_code == 200
    assert c.get("/health").json()["total_chunks"] == 0
