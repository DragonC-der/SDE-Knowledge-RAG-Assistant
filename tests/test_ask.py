"""
test_ask.py — Tests for POST /ask

Tests HTTP validation and service delegation.
RAGService and vector_store are mocked.
"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.main import app
from app.services.rag_service import AnswerResult
from app.rag.source_tracking import SourceDocument

client = TestClient(app)


def make_answer_result(**kwargs):
    defaults = dict(
        answer="A mutex ensures mutual exclusion.",
        sources=[SourceDocument(document_name="OS.pdf", page_number=5, chunk_index=2)],
        chunks_retrieved=4,
    )
    defaults.update(kwargs)
    return AnswerResult(**defaults)


class TestAskValidation:

    def test_missing_question_returns_422(self):
        response = client.post("/ask", json={})
        assert response.status_code == 422

    def test_question_too_short_returns_422(self):
        response = client.post("/ask", json={"question": "hi"})
        assert response.status_code == 422

    def test_question_too_long_returns_422(self):
        response = client.post("/ask", json={"question": "x" * 1001})
        assert response.status_code == 422

    def test_invalid_top_k_returns_422(self):
        response = client.post("/ask", json={"question": "What is a mutex?", "top_k": 0})
        assert response.status_code == 422

    def test_empty_index_returns_503(self):
        with patch("app.api.ask.vector_store") as mock_store:
            mock_store.is_ready = False
            response = client.post("/ask", json={"question": "What is a mutex?"})
        assert response.status_code == 503
        assert "upload" in response.json()["detail"].lower()


class TestAskSuccess:

    def _setup(self, mock_store, mock_svc, result=None):
        mock_store.is_ready = True
        mock_svc.answer_question.return_value = result or make_answer_result()

    def test_returns_200_on_success(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            self._setup(ms, msvc)
            response = client.post("/ask", json={"question": "What is a mutex?"})
        assert response.status_code == 200

    def test_response_contains_all_fields(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            self._setup(ms, msvc)
            body = client.post("/ask", json={"question": "What is a mutex?"}).json()
        assert "answer" in body
        assert "sources" in body
        assert "question" in body
        assert "chunks_retrieved" in body

    def test_question_echoed_in_response(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            self._setup(ms, msvc)
            body = client.post("/ask", json={"question": "What is deadlock?"}).json()
        assert body["question"] == "What is deadlock?"

    def test_answer_text_returned_verbatim(self):
        expected = "A mutex ensures only one thread accesses the resource."
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            self._setup(ms, msvc, result=make_answer_result(answer=expected))
            body = client.post("/ask", json={"question": "What is a mutex?"}).json()
        assert body["answer"] == expected

    def test_sources_contain_document_and_page(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            self._setup(ms, msvc)
            body = client.post("/ask", json={"question": "What is a mutex?"}).json()
        src = body["sources"][0]
        assert "document_name" in src
        assert "page_number" in src
        assert "chunk_index" in src

    def test_custom_top_k_passed_to_service(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            self._setup(ms, msvc)
            client.post("/ask", json={"question": "What is a semaphore?", "top_k": 7})
            call_kwargs = msvc.answer_question.call_args.kwargs
        assert call_kwargs["top_k"] == 7

    def test_chunks_retrieved_count_correct(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            self._setup(ms, msvc, result=make_answer_result(chunks_retrieved=6))
            body = client.post("/ask", json={"question": "What is a mutex?"}).json()
        assert body["chunks_retrieved"] == 6


class TestAskPipelineErrors:

    def test_runtime_error_returns_500(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            ms.is_ready = True
            msvc.answer_question.side_effect = RuntimeError("OpenAI API failed.")
            response = client.post("/ask", json={"question": "What is a mutex?"})
        assert response.status_code == 500

    def test_value_error_returns_400(self):
        with (
            patch("app.api.ask.vector_store") as ms,
            patch("app.api.ask._rag_service") as msvc,
        ):
            ms.is_ready = True
            msvc.answer_question.side_effect = ValueError("Question cannot be empty.")
            response = client.post("/ask", json={"question": "What is a mutex?"})
        assert response.status_code == 400
