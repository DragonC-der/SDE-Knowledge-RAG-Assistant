"""
test_documents.py — Tests for POST /documents/upload

Tests HTTP validation and service delegation.
RAGService is mocked — we test the API layer's logic only.
"""

import io
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.main import app
from app.services.rag_service import IngestionResult

client = TestClient(app)


def make_pdf_upload(filename="notes.pdf", content=b"fake pdf content", ctype="application/pdf"):
    return ("file", (filename, io.BytesIO(content), ctype))


def make_ingestion_result(**kwargs):
    defaults = dict(document_name="notes.pdf", chunks_created=42, pages_processed=10)
    defaults.update(kwargs)
    return IngestionResult(**defaults)


class TestUploadValidation:

    def test_rejects_non_pdf_extension(self):
        files = [make_pdf_upload(filename="notes.txt")]
        response = client.post("/documents/upload", files=files)
        assert response.status_code == 400
        assert ".pdf" in response.json()["detail"]

    def test_rejects_wrong_content_type(self):
        files = [make_pdf_upload(ctype="text/html")]
        response = client.post("/documents/upload", files=files)
        assert response.status_code == 400

    def test_rejects_empty_file(self):
        files = [make_pdf_upload(content=b"")]
        response = client.post("/documents/upload", files=files)
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    def test_rejects_oversized_file(self):
        with patch("app.api.documents.settings") as ms:
            ms.max_upload_size_mb = 0
            ms.upload_dir = "data/uploads"
            files = [make_pdf_upload(content=b"x" * 500)]
            response = client.post("/documents/upload", files=files)
        assert response.status_code == 400
        assert "MB" in response.json()["detail"] or "limit" in response.json()["detail"].lower()

    def test_missing_file_field_returns_422(self):
        response = client.post("/documents/upload")
        assert response.status_code == 422


class TestUploadSuccess:

    def test_returns_201_on_success(self):
        with (
            patch("app.api.documents._rag_service") as mock_svc,
            patch("app.api.documents.settings") as ms,
            patch("app.api.documents.os.remove"),
        ):
            ms.max_upload_size_mb = 20
            ms.upload_dir = "data/uploads"
            mock_svc.ingest_document.return_value = make_ingestion_result()
            response = client.post("/documents/upload", files=[make_pdf_upload()])
        assert response.status_code == 201

    def test_response_contains_all_fields(self):
        with (
            patch("app.api.documents._rag_service") as mock_svc,
            patch("app.api.documents.settings") as ms,
            patch("app.api.documents.os.remove"),
        ):
            ms.max_upload_size_mb = 20
            ms.upload_dir = "data/uploads"
            mock_svc.ingest_document.return_value = make_ingestion_result(
                document_name="OS.pdf", chunks_created=87, pages_processed=34
            )
            body = client.post("/documents/upload", files=[make_pdf_upload()]).json()
        assert body["document_name"] == "OS.pdf"
        assert body["chunks_created"] == 87
        assert body["pages_processed"] == 34
        assert "message" in body


class TestUploadPipelineErrors:

    def test_scanned_pdf_returns_400(self):
        with (
            patch("app.api.documents._rag_service") as mock_svc,
            patch("app.api.documents.settings") as ms,
            patch("app.api.documents.os.remove"),
        ):
            ms.max_upload_size_mb = 20
            ms.upload_dir = "data/uploads"
            mock_svc.ingest_document.side_effect = ValueError("No extractable text found.")
            response = client.post("/documents/upload", files=[make_pdf_upload()])
        assert response.status_code == 400
        assert "extractable" in response.json()["detail"].lower()

    def test_embedding_failure_returns_500(self):
        with (
            patch("app.api.documents._rag_service") as mock_svc,
            patch("app.api.documents.settings") as ms,
            patch("app.api.documents.os.remove"),
        ):
            ms.max_upload_size_mb = 20
            ms.upload_dir = "data/uploads"
            mock_svc.ingest_document.side_effect = RuntimeError("OpenAI rate limit hit.")
            response = client.post("/documents/upload", files=[make_pdf_upload()])
        assert response.status_code == 500

    def test_temp_file_cleaned_up_on_success(self):
        with (
            patch("app.api.documents._rag_service") as mock_svc,
            patch("app.api.documents.settings") as ms,
            patch("app.api.documents.os.remove") as mock_rm,
        ):
            ms.max_upload_size_mb = 20
            ms.upload_dir = "data/uploads"
            mock_svc.ingest_document.return_value = make_ingestion_result()
            client.post("/documents/upload", files=[make_pdf_upload()])
        mock_rm.assert_called_once()

    def test_temp_file_cleaned_up_on_failure(self):
        with (
            patch("app.api.documents._rag_service") as mock_svc,
            patch("app.api.documents.settings") as ms,
            patch("app.api.documents.os.remove") as mock_rm,
        ):
            ms.max_upload_size_mb = 20
            ms.upload_dir = "data/uploads"
            mock_svc.ingest_document.side_effect = ValueError("No text.")
            client.post("/documents/upload", files=[make_pdf_upload()])
        mock_rm.assert_called_once()
