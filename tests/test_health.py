"""
test_health.py — Tests for GET /health

Tests the health endpoint in isolation.
No pipeline mocking needed — health only reads vector_store state.
"""

import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestHealthEndpoint:

    def test_returns_200_always(self):
        """Health must always return 200 — even with empty index."""
        with patch("app.api.health.vector_store") as mock_store:
            mock_store.is_ready = False
            mock_store.total_chunks = 0
            response = client.get("/health")
        assert response.status_code == 200

    def test_response_has_required_fields(self):
        with patch("app.api.health.vector_store") as mock_store:
            mock_store.is_ready = False
            mock_store.total_chunks = 0
            body = client.get("/health").json()
        assert "status" in body
        assert "index_loaded" in body
        assert "total_chunks" in body

    def test_status_is_ok(self):
        with patch("app.api.health.vector_store") as mock_store:
            mock_store.is_ready = True
            mock_store.total_chunks = 42
            body = client.get("/health").json()
        assert body["status"] == "ok"

    def test_empty_index_reflected(self):
        with patch("app.api.health.vector_store") as mock_store:
            mock_store.is_ready = False
            mock_store.total_chunks = 0
            body = client.get("/health").json()
        assert body["index_loaded"] is False
        assert body["total_chunks"] == 0

    def test_populated_index_reflected(self):
        with patch("app.api.health.vector_store") as mock_store:
            mock_store.is_ready = True
            mock_store.total_chunks = 157
            body = client.get("/health").json()
        assert body["index_loaded"] is True
        assert body["total_chunks"] == 157

    def test_root_endpoint_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_api_info_contains_docs_and_health_links(self):
        body = client.get("/api").json()
        assert "docs" in body
        assert "health" in body
