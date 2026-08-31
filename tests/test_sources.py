"""
test_sources.py — Tests for rag/source_tracking.py

Pure unit tests — source_tracking has no external dependencies.
Tests extract_sources() deduplication and filter_by_score() threshold logic.
"""

import pytest
from app.rag.source_tracking import extract_sources, filter_by_score, SourceDocument
from app.rag.vector_store import RetrievedChunk


def make_chunk(doc="OS.pdf", page=1, idx=0, score=0.9, text="content"):
    return RetrievedChunk(
        text=text, document_name=doc, page_number=page,
        chunk_index=idx, similarity_score=score
    )


class TestExtractSources:

    def test_empty_chunks_returns_empty_list(self):
        assert extract_sources([]) == []

    def test_single_chunk_returns_one_source(self):
        sources = extract_sources([make_chunk(doc="OS.pdf", page=5, idx=0)])
        assert len(sources) == 1
        assert sources[0].document_name == "OS.pdf"
        assert sources[0].page_number == 5

    def test_same_page_chunks_deduplicated(self):
        """Three chunks from same page → one source."""
        chunks = [
            make_chunk(doc="OS.pdf", page=5, idx=0),
            make_chunk(doc="OS.pdf", page=5, idx=1),
            make_chunk(doc="OS.pdf", page=5, idx=2),
        ]
        sources = extract_sources(chunks)
        assert len(sources) == 1

    def test_different_pages_both_appear(self):
        chunks = [
            make_chunk(doc="OS.pdf", page=3, idx=0),
            make_chunk(doc="OS.pdf", page=7, idx=1),
        ]
        sources = extract_sources(chunks)
        assert len(sources) == 2
        pages = {s.page_number for s in sources}
        assert pages == {3, 7}

    def test_different_documents_both_appear(self):
        chunks = [
            make_chunk(doc="OS.pdf", page=1, idx=0),
            make_chunk(doc="DBMS.pdf", page=1, idx=1),
        ]
        sources = extract_sources(chunks)
        assert len(sources) == 2
        docs = {s.document_name for s in sources}
        assert docs == {"OS.pdf", "DBMS.pdf"}

    def test_order_preserved_from_input(self):
        """Sources must appear in same order as their first chunk in input."""
        chunks = [
            make_chunk(doc="OS.pdf", page=8, idx=0),
            make_chunk(doc="OS.pdf", page=8, idx=1),  # duplicate — skipped
            make_chunk(doc="OS.pdf", page=3, idx=2),
            make_chunk(doc="DBMS.pdf", page=5, idx=3),
        ]
        sources = extract_sources(chunks)
        assert sources[0].page_number == 8
        assert sources[1].page_number == 3
        assert sources[2].document_name == "DBMS.pdf"

    def test_source_document_fields_correct(self):
        chunk = make_chunk(doc="CN.pdf", page=12, idx=4)
        source = extract_sources([chunk])[0]
        assert source.document_name == "CN.pdf"
        assert source.page_number == 12
        assert source.chunk_index == 4

    def test_to_dict_contains_required_keys(self):
        source = SourceDocument(document_name="OS.pdf", page_number=5, chunk_index=2)
        d = source.to_dict()
        assert "document_name" in d
        assert "page_number" in d
        assert "chunk_index" in d


class TestFilterByScore:

    def test_zero_threshold_keeps_all(self):
        chunks = [make_chunk(score=0.9), make_chunk(score=0.3), make_chunk(score=0.1)]
        result = filter_by_score(chunks, min_score=0.0)
        assert len(result) == 3

    def test_threshold_filters_low_scores(self):
        chunks = [make_chunk(score=0.9), make_chunk(score=0.4), make_chunk(score=0.6)]
        result = filter_by_score(chunks, min_score=0.5)
        assert len(result) == 2
        assert all(c.similarity_score >= 0.5 for c in result)

    def test_all_below_threshold_returns_empty(self):
        chunks = [make_chunk(score=0.2), make_chunk(score=0.1)]
        result = filter_by_score(chunks, min_score=0.8)
        assert result == []

    def test_order_preserved_after_filtering(self):
        chunks = [make_chunk(score=0.9, idx=0), make_chunk(score=0.3, idx=1), make_chunk(score=0.7, idx=2)]
        result = filter_by_score(chunks, min_score=0.5)
        assert result[0].chunk_index == 0
        assert result[1].chunk_index == 2

    def test_empty_input_returns_empty(self):
        assert filter_by_score([], min_score=0.5) == []
