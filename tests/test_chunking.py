"""
test_ingestion.py — Unit tests for the chunking pipeline.

These are pure unit tests — no mocking needed because chunk_pages()
has no external dependencies (no API calls, no file I/O).
We just call it with Python objects and assert on the output.

This is a good property of well-designed modules: the chunker
takes data in, returns data out — trivially testable.
"""

import pytest
from app.rag.ingestion import chunk_pages, describe_chunks, DocumentChunk
from app.rag.pdf_parser import PageContent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pages(texts: list[str]) -> list[PageContent]:
    """Build PageContent list from plain strings."""
    return [PageContent(page_number=i + 1, text=t) for i, t in enumerate(texts)]


# ---------------------------------------------------------------------------
# Basic chunking
# ---------------------------------------------------------------------------

def test_single_short_page_produces_one_chunk():
    """Text shorter than chunk_size should produce exactly one chunk."""
    pages = make_pages(["This is a short paragraph about mutexes."])
    chunks = chunk_pages(pages, "test.pdf", chunk_size=800, chunk_overlap=100)

    assert len(chunks) == 1
    assert chunks[0].document_name == "test.pdf"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert "mutexes" in chunks[0].text


def test_long_page_produces_multiple_chunks():
    """Text longer than chunk_size must be split into multiple chunks."""
    # Create text clearly longer than our small chunk_size
    long_text = ("This is a sentence about operating systems. " * 30)  # ~1320 chars
    pages = make_pages([long_text])

    chunks = chunk_pages(pages, "test.pdf", chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1


def test_chunk_index_is_global_and_sequential():
    """
    chunk_index must be global across all pages, not reset per page.
    This ensures every chunk has a unique index for lookup after retrieval.
    """
    # Use small chunk_size to force multiple chunks per page
    page_text = "Word " * 100  # 500 chars
    pages = make_pages([page_text, page_text])  # 2 pages

    chunks = chunk_pages(pages, "test.pdf", chunk_size=100, chunk_overlap=10)

    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks))), (
        "chunk_index must be sequential starting from 0 across all pages"
    )


def test_page_number_preserved_per_chunk():
    """Each chunk must carry the correct page_number from its source page."""
    pages = [
        PageContent(page_number=1, text="Page one content about processes. " * 5),
        PageContent(page_number=2, text="Page two content about semaphores. " * 5),
        PageContent(page_number=5, text="Page five content about deadlocks. " * 5),
    ]

    chunks = chunk_pages(pages, "test.pdf", chunk_size=100, chunk_overlap=10)

    # Every chunk must come from page 1, 2, or 5 — never 3 or 4
    for chunk in chunks:
        assert chunk.page_number in {1, 2, 5}

    # At least some chunks should come from each page
    page_nums = {c.page_number for c in chunks}
    assert page_nums == {1, 2, 5}


def test_document_name_attached_to_all_chunks():
    pages = make_pages(["Some content here.", "More content here."])
    chunks = chunk_pages(pages, "MyNotes.pdf", chunk_size=800, chunk_overlap=100)

    for chunk in chunks:
        assert chunk.document_name == "MyNotes.pdf"


# ---------------------------------------------------------------------------
# Overlap
# ---------------------------------------------------------------------------

def test_overlap_creates_shared_content_between_consecutive_chunks():
    """
    Adjacent chunks should share some text when chunk_overlap > 0.
    This verifies the splitter actually applies overlap.
    """
    # Build a text long enough to guarantee at least 2 chunks at chunk_size=100
    text = "The quick brown fox jumps over the lazy dog. " * 10  # ~450 chars
    pages = make_pages([text])

    chunks = chunk_pages(pages, "test.pdf", chunk_size=100, chunk_overlap=30)

    # Need at least 2 chunks to check overlap
    assert len(chunks) >= 2

    # The end of chunk 0 should appear at the start of chunk 1
    # We check that they share at least some words (overlap content)
    chunk0_tail = chunks[0].text[-30:]   # last 30 chars of chunk 0
    chunk1_head = chunks[1].text[:60]    # first 60 chars of chunk 1
    # At least some words from chunk0's tail should appear in chunk1's head
    chunk0_words = set(chunk0_tail.split())
    chunk1_words = set(chunk1_head.split())
    assert chunk0_words & chunk1_words, (
        "Expected some overlap between consecutive chunks but found none. "
        f"Chunk 0 tail: {chunk0_tail!r}\nChunk 1 head: {chunk1_head!r}"
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_raises_if_overlap_exceeds_chunk_size():
    """Overlap >= chunk_size is a configuration error."""
    pages = make_pages(["Some content."])
    with pytest.raises(ValueError, match="chunk_overlap.*must be less than chunk_size"):
        chunk_pages(pages, "test.pdf", chunk_size=100, chunk_overlap=100)


def test_empty_pages_list_returns_empty_chunks():
    chunks = chunk_pages([], "test.pdf")
    assert chunks == []


# ---------------------------------------------------------------------------
# to_metadata_dict
# ---------------------------------------------------------------------------

def test_metadata_dict_contains_required_fields():
    """
    to_metadata_dict() is what we store alongside FAISS vectors.
    It must contain all fields needed for source tracking.
    """
    chunk = DocumentChunk(
        text="A mutex ensures mutual exclusion.",
        document_name="OS.pdf",
        page_number=7,
        chunk_index=3,
    )
    meta = chunk.to_metadata_dict()

    assert meta["document_name"] == "OS.pdf"
    assert meta["page_number"] == 7
    assert meta["chunk_index"] == 3
    assert meta["text"] == "A mutex ensures mutual exclusion."


# ---------------------------------------------------------------------------
# describe_chunks
# ---------------------------------------------------------------------------

def test_describe_chunks_empty():
    result = describe_chunks([])
    assert result["count"] == 0


def test_describe_chunks_statistics():
    chunks = [
        DocumentChunk(text="ab", document_name="x.pdf", page_number=1, chunk_index=0),
        DocumentChunk(text="abcd", document_name="x.pdf", page_number=1, chunk_index=1),
        DocumentChunk(text="abcdef", document_name="x.pdf", page_number=1, chunk_index=2),
    ]
    result = describe_chunks(chunks)
    assert result["count"] == 3
    assert result["min_length"] == 2
    assert result["max_length"] == 6
    assert result["avg_length"] == 4
