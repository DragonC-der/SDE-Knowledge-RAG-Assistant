"""
test_pdf_parser.py — Unit tests for PDF text extraction.

Unit test philosophy for this module:
  - We do NOT need a real PDF for most tests.
  - We mock fitz.open() to control what PyMuPDF "returns".
  - This makes tests fast (no I/O) and deterministic (no dependency on a real file).

The one exception: if you want to test real PDF parsing behavior,
you'd create a minimal PDF fixture and test against it.
That's an integration test — it tests real I/O against real library behavior.

Unit test  → mock external deps, test YOUR logic
Integration test → test real interactions between components
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from app.rag.pdf_parser import extract_text_from_pdf, get_pdf_info, PageContent


# ---------------------------------------------------------------------------
# Helpers — build mock fitz objects
# ---------------------------------------------------------------------------

def make_mock_page(text: str) -> MagicMock:
    """Create a mock fitz.Page that returns the given text from get_text()."""
    page = MagicMock()
    page.get_text.return_value = text
    return page


def make_mock_doc(pages: list[str]) -> MagicMock:
    """
    Create a mock fitz.Document with the given list of page texts.
    Supports len() and index access (doc[i]) like the real fitz.Document.
    """
    mock_pages = [make_mock_page(text) for text in pages]
    doc = MagicMock()
    doc.__len__ = MagicMock(return_value=len(mock_pages))
    doc.__getitem__ = MagicMock(side_effect=lambda i: mock_pages[i])
    doc.close = MagicMock()
    return doc


# ---------------------------------------------------------------------------
# Tests: FileNotFoundError
# ---------------------------------------------------------------------------

def test_raises_if_file_not_found():
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        extract_text_from_pdf("/nonexistent/path/file.pdf")


# ---------------------------------------------------------------------------
# Tests: Wrong extension
# ---------------------------------------------------------------------------

def test_raises_if_not_pdf_extension(tmp_path):
    # tmp_path is a pytest fixture — a real temporary directory
    fake_file = tmp_path / "notes.txt"
    fake_file.write_text("some content")

    with pytest.raises(ValueError, match="Expected a .pdf file"):
        extract_text_from_pdf(fake_file)


# ---------------------------------------------------------------------------
# Tests: Successful extraction
# ---------------------------------------------------------------------------

@patch("app.rag.pdf_parser.fitz.open")
def test_extracts_text_from_all_pages(mock_fitz_open, tmp_path):
    """Happy path: 3 pages, all have text."""
    # Create a dummy file so the existence check passes
    dummy_pdf = tmp_path / "notes.pdf"
    dummy_pdf.write_bytes(b"fake pdf content")

    mock_doc = make_mock_doc([
        "Chapter 1: Processes\nA process is a program in execution.",
        "Chapter 2: Semaphores\nA semaphore is an integer variable.",
        "Chapter 3: Deadlock\nDeadlock occurs when processes wait forever.",
    ])
    mock_fitz_open.return_value = mock_doc

    result = extract_text_from_pdf(dummy_pdf)

    assert len(result) == 3
    assert result[0].page_number == 1
    assert result[1].page_number == 2
    assert result[2].page_number == 3
    assert "Processes" in result[0].text
    assert "Semaphores" in result[1].text

    # Verify the document was properly closed
    mock_doc.close.assert_called_once()


@patch("app.rag.pdf_parser.fitz.open")
def test_skips_empty_pages(mock_fitz_open, tmp_path):
    """Pages with no text (e.g. scanned images) are skipped."""
    dummy_pdf = tmp_path / "notes.pdf"
    dummy_pdf.write_bytes(b"fake pdf content")

    mock_doc = make_mock_doc([
        "Page 1 with real text.",
        "",           # Simulates a scanned image page — no text
        "   \n  ",   # Only whitespace — also should be skipped
        "Page 4 with real text.",
    ])
    mock_fitz_open.return_value = mock_doc

    result = extract_text_from_pdf(dummy_pdf)

    assert len(result) == 2
    assert result[0].page_number == 1
    assert result[1].page_number == 4  # Page numbers reflect original PDF, not our index


@patch("app.rag.pdf_parser.fitz.open")
def test_raises_if_all_pages_empty(mock_fitz_open, tmp_path):
    """If every page is empty (fully scanned PDF), raise ValueError."""
    dummy_pdf = tmp_path / "scanned.pdf"
    dummy_pdf.write_bytes(b"fake pdf content")

    mock_doc = make_mock_doc(["", "", ""])  # All empty
    mock_fitz_open.return_value = mock_doc

    with pytest.raises(ValueError, match="No extractable text"):
        extract_text_from_pdf(dummy_pdf)


# ---------------------------------------------------------------------------
# Tests: PageContent dataclass
# ---------------------------------------------------------------------------

def test_page_content_fields():
    """PageContent stores page_number and text correctly."""
    page = PageContent(page_number=5, text="Some content here.")
    assert page.page_number == 5
    assert page.text == "Some content here."


# ---------------------------------------------------------------------------
# Tests: fitz failure
# ---------------------------------------------------------------------------

@patch("app.rag.pdf_parser.fitz.open")
def test_raises_runtime_error_if_fitz_fails(mock_fitz_open, tmp_path):
    """If fitz.open() raises (corrupted PDF), we wrap it in RuntimeError."""
    dummy_pdf = tmp_path / "corrupt.pdf"
    dummy_pdf.write_bytes(b"not a real pdf")

    mock_fitz_open.side_effect = Exception("fitz: cannot open document")

    with pytest.raises(RuntimeError, match="Failed to open PDF"):
        extract_text_from_pdf(dummy_pdf)
