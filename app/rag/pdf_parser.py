"""
pdf_parser.py — PDF text extraction using PyMuPDF (imported as fitz).

Responsibility: given a file path, return a list of (page_number, text) pairs.
Nothing else. No chunking, no embedding — single responsibility.

Why PyMuPDF (fitz)?
- Significantly faster than pypdf/PyPDF2 on large files
- Better handling of complex layouts (multi-column, tables, footnotes)
- Reliable unicode extraction
- Active maintenance

Internal model:
  PDF file → fitz.Document → list of fitz.Page → page.get_text() → str

fitz.Page.get_text("text") uses PyMuPDF's layout analysis engine to:
  1. Parse all content streams on the page
  2. Identify text operators (Tj, TJ, ')
  3. Group characters → words → lines → blocks
  4. Return them in reading order (top-to-bottom, left-to-right heuristic)
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF (fitz alias maintained for compatibility)

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """
    Text content extracted from a single PDF page.

    Using a dataclass instead of a plain tuple makes the code self-documenting
    and allows adding fields later without breaking call sites.
    """
    page_number: int    # 1-indexed (matches what users see in PDF viewers)
    text: str           # Raw extracted text, may contain newlines and extra whitespace


def extract_text_from_pdf(file_path: str | Path) -> list[PageContent]:
    """
    Extract text from every page of a PDF file.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        List of PageContent objects, one per page that contains text.
        Pages with no extractable text (e.g. image-only pages) are skipped.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a valid PDF or contains no extractable text.
        RuntimeError: If PyMuPDF fails to open the file.

    Why we skip empty pages:
        Scanned PDFs often have pages that are pure images with no text layer.
        Including them produces empty chunks which waste vector DB space and
        can confuse retrieval. We log a warning so the caller knows.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")

    logger.info(f"Opening PDF: {file_path.name}")

    try:
        # fitz.open() parses the PDF header and cross-reference table.
        # It does NOT load all pages into memory — pages are loaded lazily.
        doc = fitz.open(str(file_path))
    except Exception as e:
        raise RuntimeError(f"Failed to open PDF '{file_path.name}': {e}") from e

    pages: list[PageContent] = []
    skipped = 0

    try:
        logger.info(f"PDF has {len(doc)} pages")

        for page_index in range(len(doc)):
            # Load the page (lazy — only now does fitz parse this page's content stream)
            page = doc[page_index]
            page_number = page_index + 1  # Convert to 1-indexed

            # get_text("text") returns a single string with newlines between blocks.
            # Alternative modes: "blocks", "words", "html", "dict" — we use "text"
            # because we want a simple string that the chunker will process.
            raw_text = page.get_text("text")

            # Clean up the text:
            # - strip() removes leading/trailing whitespace
            # - We keep internal newlines — the chunker uses them as split signals
            cleaned_text = raw_text.strip()

            if not cleaned_text:
                logger.warning(
                    f"Page {page_number} of '{file_path.name}' has no extractable text. "
                    f"It may be a scanned image. Skipping."
                )
                skipped += 1
                continue

            pages.append(PageContent(page_number=page_number, text=cleaned_text))

    finally:
        # Always close the document to release file handle and memory
        doc.close()

    if not pages:
        raise ValueError(
            f"No extractable text found in '{file_path.name}'. "
            f"The PDF may consist entirely of scanned images. "
            f"OCR is not supported in this version."
        )

    logger.info(
        f"Extracted text from {len(pages)} pages "
        f"({skipped} skipped, no text) from '{file_path.name}'"
    )

    return pages


def get_pdf_info(file_path: str | Path) -> dict:
    """
    Return basic metadata about a PDF without extracting all text.
    Useful for validation before committing to full extraction.

    Returns dict with: page_count, title, author, file_size_bytes
    """
    file_path = Path(file_path)

    try:
        doc = fitz.open(str(file_path))
        metadata = doc.metadata  # Dict with title, author, subject, etc.
        page_count = len(doc)
        doc.close()
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF metadata: {e}") from e

    return {
        "page_count": page_count,
        "title": metadata.get("title", ""),
        "author": metadata.get("author", ""),
        "file_size_bytes": file_path.stat().st_size,
    }
