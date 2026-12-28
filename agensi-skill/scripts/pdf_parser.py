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

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is invalid, encrypted, empty, or has no
                    extractable text.
        RuntimeError: If PyMuPDF fails while opening or extracting the PDF.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Expected a PDF file, got: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")

    logger.info(f"Opening PDF: {file_path.name}")

    pages: list[PageContent] = []
    skipped = 0

    try:
        with fitz.open(str(file_path)) as doc:

            if doc.needs_pass:
                raise ValueError(
                    f"Password-protected PDF is not supported: {file_path.name}"
                )

            page_count = len(doc)

            if page_count == 0:
                raise ValueError(
                    f"PDF contains no pages: {file_path.name}"
                )

            logger.info(f"PDF has {page_count} pages")

            try:
                for page_index in range(page_count):
                    page = doc[page_index]
                    page_number = page_index + 1

                    raw_text = page.get_text("text")
                    cleaned_text = raw_text.strip()

                    if not cleaned_text:
                        logger.warning(
                            f"Page {page_number} of '{file_path.name}' "
                            "has no extractable text. It may be scanned. Skipping."
                        )
                        skipped += 1
                        continue

                    pages.append(
                        PageContent(
                            page_number=page_number,
                            text=cleaned_text,
                        )
                    )

            except Exception as e:
                raise RuntimeError(
                    f"Failed to extract text from PDF "
                    f"'{file_path.name}': {e}"
                ) from e

    except (ValueError, RuntimeError):
        raise
    except Exception as e:
        raise RuntimeError(
            f"Failed to open or process PDF '{file_path.name}': {e}"
        ) from e

    if not pages:
        raise ValueError(
            f"No extractable text found in '{file_path.name}'. "
            "The PDF may consist entirely of scanned images. "
            "OCR is not supported in this version."
        )

    logger.info(
        f"Extracted text from {len(pages)} pages "
        f"({skipped} skipped, no text) from '{file_path.name}'"
    )

    return pages

def get_pdf_info(file_path: str | Path) -> dict:
    """
    Return basic metadata about a PDF without extracting all text.

    Returns:
        Dict containing page_count, title, author, file_size_bytes.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a PDF, encrypted, or has no pages.
        RuntimeError: If PyMuPDF cannot read the PDF.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Expected a PDF file, got: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")

    try:
        with fitz.open(str(file_path)) as doc:

            if doc.needs_pass:
                raise ValueError(
                    f"Password-protected PDF is not supported: {file_path.name}"
                )

            page_count = len(doc)

            if page_count == 0:
                raise ValueError(
                    f"PDF contains no pages: {file_path.name}"
                )

            metadata = doc.metadata or {}

            result = {
                "page_count": page_count,
                "title": metadata.get("title", ""),
                "author": metadata.get("author", ""),
                "file_size_bytes": file_path.stat().st_size,
            }

            return result

    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"Failed to read PDF metadata '{file_path.name}': {e}"
        ) from e