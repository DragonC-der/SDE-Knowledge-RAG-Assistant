"""
pdf_parser.py — PDF text extraction using pypdf.

Responsibility: given a file path, return a list of (page_number, text) pairs.
Nothing else. No chunking, no embedding — single responsibility.

The parser preserves the existing PageContent interface so the ingestion,
chunking, and retrieval layers do not need to change.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """
    Text content extracted from a single PDF page.

    page_number is 1-indexed, matching the numbering users see in PDF viewers.
    """
    page_number: int
    text: str


def _open_pdf(file_path: Path):
    """Open a PDF and return a PdfReader while keeping the file handle open."""
    stream = file_path.open("rb")
    try:
        reader = PdfReader(stream, strict=False)
        if reader.is_encrypted:
            raise ValueError(
                f"Password-protected PDF is not supported: {file_path.name}"
            )
        return stream, reader
    except Exception:
        stream.close()
        raise


def extract_text_from_pdf(file_path: str | Path) -> list[PageContent]:
    """
    Extract text from every page of a PDF file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is invalid, encrypted, empty, or has no
                    extractable text.
        RuntimeError: If pypdf fails while opening or extracting the PDF.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Expected a PDF file, got: {file_path}")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")

    logger.info("Opening PDF: %s", file_path.name)

    pages: list[PageContent] = []
    skipped = 0
    stream = None

    try:
        stream, reader = _open_pdf(file_path)
        page_count = len(reader.pages)

        if page_count == 0:
            raise ValueError(f"PDF contains no pages: {file_path.name}")

        logger.info("PDF has %s pages", page_count)

        try:
            for page_index, page in enumerate(reader.pages):
                page_number = page_index + 1
                raw_text = page.extract_text() or ""
                cleaned_text = raw_text.strip()

                if not cleaned_text:
                    logger.warning(
                        "Page %s of '%s' has no extractable text. "
                        "It may be scanned. Skipping.",
                        page_number,
                        file_path.name,
                    )
                    skipped += 1
                    continue

                pages.append(
                    PageContent(
                        page_number=page_number,
                        text=cleaned_text,
                    )
                )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to extract text from PDF '{file_path.name}': {exc}"
            ) from exc

    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed to open or process PDF '{file_path.name}': {exc}"
        ) from exc
    finally:
        if stream is not None:
            stream.close()

    if not pages:
        raise ValueError(
            f"No extractable text found in '{file_path.name}'. "
            "The PDF may consist entirely of scanned images. "
            "OCR is not supported in this version."
        )

    logger.info(
        "Extracted text from %s pages (%s skipped, no text) from '%s'",
        len(pages),
        skipped,
        file_path.name,
    )
    return pages


def get_pdf_info(file_path: str | Path) -> dict:
    """
    Return basic PDF metadata without extracting all page text.

    Returns:
        Dict containing page_count, title, author, and file_size_bytes.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a PDF, encrypted, or has no pages.
        RuntimeError: If pypdf cannot read the PDF.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Expected a PDF file, got: {file_path}")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")

    stream = None
    try:
        stream, reader = _open_pdf(file_path)
        page_count = len(reader.pages)

        if page_count == 0:
            raise ValueError(f"PDF contains no pages: {file_path.name}")

        metadata = reader.metadata
        result = {
            "page_count": page_count,
            "title": str(metadata.title) if metadata and metadata.title else "",
            "author": str(metadata.author) if metadata and metadata.author else "",
            "file_size_bytes": file_path.stat().st_size,
        }
        return result

    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read PDF metadata '{file_path.name}': {exc}"
        ) from exc
    finally:
        if stream is not None:
            stream.close()
