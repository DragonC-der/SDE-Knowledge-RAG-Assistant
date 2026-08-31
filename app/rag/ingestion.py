"""
ingestion.py — Converts extracted PDF pages into storable chunks.

Responsibility:
  1. Accept the output of pdf_parser (list of PageContent)
  2. Split each page's text into overlapping chunks
  3. Attach metadata (document name, page number, chunk index) to each chunk
  4. Return structured chunks ready for embedding

This module knows nothing about embeddings or vector storage.
It is pure text transformation — testable without any API calls.

Design note on metadata:
  We store metadata per-chunk rather than per-document because each chunk
  will be stored and retrieved independently. When retrieval returns a chunk,
  we need to know exactly which document and page it came from — that info
  must travel with the chunk, not be stored separately.
"""

import logging
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.rag.pdf_parser import PageContent

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """
    A single chunk of text, ready for embedding.

    This is the core unit of the RAG pipeline — everything downstream
    (embedding, storage, retrieval) operates on DocumentChunks.

    Fields:
        text:           The actual text content to be embedded.
        document_name:  Original PDF filename (e.g. "OS_Notes.pdf").
        page_number:    1-indexed page this chunk came from.
        chunk_index:    0-indexed position across ALL chunks in the document.
                        Two chunks from the same page will have consecutive
                        chunk_index values.
    """
    text: str
    document_name: str
    page_number: int
    chunk_index: int

    def __len__(self) -> int:
        return len(self.text)

    def to_metadata_dict(self) -> dict:
        """
        Serialize metadata to a plain dict for storage alongside vectors.

        FAISS stores vectors, not metadata. We keep a parallel list of these
        dicts (one per vector) so we can reconstruct source info at retrieval time.
        The index of a chunk in this list matches its index in the FAISS index.
        """
        return {
            "document_name": self.document_name,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "text": self.text,
        }


def chunk_pages(
    pages: list[PageContent],
    document_name: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """
    Split a list of extracted PDF pages into overlapping DocumentChunks.

    Args:
        pages:          Output of pdf_parser.extract_text_from_pdf().
        document_name:  PDF filename, attached to every chunk as metadata.
        chunk_size:     Max characters per chunk. Defaults to settings.chunk_size.
        chunk_overlap:  Overlap characters between chunks. Defaults to settings.chunk_overlap.

    Returns:
        List of DocumentChunk objects with text and metadata.
        Chunks are ordered: all chunks from page 1, then page 2, etc.

    Why chunk per-page instead of the full document text?
        Chunking per-page preserves page_number metadata naturally.
        If we concatenated all pages first, we'd lose track of which text
        came from which page (page boundaries would be invisible to the splitter).

        Trade-off: a concept that spans a page boundary may be split between
        the last chunk of page N and the first chunk of page N+1 with no overlap.
        This is acceptable — overlap handles within-page boundaries; page transitions
        are natural semantic boundaries anyway (new section/chapter usually starts).
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    # Validate — overlap must be smaller than chunk size
    # If overlap >= chunk_size, every chunk would entirely contain the previous one
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size}). "
            f"Overlap that large would make every chunk contain the entire previous chunk."
        )

    # -------------------------------------------------------------------------
    # Build the splitter
    #
    # RecursiveCharacterTextSplitter internally works like this:
    #
    #   separators = ["\n\n", "\n", " ", ""]
    #   For each separator (in order):
    #     split text on this separator
    #     if all pieces <= chunk_size: done
    #     if some pieces still too large: recurse on those pieces with next separator
    #
    # length_function=len uses character count, not token count.
    # Character count is faster (no tokenizer call) and good enough for
    # sizing chunks — actual token count is usually ~25% of char count for English.
    # -------------------------------------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""],
        # Added "." to the default list — sentence boundaries are better
        # split points than arbitrary spaces in technical documents.
        is_separator_regex=False,
    )

    all_chunks: list[DocumentChunk] = []
    chunk_index = 0  # Global chunk counter across all pages

    for page in pages:
        # split_text() returns a list of strings
        # Each string is <= chunk_size chars, with chunk_overlap chars shared
        # with the previous and next chunks (where they exist)
        raw_chunks = splitter.split_text(page.text)

        if not raw_chunks:
            # Shouldn't happen if pdf_parser already filtered empty pages,
            # but guard defensively
            logger.warning(
                f"Page {page.page_number} of '{document_name}' produced no chunks after splitting."
            )
            continue

        for raw_chunk in raw_chunks:
            # Skip chunks that are only whitespace after splitting
            # (can happen when a page has mostly headers/newlines)
            cleaned = raw_chunk.strip()
            if not cleaned:
                continue

            all_chunks.append(DocumentChunk(
                text=cleaned,
                document_name=document_name,
                page_number=page.page_number,
                chunk_index=chunk_index,
            ))
            chunk_index += 1

        logger.debug(
            f"Page {page.page_number}: {len(raw_chunks)} chunks "
            f"(chunk_index {chunk_index - len(raw_chunks)}–{chunk_index - 1})"
        )

    logger.info(
        f"Chunking complete: {len(pages)} pages → {len(all_chunks)} chunks "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap}) for '{document_name}'"
    )

    return all_chunks


def describe_chunks(chunks: list[DocumentChunk]) -> dict:
    """
    Return summary statistics about a list of chunks.
    Useful for logging, debugging, and the upload API response.
    """
    if not chunks:
        return {"count": 0, "avg_length": 0, "min_length": 0, "max_length": 0}

    lengths = [len(c) for c in chunks]
    return {
        "count": len(chunks),
        "avg_length": round(sum(lengths) / len(lengths)),
        "min_length": min(lengths),
        "max_length": max(lengths),
    }
