"""
source_tracking.py — Source metadata extraction and deduplication.

Responsibility:
  Convert a list of RetrievedChunks into deduplicated SourceDocument objects
  suitable for returning in the API response.

Why a separate module?
  Source tracking is a distinct concern from retrieval and generation.
  Extracting it here means:
    - It's independently testable (pure function, no external dependencies)
    - api/ask.py stays thin (no deduplication logic in the HTTP handler)
    - Future changes (e.g. returning confidence scores, filtering by threshold)
      happen in one place

Deduplication rule:
  Multiple chunks from the same (document_name, page_number) pair are collapsed
  into one source entry. The user is directed to a page, not individual chunks.
  The first chunk's chunk_index is kept as a representative reference.
"""

import logging
from dataclasses import dataclass

from app.rag.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class SourceDocument:
    """
    A unique source location referenced in an answer.

    Represents one (document, page) pair — not one chunk.
    Multiple chunks from the same page collapse into one SourceDocument.
    """
    document_name: str
    page_number: int
    chunk_index: int      # Representative chunk index from this page

    def to_dict(self) -> dict:
        return {
            "document_name": self.document_name,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
        }


def extract_sources(chunks: list[RetrievedChunk]) -> list[SourceDocument]:
    """
    Convert retrieved chunks into a deduplicated list of source documents.

    Deduplication: chunks sharing (document_name, page_number) → one entry.
    Order: preserved from input (highest-similarity chunk determines position).

    Args:
        chunks: Retrieved chunks from RetrievalPipeline, similarity-ordered.

    Returns:
        List of unique SourceDocument objects, in retrieval order.
        Empty list if chunks is empty.

    Example:
        Input chunks from pages: [OS.pdf/p8, OS.pdf/p8, OS.pdf/p7, DBMS.pdf/p3]
        Output sources:          [OS.pdf/p8, OS.pdf/p7, DBMS.pdf/p3]
    """
    if not chunks:
        return []

    seen: set[tuple[str, int]] = set()
    sources: list[SourceDocument] = []

    for chunk in chunks:
        key = (chunk.document_name, chunk.page_number)
        if key not in seen:
            seen.add(key)
            sources.append(SourceDocument(
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
            ))

    logger.debug(
        f"Extracted {len(sources)} unique sources from {len(chunks)} chunks"
    )
    return sources


def filter_by_score(
    chunks: list[RetrievedChunk],
    min_score: float = 0.60,
) -> list[RetrievedChunk]:
    """
    Filter retrieved chunks below a minimum similarity threshold.

    Why this matters:
      FAISS always returns top-K results even when none are truly relevant.
      A query about a topic not in any uploaded document will still return
      K chunks — just with low similarity scores. Filtering below a threshold
      prevents low-quality context from reaching the LLM.

    Args:
        chunks:    Retrieved chunks ordered by similarity.
        min_score: Minimum cosine similarity to keep. Range: 0.0–1.0.
                   Typical useful threshold: 0.5–0.7 for technical documents.
                   Default 0.0 = no filtering (keeps all chunks).

    Returns:
        Filtered list in the same order as input.
    """
    if min_score <= 0.0:
        return chunks

    filtered = [c for c in chunks if c.similarity_score >= min_score]
    dropped = len(chunks) - len(filtered)

    if dropped > 0:
        logger.info(
            f"Score filter (min={min_score}): dropped {dropped} low-relevance chunks, "
            f"kept {len(filtered)}"
        )

    return filtered
