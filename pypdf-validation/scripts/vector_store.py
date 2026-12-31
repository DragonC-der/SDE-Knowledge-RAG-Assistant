
"""
vector_store.py — Standalone FAISS vector store for the Agensi skill.

Stores chunk embeddings and their source metadata.
Uses IndexFlatIP with normalized vectors for exact cosine similarity.
"""

import threading
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from ingestion import DocumentChunk

logger = logging.getLogger(__name__)

FAISS_INDEX_FILE = "index.faiss"
METADATA_FILE = "metadata.json"


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its similarity score."""

    text: str
    document_name: str
    page_number: int
    chunk_index: int
    similarity_score: float


class VectorStore:
    """Manages a workspace-specific FAISS index and chunk metadata."""

    def __init__(self, index_dir: str | Path):
        if not index_dir:
            raise ValueError("An explicit workspace index directory is required.")

        self._index_dir = Path(index_dir)
        self._index_dir.mkdir(parents=True, exist_ok=True)

        self._index: faiss.Index | None = None
        self._metadata: list[dict] = []
        self._dimension: int | None = None
        self._lock = threading.RLock()

        self._load_if_exists()

    def add_document(
    self,
    document_name: str,
    chunks: list[DocumentChunk],
    vectors: list[list[float]],
    ) -> None:
        """Atomically check for duplicates and add a document."""

        with self._lock:
            if any(
                item["document_name"] == document_name
                for item in self._metadata
            ):
                raise ValueError(
                    f"Document '{document_name}' is already indexed "
                    "in this workspace."
                )

            self.add_chunks(chunks, vectors)

    def add_chunks(
    self,
    chunks: list[DocumentChunk],
    vectors: list[list[float]],
    ) -> None:
        """Add chunks and their corresponding embedding vectors."""

        with self._lock:
            if len(chunks) != len(vectors):
                raise ValueError(
                    f"chunks and vectors must have equal length. "
                    f"Got {len(chunks)} and {len(vectors)}."
                )

            if not chunks:
                return

            try:
                matrix = np.asarray(vectors, dtype=np.float32)
            except (TypeError, ValueError) as e:
                raise ValueError("Invalid embedding vectors.") from e

            if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
                raise ValueError(
                    "Vectors must form a 2D matrix matching the chunks."
                )

            if matrix.shape[1] == 0 or not np.isfinite(matrix).all():
                raise ValueError(
                    "Embedding vectors must be finite and non-empty."
                )

            if np.any(np.linalg.norm(matrix, axis=1) == 0):
                raise ValueError("Embedding vectors cannot have zero magnitude.")

            dimension = matrix.shape[1]

            if self._index is None:
                self._initialize_index(dimension)
            elif dimension != self._dimension:
                raise ValueError(
                    f"Dimension mismatch: index has {self._dimension}, "
                    f"received {dimension}."
                )

            faiss.normalize_L2(matrix)
            self._index.add(matrix)

            self._metadata.extend(
                chunk.to_metadata_dict() for chunk in chunks
            )

            self._save()

            logger.info(
                "Added %d chunks. Total: %d",
                len(chunks),
                self._index.ntotal,
            )
    
    def search(
    self,
    query_vector: list[float],
    top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return the top-K chunks ranked by cosine similarity."""

        with self._lock:
            if top_k <= 0:
                raise ValueError("top_k must be greater than zero.")

            if not self.is_ready:
                raise RuntimeError("Vector store is empty. Add documents first.")

            query = np.asarray([query_vector], dtype=np.float32)

            if query.ndim != 2 or query.shape[1] != self._dimension:
                raise ValueError(
                    f"Query dimension mismatch. Expected {self._dimension}."
                )

            if not np.isfinite(query).all():
                raise ValueError("Query vector contains invalid values.")

            if np.linalg.norm(query) == 0:
                raise ValueError("Query vector cannot have zero magnitude.")

            faiss.normalize_L2(query)

            effective_k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(query, effective_k)

            results = []

            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:
                    continue

                metadata = self._metadata[int(idx)]

                results.append(
                    RetrievedChunk(
                        text=metadata["text"],
                        document_name=metadata["document_name"],
                        page_number=metadata["page_number"],
                        chunk_index=metadata["chunk_index"],
                        similarity_score=float(score),
                    )
                )

            return results

    @property
    def total_chunks(self) -> int:
        with self._lock:
            return 0 if self._index is None else self._index.ntotal


    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._index is not None and self._index.ntotal > 0


    def list_documents(self) -> list[dict]:
        """Return document names, distinct page counts, and chunk counts."""

        with self._lock:
            documents = {}

            for metadata in self._metadata:
                name = metadata["document_name"]

                document = documents.setdefault(
                    name,
                    {"name": name, "pages": set(), "chunks": 0},
                )

                document["pages"].add(metadata["page_number"])
                document["chunks"] += 1

            return [
                {
                    "name": doc["name"],
                    "pages": len(doc["pages"]),
                    "chunks": doc["chunks"],
                }
                for doc in documents.values()
            ]

    def reset(self) -> None:
        """Clear the index and its persisted files."""

        with self._lock:
            self._index = None
            self._metadata = []
            self._dimension = None

            for filename in (FAISS_INDEX_FILE, METADATA_FILE):
                path = self._index_dir / filename

                if path.exists():
                    path.unlink()

    def _initialize_index(self, dimension: int) -> None:
        """Create an exact inner-product FAISS index."""

        self._index = faiss.IndexFlatIP(dimension)
        self._dimension = dimension

    def _save(self) -> None:
        """Persist the index and metadata."""

        with self._lock:
            if self._index is None:
                return

            index_path = self._index_dir / FAISS_INDEX_FILE
            metadata_path = self._index_dir / METADATA_FILE

            index_temp = self._index_dir / f"{FAISS_INDEX_FILE}.tmp"
            metadata_temp = self._index_dir / f"{METADATA_FILE}.tmp"

            try:
                faiss.write_index(self._index, str(index_temp))

                with open(metadata_temp, "w", encoding="utf-8") as file:
                    json.dump(self._metadata, file, ensure_ascii=False, indent=2)

                os.replace(index_temp, index_path)
                os.replace(metadata_temp, metadata_path)

            finally:
                if index_temp.exists():
                    index_temp.unlink()

                if metadata_temp.exists():
                    metadata_temp.unlink()

    def _load_if_exists(self) -> None:
        """Load the persisted index and validate its metadata."""

        index_path = self._index_dir / FAISS_INDEX_FILE
        metadata_path = self._index_dir / METADATA_FILE

        if not index_path.exists() and not metadata_path.exists():
            return

        if not index_path.exists() or not metadata_path.exists():
            raise RuntimeError("Incomplete vector store: index or metadata missing.")

        try:
            index = faiss.read_index(str(index_path))

            with open(metadata_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)

            if index.ntotal != len(metadata):
                raise ValueError(
                    f"Index/metadata mismatch: {index.ntotal} vectors "
                    f"but {len(metadata)} metadata entries."
                )

            self._index = index
            self._metadata = metadata
            self._dimension = index.d

        except Exception as e:
            raise RuntimeError(
                f"Could not load vector store from {self._index_dir}: {e}"
            ) from e