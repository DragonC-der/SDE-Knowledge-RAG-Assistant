"""
vector_store.py — FAISS-backed vector store for chunk storage and retrieval.

Responsibilities:
  1. Build and maintain a FAISS index of chunk embeddings
  2. Persist the index and metadata to disk (survives server restarts)
  3. Accept a query vector and return the top-K most similar chunks

Renamed from retrieval.py → vector_store.py because this module's
primary concern is storage. The retrieval *orchestration* (embed query →
search → return chunks) lives in retrieval.py.

Architecture: parallel data structures
  FAISS index   → stores float vectors, searched by integer position
  metadata list → stores dicts (text, doc_name, page, chunk_index) at same positions

  Position i in the FAISS index corresponds to position i in metadata list.
  This invariant must never be violated.

Storage layout:
  data/vector_store/index.faiss   — binary FAISS index
  data/vector_store/metadata.json — parallel metadata list
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from app.config import settings
from app.rag.ingestion import DocumentChunk

logger = logging.getLogger(__name__)

FAISS_INDEX_FILE = "index.faiss"
METADATA_FILE = "metadata.json"


@dataclass
class RetrievedChunk:
    """A chunk returned by similarity search, with its similarity score."""
    text: str
    document_name: str
    page_number: int
    chunk_index: int
    similarity_score: float


class VectorStore:
    """
    Manages a FAISS index plus parallel metadata for semantic chunk retrieval.

    Lifecycle:
      1. On startup: load() if index exists on disk, else start empty
      2. On document upload: add_chunks() — stores vectors + metadata
      3. On user query: search() — find top-K similar chunks

    Thread safety: not implemented (single-process portfolio project).
    Production: add threading.Lock around add_chunks() and search().
    """

    def __init__(self, index_dir: str | None = None):
        self._index_dir = Path(index_dir or settings.vector_store_path)
        self._index_dir.mkdir(parents=True, exist_ok=True)

        self._index: faiss.Index | None = None
        self._metadata: list[dict] = []
        self._dimension: int | None = None

        self._load_if_exists()

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> None:
        """
        Add document chunks and their embedding vectors to the index.

        Args:
            chunks:  DocumentChunk objects (source of metadata).
            vectors: Parallel list of embedding vectors (same length as chunks).

        Persists to disk immediately after every write.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks and vectors must have equal length. "
                f"Got {len(chunks)} chunks and {len(vectors)} vectors."
            )
        if not chunks:
            logger.warning("add_chunks called with empty list — nothing to add.")
            return

        dimension = len(vectors[0])

        if self._index is None:
            self._initialize_index(dimension)
        elif dimension != self._dimension:
            raise ValueError(
                f"Vector dimension mismatch. Index has dimension {self._dimension}, "
                f"but new vectors have dimension {dimension}."
            )

        vector_matrix = np.array(vectors, dtype=np.float32)
        faiss.normalize_L2(vector_matrix)
        self._index.add(vector_matrix)

        for chunk in chunks:
            self._metadata.append(chunk.to_metadata_dict())

        logger.info(
            f"Added {len(chunks)} chunks to index. "
            f"Total vectors: {self._index.ntotal}"
        )
        self._save()

    def search(
        self,
        query_vector: list[float],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Find the top-K chunks most similar to the query vector.

        What happens internally:
          1. query_vector normalized → float32
          2. FAISS computes inner product against ALL stored vectors (exact, O(n))
          3. Returns K highest inner products (= K highest cosine similarities)
          4. Integer indices → metadata → RetrievedChunk objects

        Returns results ordered by similarity descending (best first).
        """
        top_k = top_k or settings.top_k

        if self._index is None or self._index.ntotal == 0:
            raise RuntimeError(
                "Vector store is empty. Upload at least one document before querying."
            )

        effective_k = min(top_k, self._index.ntotal)
        query_matrix = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(query_matrix)

        D, I = self._index.search(query_matrix, effective_k)
        scores, indices = D[0], I[0]

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores, indices):
            if idx == -1:
                continue
            meta = self._metadata[idx]
            results.append(RetrievedChunk(
                text=meta["text"],
                document_name=meta["document_name"],
                page_number=meta["page_number"],
                chunk_index=meta["chunk_index"],
                similarity_score=float(score),
            ))

        if results:
            logger.info(
                f"Search returned {len(results)} chunks "
                f"(top: {results[0].similarity_score:.4f}, "
                f"bottom: {results[-1].similarity_score:.4f})"
            )
        return results

    @property
    def total_chunks(self) -> int:
        return 0 if self._index is None else self._index.ntotal

    def list_documents(self) -> list[dict]:
        """Per-document summary: name, distinct pages, chunk count."""
        docs: dict[str, dict] = {}
        for m in self._metadata:
            d = docs.setdefault(m["document_name"], {"name": m["document_name"], "pages": set(), "chunks": 0})
            d["pages"].add(m["page_number"])
            d["chunks"] += 1
        return [{"name": d["name"], "pages": len(d["pages"]), "chunks": d["chunks"]} for d in docs.values()]

    def reset(self) -> None:
        """Delete every vector and the persisted index files."""
        self._index = None
        self._metadata = []
        for name in (FAISS_INDEX_FILE, METADATA_FILE):
            f = self._index_dir / name
            if f.exists():
                f.unlink()
        logger.info("Vector store reset.")

    @property
    def is_ready(self) -> bool:
        return self._index is not None and self._index.ntotal > 0

    def _initialize_index(self, dimension: int) -> None:
        """
        Create a FAISS IndexFlatIP for exact cosine similarity search.

        IndexFlatIP: inner product on L2-normalized vectors = cosine similarity.
        Exact search, O(n) per query. Correct for portfolio scale (thousands of chunks).
        Production alternative: IndexIVFFlat or IndexHNSWFlat for approximate search.
        """
        self._index = faiss.IndexFlatIP(dimension)
        self._dimension = dimension
        logger.info(f"Initialized FAISS IndexFlatIP, dimension={dimension}")

    def _save(self) -> None:
        """Persist FAISS index and metadata to data/vector_store/."""
        if self._index is None:
            return
        faiss.write_index(self._index, str(self._index_dir / FAISS_INDEX_FILE))
        with open(self._index_dir / METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved index ({self._index.ntotal} vectors) to {self._index_dir}")

    def _load_if_exists(self) -> None:
        """Load persisted index from disk on startup. Start fresh if not found."""
        index_path = self._index_dir / FAISS_INDEX_FILE
        metadata_path = self._index_dir / METADATA_FILE

        if not index_path.exists() or not metadata_path.exists():
            logger.info("No existing vector store found. Starting fresh.")
            return

        try:
            self._index = faiss.read_index(str(index_path))
            self._dimension = self._index.d
            with open(metadata_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)

            if self._index.ntotal != len(self._metadata):
                raise RuntimeError(
                    f"Index/metadata mismatch: FAISS has {self._index.ntotal} vectors "
                    f"but metadata has {len(self._metadata)} entries. "
                    f"Delete {self._index_dir} and re-upload documents."
                )
            logger.info(
                f"Loaded vector store: {self._index.ntotal} vectors, "
                f"dimension={self._dimension}"
            )
        except Exception as e:
            logger.error(f"Failed to load vector store: {e}. Starting fresh.")
            self._index = None
            self._metadata = []
            self._dimension = None


class QdrantVectorStore:
    """
    Qdrant-backed store with the same interface as the FAISS `VectorStore`:
    add_chunks, search, total_chunks, is_ready, list_documents, reset.

    Vectors live in Qdrant Cloud, so the index survives app restarts.
    Cosine distance is used, so scores match the FAISS inner-product-on-
    normalised-vectors scores (higher = more similar).
    The collection is created lazily on the first upload, once the embedding
    dimension is known.
    """

    UPSERT_BATCH = 100

    def __init__(self, client=None, collection: str | None = None):
        if client is None:
            from qdrant_client import QdrantClient
            if not settings.qdrant_url:
                raise RuntimeError(
                    "VECTOR_STORE_PROVIDER=qdrant requires QDRANT_URL (and QDRANT_API_KEY)."
                )
            if settings.qdrant_url == ":memory:":
                client = QdrantClient(":memory:")
            else:
                client = QdrantClient(
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key or None,
                    timeout=30,
                )
        self._client = client
        self._collection = collection or settings.qdrant_collection

    # -- helpers -----------------------------------------------------------
    def _exists(self) -> bool:
        return self._client.collection_exists(self._collection)

    def add_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks and vectors length mismatch: {len(chunks)} vs {len(vectors)}"
            )
        if not chunks:
            return

        import uuid
        from qdrant_client import models

        dimension = len(vectors[0])
        if not self._exists():
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )
        else:
            existing = self._client.get_collection(self._collection).config.params.vectors.size
            if existing != dimension:
                raise ValueError(
                    f"Vector dimension mismatch. Collection has dimension {existing}, "
                    f"but new vectors have dimension {dimension}."
                )

        points = [
            models.PointStruct(id=str(uuid.uuid4()), vector=list(map(float, v)),
                               payload=c.to_metadata_dict())
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), self.UPSERT_BATCH):
            self._client.upsert(self._collection, points=points[i:i + self.UPSERT_BATCH], wait=True)
        logger.info(f"Added {len(points)} chunks to Qdrant collection '{self._collection}'")

    def search(self, query_vector: list[float], top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or settings.top_k
        if not self.is_ready:
            raise RuntimeError(
                "Vector store is empty. Upload at least one document before querying."
            )
        res = self._client.query_points(
            collection_name=self._collection,
            query=list(map(float, query_vector)),
            limit=top_k,
            with_payload=True,
        )
        return [
            RetrievedChunk(
                text=p.payload["text"],
                document_name=p.payload["document_name"],
                page_number=p.payload["page_number"],
                chunk_index=p.payload["chunk_index"],
                similarity_score=float(p.score),
            )
            for p in res.points
        ]

    @property
    def total_chunks(self) -> int:
        try:
            if not self._exists():
                return 0
            return self._client.count(self._collection, exact=True).count
        except Exception as e:  # health checks must not crash if Qdrant is unreachable
            logger.error(f"Qdrant count failed: {e}")
            return 0

    @property
    def is_ready(self) -> bool:
        return self.total_chunks > 0

    def list_documents(self) -> list[dict]:
        if not self._exists():
            return []
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=500, offset=offset, with_payload=["document_name", "page_number"],
                with_vectors=False,
            )
            for p in points:
                d = docs.setdefault(p.payload["document_name"],
                                    {"name": p.payload["document_name"], "pages": set(), "chunks": 0})
                d["pages"].add(p.payload["page_number"])
                d["chunks"] += 1
            if offset is None:
                break
        return [{"name": d["name"], "pages": len(d["pages"]), "chunks": d["chunks"]} for d in docs.values()]

    def reset(self) -> None:
        if self._exists():
            self._client.delete_collection(self._collection)
        logger.info(f"Qdrant collection '{self._collection}' deleted.")


def create_vector_store():
    """Pick the backend from VECTOR_STORE_PROVIDER ('faiss' default, or 'qdrant')."""
    provider = settings.vector_store_provider.lower()
    if provider == "qdrant":
        return QdrantVectorStore()
    if provider == "faiss":
        return VectorStore()
    raise ValueError(f"Unknown VECTOR_STORE_PROVIDER '{settings.vector_store_provider}'. Use 'faiss' or 'qdrant'.")


# Module-level singleton — one instance shared across all requests.
vector_store = create_vector_store()
