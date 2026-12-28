
"""
skill_interface.py — Public interface for the SDE Interview Preparation skill.

Provides simple operations for an agent:
1. Ingest user-provided PDF documents.
2. Search indexed documents semantically.
3. List documents in the current workspace.

The agent handles reasoning and answer generation.
This module handles document processing and retrieval only.
"""

from pathlib import Path

from document_ingestion import DocumentIngestionPipeline
from retrieval import RetrievalPipeline
from embeddings import EmbeddingModel


class SDEInterviewSkill:
    """Agent-facing interface for document-based SDE interview preparation."""

    def __init__(self, workspace_dir: str | Path):
        if not workspace_dir:
            raise ValueError("A workspace directory is required.")

        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        # Share one embedding model between ingestion and retrieval.

        self.embedding_model = EmbeddingModel()

        self.ingestion_pipeline = DocumentIngestionPipeline(
            workspace_dir=self.workspace_dir,
            embedding_model=self.embedding_model,
        )

        # Reuse the exact same VectorStore instance.
        self.retrieval_pipeline = RetrievalPipeline(
            index_dir=self.workspace_dir / "vector_store",
            embedding_model=self.embedding_model,
            vector_store=self.ingestion_pipeline.vector_store,
)

    def ingest_pdf(self, pdf_path: str | Path) -> dict:
        """Ingest a PDF into the current workspace."""
        return self.ingestion_pipeline.ingest_pdf(pdf_path)

    def search_documents(
        self,
        question: str,
        top_k: int = 4,
    ) -> list[dict]:
        """Retrieve relevant passages with their source references."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        results = self.retrieval_pipeline.retrieve(
            question=question,
            top_k=top_k,
        )

        return [
            {
                "text": result.text,
                "source": result.document_name,
                "page": result.page_number,
                "chunk_index": result.chunk_index,
                "similarity_score": result.similarity_score,
            }
            for result in results
        ]

    def list_documents(self) -> list[dict]:
        """List documents currently indexed in this workspace."""
        return self.ingestion_pipeline.vector_store.list_documents()