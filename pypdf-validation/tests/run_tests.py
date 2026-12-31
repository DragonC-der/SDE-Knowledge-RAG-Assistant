#!/usr/bin/env python3
"""Automated integration tests for the SDE Interview Preparation skill.

Run from the extracted skill directory:
    python tests/run_tests.py

The first run may download sentence-transformers/all-MiniLM-L6-v2.
All test files and indexes are created in a temporary directory and removed
when the test run finishes. No existing user workspace is modified.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

try:
    from pypdf import PdfReader, PdfWriter
    from embeddings import EmbeddingModel
    from pdf_parser import extract_text_from_pdf, get_pdf_info
    from ingestion import chunk_pages
    from document_ingestion import DocumentIngestionPipeline
    from retrieval import RetrievalPipeline
    from vector_store import VectorStore
    from skill_interface import SDEInterviewSkill
except Exception as exc:  # fail with an actionable dependency message
    raise SystemExit(
        "Could not import the skill or its dependencies. From the skill root, "
        "run: python -m pip install -r requirements.txt\n"
        f"Import error: {exc}"
    ) from exc


def _pdf_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def create_text_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a small, selectable-text PDF without adding test-only packages."""
    objects: list[bytes] = []
    page_ids = [3 + i * 2 for i in range(len(page_texts))]
    content_ids = [page_id + 1 for page_id in page_ids]

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects.append(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_texts)} >>".encode()
    )

    for page_id, content_id, text in zip(page_ids, content_ids, page_texts):
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {3 + 2 * len(page_texts)} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode()
        )
        lines = text.splitlines() or [text]
        commands = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for index, line in enumerate(lines):
            if index:
                commands.append("T*")
            commands.append(f"({_pdf_escape(line)}) Tj")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1", errors="replace")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )

    font_id = 3 + 2 * len(page_texts)
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    info_id = font_id + 1
    objects.append(b"<< /Title (Automated SDE Skill Test) /Author (Test Suite) >>")

    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data.extend(f"{number} 0 obj\n".encode())
        data.extend(obj)
        data.extend(b"\nendobj\n")

    xref_offset = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    data.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {info_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    path.write_bytes(data)


def create_encrypted_pdf(source: Path, target: Path) -> None:
    reader = PdfReader(str(source))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("test-password")
    with target.open("wb") as handle:
        writer.write(handle)


class SkillPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        print("\nLoading the real Sentence-Transformers embedding model...")
        cls.embedding_model = EmbeddingModel()
        if cls.embedding_model.embedding_dimension != 384:
            raise AssertionError(
                "Expected all-MiniLM-L6-v2 to produce 384-dimensional vectors; "
                f"got {cls.embedding_model.embedding_dimension}."
            )

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="sde_skill_tests_")
        self.base = Path(self.temp.name)
        self.workspace = self.base / "workspace_a"
        self.workspace.mkdir()
        self.pdf = self.workspace / "technical_notes.pdf"
        create_text_pdf(
            self.pdf,
            [
                "Operating Systems: Deadlocks. A deadlock occurs when processes wait forever. "
                "The four necessary conditions are mutual exclusion, hold and wait, "
                "no preemption, and circular wait.",
                "Database Systems: B-trees are balanced search trees. They support "
                "efficient search, insertion, and deletion with logarithmic height.",
                "Computer Networks: TCP is a reliable, connection-oriented transport "
                "protocol. It uses acknowledgements, sequence numbers, and retransmission.",
            ],
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _pipeline(self, workspace: Path) -> DocumentIngestionPipeline:
        return DocumentIngestionPipeline(
            workspace_dir=workspace,
            embedding_model=self.embedding_model,
        )

    def test_01_pdf_parser_and_metadata(self) -> None:
        pages = extract_text_from_pdf(self.pdf)
        info = get_pdf_info(self.pdf)
        self.assertEqual(len(pages), 3)
        self.assertEqual([page.page_number for page in pages], [1, 2, 3])
        self.assertIn("Deadlocks", pages[0].text)
        self.assertIn("B-trees", pages[1].text)
        self.assertEqual(info["page_count"], 3)
        self.assertEqual(info["title"], "Automated SDE Skill Test")
        self.assertGreater(info["file_size_bytes"], 0)

    def test_02_chunking_preserves_source_metadata(self) -> None:
        pages = extract_text_from_pdf(self.pdf)
        chunks = chunk_pages(
            pages, document_name=self.pdf.name, chunk_size=100, chunk_overlap=20
        )
        self.assertTrue(chunks)
        self.assertTrue(all(chunk.document_name == self.pdf.name for chunk in chunks))
        self.assertEqual({chunk.page_number for chunk in chunks}, {1, 2, 3})
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        self.assertTrue(all(len(chunk.text) <= 100 for chunk in chunks))

    def test_03_blank_page_numbers_are_preserved(self) -> None:
        mixed = self.workspace / "mixed_pages.pdf"
        create_text_pdf(mixed, ["First page has text.", "", "Third page has text."])
        pages = extract_text_from_pdf(mixed)
        self.assertEqual([page.page_number for page in pages], [1, 3])
        self.assertIn("Third page", pages[1].text)

    def test_04_real_embedding_generation(self) -> None:
        vectors = self.embedding_model.embed_texts(
            ["deadlock circular wait", "B-tree database index"]
        )
        self.assertEqual(len(vectors), 2)
        self.assertTrue(all(len(vector) == 384 for vector in vectors))
        for vector in vectors:
            norm = sum(value * value for value in vector) ** 0.5
            self.assertAlmostEqual(norm, 1.0, places=3)

    def test_04_end_to_end_ingestion_search_and_listing(self) -> None:
        pipeline = self._pipeline(self.workspace)
        result = pipeline.ingest_pdf(self.pdf)
        self.assertEqual(result["document_name"], self.pdf.name)
        self.assertEqual(result["pages_in_pdf"], 3)
        self.assertEqual(result["pages_extracted"], 3)
        self.assertGreater(result["chunks_added"], 0)
        self.assertEqual(result["embedding_dimension"], 384)

        retrieval = RetrievalPipeline(
            index_dir=self.workspace / "vector_store",
            embedding_model=self.embedding_model,
            vector_store=pipeline.vector_store,
        )
        results = retrieval.retrieve(
            "What are the four necessary conditions for operating system deadlock?",
            top_k=3,
        )
        self.assertTrue(results)
        self.assertEqual(results[0].document_name, self.pdf.name)
        self.assertEqual(results[0].page_number, 1)
        self.assertIn("deadlock", results[0].text.lower())
        self.assertGreaterEqual(results[0].similarity_score, -1.0)
        self.assertLessEqual(results[0].similarity_score, 1.0)

        documents = pipeline.vector_store.list_documents()
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["name"], self.pdf.name)
        self.assertEqual(documents[0]["pages"], 3)

    def test_05_persistence_after_reopening_vector_store(self) -> None:
        pipeline = self._pipeline(self.workspace)
        pipeline.ingest_pdf(self.pdf)
        reopened_store = VectorStore(self.workspace / "vector_store")
        self.assertTrue(reopened_store.is_ready)
        self.assertEqual(reopened_store.total_chunks, pipeline.vector_store.total_chunks)
        retrieval = RetrievalPipeline(
            index_dir=self.workspace / "vector_store",
            embedding_model=self.embedding_model,
            vector_store=reopened_store,
        )
        results = retrieval.retrieve("Explain TCP acknowledgements and retransmission", 2)
        self.assertTrue(results)
        self.assertEqual(results[0].page_number, 3)

    def test_06_workspace_isolation(self) -> None:
        first = self._pipeline(self.workspace)
        first.ingest_pdf(self.pdf)
        other_workspace = self.base / "workspace_b"
        other_workspace.mkdir()
        second = self._pipeline(other_workspace)
        self.assertFalse(second.vector_store.is_ready)
        self.assertEqual(second.vector_store.list_documents(), [])

    def test_07_duplicate_document_is_rejected(self) -> None:
        pipeline = self._pipeline(self.workspace)
        pipeline.ingest_pdf(self.pdf)
        with self.assertRaisesRegex(ValueError, "already indexed"):
            pipeline.ingest_pdf(self.pdf)

    def test_08_encrypted_and_image_only_pdfs_are_rejected(self) -> None:
        encrypted = self.workspace / "encrypted.pdf"
        create_encrypted_pdf(self.pdf, encrypted)
        with self.assertRaisesRegex(ValueError, "Password-protected"):
            extract_text_from_pdf(encrypted)

        blank = self.workspace / "image_only.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with blank.open("wb") as handle:
            writer.write(handle)
        with self.assertRaisesRegex(ValueError, "No extractable text"):
            extract_text_from_pdf(blank)

    def test_09_invalid_paths_and_workspace_escape_are_rejected(self) -> None:
        pipeline = self._pipeline(self.workspace)
        with self.assertRaises(FileNotFoundError):
            pipeline.ingest_pdf(self.workspace / "missing.pdf")

        outside = self.base / "outside.pdf"
        create_text_pdf(outside, ["This file is outside the workspace."])
        with self.assertRaisesRegex(ValueError, "inside the assigned workspace"):
            pipeline.ingest_pdf(outside)

        non_pdf = self.workspace / "notes.txt"
        non_pdf.write_text("not a PDF", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Only PDF"):
            pipeline.ingest_pdf(non_pdf)

    def test_10_ingestion_parameter_validation(self) -> None:
        pipeline = self._pipeline(self.workspace)
        with self.assertRaises(ValueError):
            pipeline.ingest_pdf(self.pdf, chunk_size=0)
        with self.assertRaises(ValueError):
            pipeline.ingest_pdf(self.pdf, chunk_size=100, chunk_overlap=100)

    def test_11_retrieval_input_validation(self) -> None:
        pipeline = self._pipeline(self.workspace)
        retrieval = RetrievalPipeline(
            index_dir=self.workspace / "empty_index",
            embedding_model=self.embedding_model,
        )
        with self.assertRaises(ValueError):
            retrieval.retrieve("   ")
        with self.assertRaises(ValueError):
            retrieval.retrieve("deadlock", top_k=0)
        with self.assertRaisesRegex(RuntimeError, "index is empty"):
            retrieval.retrieve("deadlock")

    def test_12_public_skill_interface(self) -> None:
        from unittest.mock import patch

        interface_workspace = self.base / "public_interface_workspace"
        with patch("skill_interface.EmbeddingModel", return_value=self.embedding_model):
            skill = SDEInterviewSkill(interface_workspace)
        interface_pdf = interface_workspace / self.pdf.name
        interface_pdf.parent.mkdir(parents=True, exist_ok=True)
        interface_pdf.write_bytes(self.pdf.read_bytes())

        result = skill.ingest_pdf(interface_pdf)
        self.assertEqual(result["document_name"], self.pdf.name)
        found = skill.search_documents("What is a B-tree?", top_k=2)
        self.assertTrue(found)
        self.assertIn("B-trees", found[0]["text"])
        self.assertEqual(found[0]["source"], self.pdf.name)
        self.assertEqual(found[0]["page"], 2)
        self.assertEqual(skill.list_documents()[0]["name"], self.pdf.name)

    def test_13_maximum_pdf_size_is_enforced(self) -> None:
        oversized = self.workspace / "oversized.pdf"
        with oversized.open("wb") as handle:
            handle.truncate(20 * 1024 * 1024 + 1)
        pipeline = self._pipeline(self.workspace)
        with self.assertRaisesRegex(ValueError, "20 MB"):
            pipeline.ingest_pdf(oversized)


def main() -> int:
    print("SDE Interview Preparation skill — automated integration tests")
    print(f"Skill root: {ROOT}")
    print("A temporary workspace will be used; your existing files are not modified.")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SkillPipelineTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("\nTEST SUMMARY")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
