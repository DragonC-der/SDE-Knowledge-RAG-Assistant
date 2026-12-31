# SDE Interview Preparation Assistant

A standalone agent skill that turns your technical PDFs and engineering notes into a searchable knowledge base for structured Software Development Engineer (SDE) interview preparation.

The skill handles PDF ingestion, local semantic embeddings, and FAISS-based retrieval. Your AI agent uses the retrieved passages to create study plans, explain concepts, and generate interview questions with source references.

## Features

- Extracts text and page numbers from PDF documents.
- Splits documents into overlapping chunks.
- Generates local embeddings using `all-MiniLM-L6-v2`.
- Uses FAISS for semantic similarity search.
- Preserves document names and page-level source metadata.
- Supports isolated workspaces for different users or projects.
- Requires no external LLM API key.

## Requirements

- Python 3.10 or later (Python 3.14.2 tested in development).
- Internet access for the initial embedding model download.
- Sufficient disk space and memory for PyTorch and the embedding model.

## Installation

From the `agensi-skill` directory:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Embedding Model

The skill uses:

`sentence-transformers/all-MiniLM-L6-v2`

The model is downloaded automatically from Hugging Face the first time the skill initializes its embedding model.

- Embedding dimension: 384
- Embeddings are normalized.
- FAISS uses inner-product similarity, equivalent to cosine similarity for normalized vectors.
- Subsequent runs reuse the locally cached model.

An internet connection is required for the first download unless the model has already been cached or installed locally.

## Basic Usage

# Linux / macOS
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"

# Windows PowerShell
$env:PYTHONPATH="$PWD\scripts;$env:PYTHONPATH"

Add the `scripts` directory to your Python import path, then initialize the public interface:

```python
from skill_interface import SDEInterviewSkill

skill = SDEInterviewSkill(
    workspace_dir="./workspace"
)
```

Ingest a PDF:

```python
result = skill.ingest_pdf("./workspace/os_notes.pdf")
print(result)
```

Search indexed documents:

```python
results = skill.search_documents(
    "What causes deadlocks in operating systems?",
    top_k=4
)

for item in results:
    print(item["text"])
    print(item["source"])
    print(item["page"])
```

List indexed documents:

```python
documents = skill.list_documents()
print(documents)
```

The AI agent is responsible for reasoning over retrieved passages, generating explanations, creating study plans, and presenting citations.

## Workspace and Data Isolation

Each skill instance must use its own workspace directory.

- PDFs must be located inside that workspace.
- The vector index and metadata are stored inside the workspace.
- Separate workspaces do not share documents or indexes.
- Duplicate document filenames within a workspace are rejected.
- Use one active skill instance per workspace.

Do not point multiple independent processes or skill instances at the same workspace.

## Document Limitations

- PDF files only.
- Maximum PDF size: 20 MB.
- Password-protected PDFs are not supported.
- Scanned or image-only PDFs are not supported because OCR is not included.
- PDFs must be stored inside the configured workspace.

## Troubleshooting

**Model download fails**

Check your internet connection and retry initialization. Hugging Face access may be temporarily rate-limited.

**No documents found**

Make sure the PDF was successfully ingested into the same workspace used for searching.

**No useful search results**

Try a more specific question using terminology present in the source documents. Semantic retrieval returns the closest available passages; relevance is not guaranteed.

**Corrupt or unsupported PDF**

Check that the PDF opens normally and contains extractable text.

## Project Structure

```text
agensi-skill/
├── SKILL.md
├── README.md
├── requirements.txt
├── references/
└── scripts/
    ├── document_ingestion.py
    ├── embeddings.py
    ├── ingestion.py
    ├── pdf_parser.py
    ├── retrieval.py
    ├── skill_interface.py
    └── vector_store.py
```

## License

Review the licenses of all dependencies before redistributing this skill commercially. PDF text extraction uses pypdf, which is distributed under the BSD-3-Clause license.

## Automated Tests

Run the automated integration suite from the skill root after installing dependencies:

```bash
python -m pip install -r requirements.txt
python tests/run_tests.py
```

The suite creates temporary selectable-text and invalid PDF fixtures, then checks PDF extraction, page-number preservation (including blank pages), chunking, the real embedding model, FAISS ingestion and retrieval, the public skill interface, persistence, workspace isolation, duplicate rejection, input validation, encrypted/scanned PDF handling, and the 20 MB file-size limit. It uses a temporary workspace and does not modify your documents. The first run may download the embedding model if it is not already cached.
