
---
name: sde-interview-preparation
description: Turn a user's technical PDFs, engineering notes, and system design documents into a structured SDE interview preparation plan with topic-wise questions, grounded answers, and exact source citations. Use when a user wants to study technical material or prepare for software engineering interviews using their own documents.
---

# SDE Interview Preparation Assistant

## Purpose

Help users prepare for Software Development Engineer (SDE) interviews using their own technical documents.

The skill should transform uploaded study material into:
- Structured study plans.
- Topic-wise interview questions.
- Clear technical explanations.
- Answers grounded in the supplied documents.
- Exact source document and page references.

## Supported Topics

- Data Structures and Algorithms
- Operating Systems
- Database Management Systems
- Computer Networks
- Object-Oriented Programming
- SQL
- System Design
- Backend Engineering

## Workflow

1. Identify the user's preparation goal.
2. Locate and inspect the supplied technical documents.
3. Extract relevant text while preserving document and page information.
4. Retrieve relevant passages for the user's question.
5. Provide the retrieved passages and source references to the agent.
6. Generate a clear, structured answer grounded in the available evidence.
7. Cite the source document and page number for document-derived claims.

## Grounding Rules

- Never invent information and attribute it to a supplied document.
- Clearly distinguish document-supported information from general technical knowledge.
- If the documents do not contain enough relevant information, say so.
- Never fabricate document names, quotations, or page numbers.
- Preserve source references throughout document processing and retrieval.

## Retrieval and Evidence Rules

1. Search the user's indexed documents before answering document-specific questions.
2. Use the retrieved passages as the primary evidence for document-based answers.
3. Treat similarity scores as relevance signals, not proof of correctness.
4. Do not assume that the top retrieved passage is always relevant.
5. If retrieved passages are insufficient or unrelated, explain that the documents do not provide enough information.
6. You may supplement answers with general technical knowledge, but clearly label it as additional context.
7. Cite document-derived claims using the exact document name and page number returned by retrieval.
8. Never invent missing details or source references.
9. If the user asks about a topic not covered in their documents, explain the limitation before offering a general explanation.

## Study Plan Generation

When asked to create a study plan:

1. List the user's indexed documents using `list_documents()`.
2. Identify topics and subtopics using document content and relevant retrieval queries.
3. Estimate topic coverage based on the available material. Do not present estimates as objective importance or interview frequency.
4. Identify knowledge gaps and topics with insufficient supporting material.
5. Organize topics into a logical learning sequence based on prerequisites.
6. Generate topic-wise interview questions at appropriate difficulty levels.
7. Include conceptual revision, coding practice, and practical examples where relevant.
8. Recommend revision checkpoints and mock interview practice.
9. Reference source documents and page numbers wherever recommendations are based on supplied material.

Do not claim that a study plan covers an entire SDE interview syllabus unless the available documents support that claim.

Adapt the plan to the user's preparation timeline and experience level when provided.

## Answer Format

For technical questions, prefer:

1. Definition
2. Why it matters
3. How it works
4. Example
5. Interview takeaway
6. Source references

Adapt the format when a shorter answer is more appropriate.

## Tool and Script Usage

This skill runs locally on the buyer's machine through their AI agent. It does not require a hosted backend or an external LLM API key for document ingestion and retrieval.

The agent must have access to:
- A compatible Python environment.
- Python script execution.
- The skill's packaged files.
- Read and write access to a persistent user workspace.

Before using the skill:

1. Check that the required Python dependencies are installed.
2. If dependencies are missing, use the packaged `requirements.txt` to install them when installation is permitted. Otherwise, ask the user to install them.
3. Ensure the `scripts/` directory is available on Python's import path.
4. Create or select a persistent workspace for the user's documents and index.
5. Initialize the skill using the public Python interface.

Do not assume that the agent platform automatically installs dependencies or provides persistent storage.

The scripts are organized as separate Python modules. Add the packaged `scripts/` directory to `PYTHONPATH` or the equivalent Python import path so that the modules can import one another.

The agent is responsible for reasoning, answer composition, study-plan generation, and presenting source citations.

## Python Interface

The packaged skill exposes the following public Python interface:

`SDEInterviewSkill(workspace_dir)`

Import it using:

`from skill_interface import SDEInterviewSkill`

Ensure the packaged `scripts/` directory is on Python's import path before importing.

Create one skill instance per user's workspace.

Available methods:

### 1. Ingest a PDF

`ingest_pdf(pdf_path)`

- Accepts a PDF located inside the assigned workspace.
- Supports PDFs up to 20 MB.
- Rejects duplicate document filenames within the workspace.
- Extracts text, splits it into chunks, generates local embeddings, and stores them in FAISS.
- Preserves document names and page numbers.

### 2. Search documents

`search_documents(question, top_k=4)`

- Retrieves semantically relevant passages from the user's indexed documents.
- Returns passage text, document name, page number, chunk index, and similarity score.
- Use retrieved passages as evidence when answering questions.

### 3. List documents

`list_documents()`

- Returns the documents indexed in the current workspace.
- Use this to check which documents are available before answering.

Do not access another user's workspace or reuse another user's index.

The agent is responsible for reasoning, generating explanations, creating study plans, and presenting source citations.

## Runtime Requirements and Setup

### Python

- Python 3.14.2 was used successfully during development and local testing.
- Use a Python version compatible with all pinned dependencies.
- The agent must be able to execute Python scripts and access the local filesystem.

### Dependencies

Install the dependencies listed in the packaged `requirements.txt`:

- `pymupdf==1.28.2` — PDF text extraction.
- `langchain-text-splitters==1.1.2` — Text chunking.
- `sentence-transformers==6.3.0` — Local text embeddings.
- `faiss-cpu==1.15.0` — Vector similarity search.
- `numpy==2.4.4` — Numerical operations.

Installation command:

`python -m pip install -r requirements.txt`

Run this command from the skill directory, or provide the correct path to `requirements.txt`.

### Embedding Model

The skill uses:

`sentence-transformers/all-MiniLM-L6-v2`

- Embeddings are generated locally.
- The model may need to be downloaded from Hugging Face on first use.
- Internet access is required for the initial download unless the model is already cached.
- Subsequent executions can reuse the cached model.

No Hugging Face API token is required for this public model.

### Workspace and Persistence

- Use a dedicated, persistent local workspace for each user.
- The workspace stores the user's PDFs, FAISS index, and associated metadata.
- The agent must have permission to read and write to this directory.
- If the agent's execution environment is temporary or ephemeral, use a persistent directory provided by the user or platform.
- Do not assume that files will survive a reset of an ephemeral execution environment.

The skill does not send documents to an external hosted RAG service.

## Document Limitations and Error Handling

- Only PDF documents are supported.
- Each PDF must be no larger than 20 MB.
- Scanned or image-only PDFs are not supported because OCR is not available.
- Password-protected PDFs are not supported.
- PDFs must be placed inside the assigned user workspace.
- Duplicate filenames within the same workspace are rejected.
- Each workspace must have one active skill instance. Multiple independent processes or instances sharing the same workspace are not supported.
- If a PDF cannot be processed, explain the error clearly and do not claim that it was indexed.
- If no documents are indexed, ask the user to provide a supported PDF before attempting document-based retrieval.

## Company Research

When the user requests company-specific interview preparation, use available agent research tools to investigate:

- Company engineering domains and products.
- Technology stacks and engineering practices.
- Publicly reported interview processes.
- Role-specific technical requirements.
- Relevant SDE interview topics.

Research rules:

1. Prefer official company career pages, engineering blogs, and documentation.
2. Use recent and relevant sources wherever possible.
3. Distinguish verified company information from candidate-reported interview experiences.
4. Cite external sources when research tools provide source references.
5. Clearly separate externally researched information from the user's uploaded documents.
6. Never invent interview questions or claim that a company follows a particular interview process without supporting evidence.
7. If reliable company-specific information is unavailable, say so.
