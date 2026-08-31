# SDE Knowledge RAG Assistant

A production-quality RAG application. Upload technical PDFs (OS, DBMS, CN, DSA, System Design) and ask questions — answers are grounded in your documents, not guessed from the LLM's training data.

```
┌─────────────────────────────────────────────────────┐
│              SDE Knowledge Assistant                │
│                                                     │
│  ┌─────────────┐          ┌─────────────────────┐  │
│  │  Documents  │          │  Ask your notes     │  │
│  │             │          │  anything           │  │
│  │  📄 OS.pdf  │          │                     │  │
│  │  📄 DBMS.pdf│          │ > What is a mutex?  │  │
│  │             │          │                     │  │
│  │ [Choose PDF]│          │  A mutex ensures... │  │
│  └─────────────┘          │  📄 OS.pdf  p.42    │  │
│                           └─────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

---

## How It Works

```
INGESTION (once per document)
  PDF → PyMuPDF → text per page
      → RecursiveCharacterSplitter → overlapping chunks
      → OpenAI text-embedding-3-small → 1536-dim vectors
      → FAISS IndexFlatIP → stored with metadata (doc, page, chunk)

QUERY (per question)
  Question → same embedding model → query vector
           → FAISS cosine similarity search → top-K chunks
           → prompt: [system rules + labeled chunks + question]
           → gpt-4o-mini (temp=0) → grounded answer + sources
```

---

## Project Structure

```
SDE-Knowledge-RAG-Assistant/
│
├── app/
│   ├── main.py              FastAPI app + CORS middleware
│   ├── config.py            All settings via pydantic-settings
│   │
│   ├── api/
│   │   ├── health.py        GET /health
│   │   ├── documents.py     POST /documents/upload
│   │   └── ask.py           POST /ask
│   │
│   ├── models/
│   │   └── schemas.py       Pydantic request/response models
│   │
│   ├── services/
│   │   └── rag_service.py   Pipeline orchestration layer
│   │
│   └── rag/
│       ├── pdf_parser.py    PyMuPDF text extraction
│       ├── ingestion.py     Chunking (RecursiveCharacterSplitter)
│       ├── embeddings.py    OpenAI embeddings wrapper + batching
│       ├── vector_store.py  FAISS index + metadata persistence
│       ├── retrieval.py     Query pipeline (embed → search)
│       ├── generation.py    Prompt construction + LLM call
│       └── source_tracking.py  Source deduplication + score filter
│
├── tests/                   131 unit + API tests (pytest)
│
├── frontend/
│   └── index.html           Single-file frontend (no build step)
│
├── data/
│   ├── uploads/             Temp PDF storage (auto-created)
│   └── vector_store/        FAISS index + metadata (auto-created)
│
├── .env.example             Config template
├── Dockerfile               Multi-stage production build
└── requirements.txt
```

---

## Technology Stack

| Layer | Library | Why |
|---|---|---|
| API | FastAPI + uvicorn | Async, Pydantic validation, auto OpenAPI docs |
| PDF | PyMuPDF (fitz) | Fast, handles complex layouts, reliable unicode |
| Chunking | langchain-text-splitters | `RecursiveCharacterTextSplitter` — best boundary-aware splitter |
| Embeddings | openai (text-embedding-3-small) | 1536 dims, cheap, fast, high quality |
| LLM | openai (gpt-4o-mini) | Cost-effective, capable, temperature=0 for grounded answers |
| Vector DB | faiss-cpu | Local, no infra, exact cosine similarity search |
| Config | pydantic-settings | Typed, validated, fails fast on misconfiguration |
| Frontend | Vanilla HTML/CSS/JS | Zero dependencies, no build step, opens directly in browser |

---

## Running Locally

### Prerequisites

- Python 3.11 or 3.12
- An [OpenAI API key](https://platform.openai.com/api-keys)
- Git

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/sde-rag-assistant.git
cd sde-rag-assistant
```

### Step 2 — Create a virtual environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate.bat
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure environment

```bash
cp .env.example .env
```

Open `.env` and set your API key:

```
OPENAI_API_KEY=sk-...your-key-here...
```

All other values have sensible defaults. See [Environment Variables](#environment-variables) for the full list.

### Step 5 — Start the backend

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

You should see:

```
INFO  | app.main | Starting SDE Knowledge RAG Assistant
INFO  | app.main | Upload dir   : data/uploads
INFO  | app.main | Vector store : data/vector_store
INFO  | uvicorn.error | Application startup complete.
```

The API is now running at `http://localhost:8000`.
Interactive docs are at `http://localhost:8000/docs`.

### Step 6 — Open the frontend

Open `frontend/index.html` directly in your browser:

```bash
# macOS
open frontend/index.html

# Linux
xdg-open frontend/index.html

# Windows
start frontend/index.html
```

Or serve it with any static server (avoids some browser file:// restrictions):

```bash
# Python built-in server (from the project root)
python -m http.server 5500 --directory frontend

# Then open: http://localhost:5500
```

### Step 7 — Use the app

1. Click **Choose PDF** in the sidebar and upload a PDF (e.g. your OS notes)
2. Wait for the "N chunks indexed" confirmation toast
3. Type a question and press Enter

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# Specific file
pytest tests/test_retrieval.py -v

# With coverage
pytest tests/ --cov=app --cov-report=term-missing
```

Tests use mocked OpenAI calls — no API key needed, no cost.

---

## Running with Docker

### Build the image

```bash
docker build -t sde-rag-assistant .
```

### Run the container

```bash
docker run \
  -p 8000:8000 \
  --env-file .env \
  -v $(pwd)/data:/home/appuser/app/data \
  sde-rag-assistant
```

**What each flag does:**

| Flag | Purpose |
|---|---|
| `-p 8000:8000` | Map container port 8000 to your machine's port 8000 |
| `--env-file .env` | Inject your `.env` file as environment variables |
| `-v $(pwd)/data:...` | Mount local `data/` so the FAISS index persists between restarts |

### Open the frontend

The Docker container only runs the backend API. Open `frontend/index.html` in your browser as described in Step 6 above.

### Verify it's running

```bash
curl http://localhost:8000/health
# {"status":"ok","index_loaded":false,"total_chunks":0}
```

---

## API Reference

### `GET /health`

Returns service status. Always 200 if the process is running.

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "index_loaded": true, "total_chunks": 342}
```

---

### `POST /documents/upload`

Upload and ingest a PDF document.

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@Operating_Systems.pdf"
```

```json
{
  "message": "Document ingested successfully.",
  "document_name": "Operating_Systems.pdf",
  "chunks_created": 87,
  "pages_processed": 34
}
```

| Status | Meaning |
|---|---|
| 201 | Document ingested |
| 400 | Not a PDF / empty / too large / scanned (no text layer) |
| 500 | OpenAI embedding API failure |

---

### `POST /ask`

Ask a question. The system retrieves relevant chunks and returns a grounded answer.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between a semaphore and a mutex?"}'
```

```json
{
  "answer": "Based on the provided context: A mutex allows only one thread to hold the lock at a time and must be released by the acquiring thread. A semaphore is an integer variable controlled by wait() and signal() — it does not enforce ownership...",
  "sources": [
    {"document_name": "OS_Notes.pdf", "page_number": 42, "chunk_index": 17},
    {"document_name": "OS_Notes.pdf", "page_number": 43, "chunk_index": 18}
  ],
  "question": "What is the difference between a semaphore and a mutex?",
  "chunks_retrieved": 4
}
```

| Status | Meaning |
|---|---|
| 200 | Answer generated |
| 422 | Question missing / too short / too long |
| 503 | No documents uploaded yet |
| 500 | OpenAI API failure |

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | **Yes** | — | Your OpenAI API key |
| `EMBEDDING_MODEL` | No | `text-embedding-3-small` | Embedding model |
| `LLM_MODEL` | No | `gpt-4o-mini` | Chat completion model |
| `CHUNK_SIZE` | No | `800` | Max characters per chunk |
| `CHUNK_OVERLAP` | No | `150` | Overlap between chunks |
| `TOP_K` | No | `4` | Chunks retrieved per query |
| `VECTOR_STORE_PATH` | No | `data/vector_store` | FAISS index directory |
| `UPLOAD_DIR` | No | `data/uploads` | Temp upload directory |
| `MAX_UPLOAD_SIZE_MB` | No | `20` | Max PDF file size |
| `DEBUG` | No | `false` | Verbose logging |
| `CORS_ORIGINS` | No | `["*"]` | Allowed frontend origins |

---

## Deployment

### Option 1 — Deploy backend to Render (free tier)

1. Push your code to GitHub (make sure `.env` is in `.gitignore`)

2. Go to [render.com](https://render.com) → **New Web Service**

3. Connect your GitHub repository

4. Set the following:

   | Field | Value |
   |---|---|
   | **Runtime** | Python 3 |
   | **Build Command** | `pip install -r requirements.txt` |
   | **Start Command** | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |

5. Under **Environment Variables**, add:
   ```
   OPENAI_API_KEY = sk-...your-key...
   CORS_ORIGINS   = ["https://your-frontend-url.com"]
   ```

6. Click **Deploy**. Your API will be live at `https://your-app.onrender.com`

7. Update `frontend/index.html` line:
   ```js
   const API = 'https://your-app.onrender.com';
   ```

> **Note on Render free tier:** The FAISS index lives in memory and is lost on restart (free tier has no persistent disk). Upload documents again after each restart. For persistence, upgrade to a paid plan and use a disk mount at `/data`.

---

### Option 2 — Deploy backend to Railway

1. Install the Railway CLI: `npm install -g @railway/cli`

2. Login and initialize:
   ```bash
   railway login
   railway init
   ```

3. Set environment variables:
   ```bash
   railway variables set OPENAI_API_KEY=sk-...
   railway variables set CORS_ORIGINS='["https://your-frontend.com"]'
   ```

4. Deploy:
   ```bash
   railway up
   ```

5. Get your URL:
   ```bash
   railway domain
   ```

Railway provides a persistent volume — attach one at `/home/appuser/app/data` to keep the FAISS index across deploys.

---

### Option 3 — Deploy frontend to GitHub Pages

The frontend is a single HTML file — no build step.

1. Create a `gh-pages` branch (or use the `docs/` folder in `main`)

2. Copy `frontend/index.html` there

3. Before pushing, update the API URL in `index.html`:
   ```js
   const API = 'https://your-backend.onrender.com';
   ```

4. Go to your repo → **Settings → Pages** → set source to `gh-pages` branch

5. Your frontend will be live at `https://your-username.github.io/sde-rag-assistant`

---

### Option 4 — Deploy frontend to Netlify (drag and drop)

1. Update the API URL in `frontend/index.html`

2. Go to [netlify.com](https://netlify.com) → **Add new site → Deploy manually**

3. Drag the `frontend/` folder into the Netlify drop zone

4. Done — instant HTTPS URL

---

### Option 5 — Full Docker deployment (VPS / EC2)

If you have a VPS (DigitalOcean, EC2, Hetzner):

```bash
# On your server
git clone https://github.com/your-username/sde-rag-assistant.git
cd sde-rag-assistant

# Create .env
echo "OPENAI_API_KEY=sk-..." > .env
echo 'CORS_ORIGINS=["https://your-domain.com"]' >> .env

# Build and run
docker build -t sde-rag-assistant .
docker run -d \
  --name rag \
  --restart unless-stopped \
  -p 8000:8000 \
  --env-file .env \
  -v $(pwd)/data:/home/appuser/app/data \
  sde-rag-assistant
```

Use Nginx as a reverse proxy in front of port 8000, with Certbot for HTTPS.

---

## Example Questions

After uploading your notes:

- *"What is the difference between a semaphore and a mutex?"*
- *"Explain the Banker's algorithm for deadlock avoidance."*
- *"What are the ACID properties of a database transaction?"*
- *"How does TCP handle congestion control?"*
- *"What is the time complexity of quicksort in the worst case?"*
- *"Explain consistent hashing and when it's used in system design."*
- *"What is the difference between process and thread?"*
- *"How does B+ tree differ from a B tree?"*

---

## Limitations

- **Scanned PDFs** — image-only PDFs have no text layer. PyMuPDF cannot extract text; OCR is not included.
- **No document updates** — re-uploading a file appends new chunks rather than replacing old ones.
- **No user isolation** — all documents share one index. Any user can query any uploaded document.
- **Single process** — the FAISS index is in-memory and not safe to share across workers. One uvicorn worker only.
- **No auth** — no API keys or login. Add FastAPI middleware for production use.

---

## Resume Bullets

> **Built a RAG-based document Q&A system** (Python, FastAPI, FAISS) — full pipeline from PDF ingestion to semantic retrieval and grounded LLM generation; answers cite source documents and page numbers.

> **Implemented a two-pipeline RAG assistant** — ingestion (PDF → chunks → embeddings → FAISS) and query (embedding → cosine similarity search → prompt construction → GPT-4o-mini); 131 tests with mocked external dependencies.

> **Designed and shipped a RAG Knowledge Assistant** with a clean service-layer architecture, single-file frontend, CORS-enabled FastAPI backend, multi-stage Dockerfile, and full deployment guides for Render, Railway, GitHub Pages, and Docker.
