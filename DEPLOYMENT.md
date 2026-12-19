# Deploying to Render (free) — one URL for UI + API

The backend serves the frontend itself, so the deployed URL
(`https://<name>.onrender.com`) is the whole app and works from any device.
No CORS or API-URL changes are needed.

## Steps
1. Push this repo to GitHub. Make sure `.env` is **not** committed (it is in `.gitignore`).
2. Get a free key at https://aistudio.google.com/apikey.
3. Render dashboard → **New → Blueprint** → select the repo. It reads `render.yaml`.
4. When prompted, paste `GEMINI_API_KEY`. Click **Apply**.
5. Wait for the Docker build (a few minutes). Open `https://<name>.onrender.com`.
   `https://<name>.onrender.com/health` should return `{"status":"ok",...}`.

## Demo behaviour to expect (free tier)
- **Cold start:** after ~15 min idle the service sleeps; the first request takes ~30–60 s.
  The UI shows "waking server…" until it is back.
- **Data resets on restart:** the disk is ephemeral, so uploaded PDFs/index vanish when the
  service sleeps or redeploys. Re-upload before demoing. This is accepted for the demo;
  for persistence use Qdrant Cloud (next section).
- Single worker only (the FAISS index lives in memory).

## Optional: keep documents across restarts with Qdrant Cloud (free)
1. Sign up at https://cloud.qdrant.io, create a free cluster, copy its **URL** and create an **API key**.
2. Render → your service → **Environment**, add:
   - `VECTOR_STORE_PROVIDER` = `qdrant`
   - `QDRANT_URL` = `https://<cluster-id>.<region>.cloud.qdrant.io:6333`
   - `QDRANT_API_KEY` = your key
3. Save (Render redeploys). Uploaded documents now survive sleeps and redeploys.
   The "reset db" link deletes the Qdrant collection; it is recreated on the next upload.

Locally, the same three variables in `.env` switch your local run to Qdrant too.
Do not switch backends with data you care about: FAISS and Qdrant indexes are separate,
and changing the embedding model/provider requires a reset (vector sizes differ).

## Run the same container locally
    docker build -t rag-assistant .
    docker run -p 8000:8000 --env-file .env rag-assistant
    # open http://localhost:8000

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| Build fails on pip | check `requirements.txt` pins; keep `openai==1.109.1` |
| Upload 500 "Gemini embedding error: 404" | model name not available for your key; set `GEMINI_EMBEDDING_MODEL` |
| Ask 500 "404 NOT_FOUND models/..." | set `GEMINI_LLM_MODEL` to a model your key lists |
| 500 on every request after enabling Qdrant | wrong `QDRANT_URL`/key; check Render logs. Startup fails fast if `QDRANT_URL` is empty |
| Upload 500 "dimension mismatch" | you changed embedding provider/model; click "reset db" |
| UI says "waking server…" for >2 min | check Render logs; missing `GEMINI_API_KEY` is the usual cause |
