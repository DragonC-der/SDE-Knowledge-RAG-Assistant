# =============================================================================
# Dockerfile — SDE Knowledge RAG Assistant
# =============================================================================
#
# Build:   docker build -t rag-assistant .
# Run:     docker run -p 8000:8000 --env-file .env rag-assistant
# Health:  curl http://localhost:8000/health
#
# Multi-stage build: separate dependency installation from runtime image.
# This keeps the final image smaller by not including build tools.
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: builder
# Install Python dependencies into a clean prefix we can copy wholesale.
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS builder

# Why these system packages?
#   build-essential — gcc, make; needed to compile Python extensions (numpy, faiss)
#   libmupdf-dev    — PyMuPDF (fitz) requires MuPDF C library headers at build time
#   libfreetype-dev — font rendering, required by MuPDF
#   libssl-dev      — OpenSSL, required by httpx/openai for TLS
#
# We install them in the builder stage only — the runtime image won't need
# compilation tools, just the shared libraries (.so files).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libfreetype-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Create a virtual environment in /opt/venv.
# Isolates our packages from the system Python — best practice in containers.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy requirements first — Docker layer cache means this layer is only
# rebuilt when requirements.txt changes, not on every code change.
COPY requirements.txt .

# Install all Python dependencies into the venv.
# --no-cache-dir: don't cache .whl files — reduces image size
# PyMuPDF installs its own bundled MuPDF binary in newer versions (>= 1.23),
# so the system libmupdf-dev is less critical than it used to be, but we
# keep build-essential for faiss-cpu which compiles from source.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


# -----------------------------------------------------------------------------
# Stage 2: runtime
# Copy only the venv and application code — no build tools.
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# Runtime-only system libraries (shared objects needed at execution time)
# libgomp1 — OpenMP, required by faiss-cpu for parallel search
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the populated venv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Security: don't run as root inside the container.
# If an attacker exploits the app, they get a low-privilege user, not root.
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /home/appuser/app

# Copy application source
COPY app/ ./app/
COPY frontend/ ./frontend/

# Create data and upload directories with correct ownership.
# The appuser needs write access to persist the FAISS index.
RUN mkdir -p data uploads && chown -R appuser:appuser /home/appuser/app

USER appuser

# Document the port — doesn't publish it, just metadata.
# The actual publishing happens at `docker run -p 8000:8000`.
EXPOSE 8000

# Health check: Docker will call this every 30s.
# If it fails 3 times, the container is marked unhealthy.
# --interval=30s: check every 30 seconds
# --timeout=5s:   fail if no response in 5 seconds
# --start-period=10s: give the app 10s to start before checks begin
# --retries=3:    mark unhealthy after 3 consecutive failures
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:' + __import__('os').environ.get('PORT','8000') + '/health')" \
    || exit 1

# Start the server.
# --host 0.0.0.0: listen on all interfaces (required in containers — 127.0.0.1 is not reachable from outside)
# --port 8000:    match EXPOSE above
# --workers 1:    single worker; FAISS index is in-memory and not shared across processes
#                 (multiple workers = each has its own separate index = chaos)
# --no-access-log: reduces log noise; remove this line if you want request logs
# Shell form so ${PORT} expands: Render/Heroku inject PORT; locally it defaults to 8000.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
