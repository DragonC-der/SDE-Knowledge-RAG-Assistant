"""Deployment-readiness checks: things that break on Render/Docker but not locally."""
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def test_cors_preflight_allows_any_origin_by_default():
    from app.main import app
    r = TestClient(app).options(
        "/ask",
        headers={"Origin": "https://dragonc-der.github.io",
                 "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "content-type"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] in ("*", "https://dragonc-der.github.io")


def test_openai_is_pinned_exactly():
    """openai>=1.x resolves to 3.x on PyPI and breaks the client API."""
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"^openai==1\.", req, re.M)


def test_env_example_lists_required_keys_and_env_is_gitignored():
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    for k in ("LLM_PROVIDER", "GEMINI_API_KEY"):
        assert k in env
    assert re.search(r"^\.env$", (ROOT / ".gitignore").read_text(encoding="utf-8"), re.M)


def test_dockerfile_honours_PORT_env_for_paas():
    """Render/Heroku inject $PORT; a hard-coded port makes the deploy fail health checks."""
    assert "${PORT" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_dockerfile_upload_dir_matches_config():
    from app.config import settings
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    top = settings.upload_dir.split("/")[0]
    assert top in df


def test_frontend_has_localhost_fallback():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "http://localhost:8000" in html


def test_gemini_embeddings_batch_at_100():
    from app.rag import embeddings
    with patch.object(embeddings, "settings") as s, patch("google.genai.Client") as C:
        s.llm_provider = "gemini"; s.gemini_api_key = "k"; s.gemini_embedding_model = "m"
        client = C.return_value
        client.models.embed_content.side_effect = lambda model, contents: MagicMock(
            embeddings=[MagicMock(values=[0.1, 0.2]) for _ in contents])
        vecs = embeddings.EmbeddingModel().embed_texts(["t"] * 250)
    assert len(vecs) == 250
    sizes = [len(c.kwargs["contents"]) for c in client.models.embed_content.call_args_list]
    assert sizes == [100, 100, 50]


def test_render_blueprint_valid_and_has_no_secrets():
    y = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "runtime: docker" in y and "healthCheckPath: /health" in y
    assert re.search(r"key: GEMINI_API_KEY\s*\n\s*sync: false", y)
    assert not re.search(r"AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}", y)


def test_dockerfile_ships_frontend():
    assert "COPY frontend/" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_cors_allows_delete_for_reset():
    from app.main import app
    r = TestClient(app).options("/documents/reset", headers={
        "Origin": "https://x.example", "Access-Control-Request-Method": "DELETE"})
    assert r.status_code == 200


def test_frontend_api_base_is_same_origin_when_hosted():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "location.origin" in html and "/documents/reset" in html
