from fastapi.testclient import TestClient

from ecom_rag.api.main import create_app
from ecom_rag.config import Settings, get_settings


def test_health_endpoint() -> None:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "ecom-policy-rag"
    assert payload["embedding_model"] == "BAAI/bge-m3"
    assert payload["reranker_model"] == "BAAI/bge-reranker-v2-m3"
    assert payload["llm_provider"] == "anthropic"


def test_chat_ui_root_endpoint() -> None:
    app = create_app()
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "ecom-policy-rag" in response.text
