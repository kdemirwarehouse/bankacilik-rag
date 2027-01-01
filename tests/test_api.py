import tomllib
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from conftest import FakeGenerator
from fastapi.testclient import TestClient

from fraud_rag.api import create_app
from fraud_rag.config import Settings
from fraud_rag.pipeline import RagPipeline


@pytest.fixture
def client(settings: Settings, pipeline: RagPipeline) -> Iterator[TestClient]:
    app = create_app(settings, pipeline)
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        yield client


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["institutions"] == ["MASAK", "TBB"]


def test_ask(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "Oltalama dolandırıcılık yöntemi"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"][0]["number"] == 1
    assert body["citations"][0]["published"] == "2010-05-28"
    assert "28.05.2010" in body["notice"]


@pytest.mark.parametrize("question", ["", "  a ", "x" * 501, "\n\n\n\n"])
def test_question_length_is_checked(client: TestClient, question: str) -> None:
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_question_length"


def test_invalid_body_does_not_echo_values(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "Geçerli soru", "path": "C:/gizli"})
    assert response.status_code == 422
    assert "path" in response.json()["error"]["message"]
    assert "gizli" not in response.text


def test_ingest_reports_unchanged_documents(client: TestClient) -> None:
    assert client.post("/ingest").json()["unchanged"] == ["phishing", "accounts"]


def test_empty_index(settings: Settings, empty_pipeline: RagPipeline) -> None:
    client = TestClient(create_app(settings, empty_pipeline), base_url="http://127.0.0.1")
    assert client.get("/health").json()["status"] == "empty_index"
    assert client.post("/ask", json={"question": "Geçerli soru"}).status_code == 409


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (ConnectionError("refused"), 503, "model_unavailable"),
        (httpx.ReadTimeout("slow"), 503, "model_unavailable"),
        (RuntimeError("C:/secret/path"), 500, "internal_error"),
    ],
)
def test_failures_give_clean_errors(
    client: TestClient, generator: FakeGenerator, error: Exception, status: int, code: str
) -> None:
    generator.error = error
    response = client.post("/ask", json={"question": "Oltalama dolandırıcılık yöntemi"})
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "secret" not in response.text


def test_request_id_is_returned(client: TestClient) -> None:
    assert client.get("/health", headers={"X-Request-ID": "abc-1"}).headers["x-request-id"] == (
        "abc-1"
    )
    assert client.get("/health", headers={"X-Request-ID": "bad id!"}).headers["x-request-id"] != (
        "bad id!"
    )


def test_unknown_hosts_are_rejected(client: TestClient) -> None:
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_api_and_package_have_the_same_version(client: TestClient) -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert client.get("/openapi.json").json()["info"]["version"] == project["version"]
