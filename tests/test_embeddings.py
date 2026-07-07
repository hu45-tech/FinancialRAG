import numpy as np

from src.indexing.embeddings import EmbeddingClient, EmbeddingConfig


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_http_embedding_client_batches_headers_and_normalizes(monkeypatch):
    calls = []

    def fake_post(endpoint, headers, json, timeout):
        calls.append(
            {
                "endpoint": endpoint,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        embeddings = [[3.0, 4.0] for _ in json["texts"]]
        return FakeResponse({"embeddings": embeddings})

    monkeypatch.setattr("src.indexing.embeddings.requests.post", fake_post)
    client = EmbeddingClient(
        EmbeddingConfig(
            provider="http",
            model="Qwen/Qwen3-Embedding-4B",
            endpoint="https://example.test/embed",
            api_key="secret",
            batch_size=2,
            normalize=True,
        )
    )

    embeddings = client.embed(["a", "b", "c"])

    assert [call["json"]["texts"] for call in calls] == [["a", "b"], ["c"]]
    assert all(call["headers"] == {"X-API-Key": "secret"} for call in calls)
    assert all(call["endpoint"] == "https://example.test/embed" for call in calls)
    assert np.allclose(embeddings, [[0.6, 0.8], [0.6, 0.8], [0.6, 0.8]])


def test_ollama_embedding_client_uses_ollama_embed_payload(monkeypatch):
    calls = []

    def fake_post(endpoint, headers, json, timeout):
        calls.append(
            {
                "endpoint": endpoint,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        embeddings = [[10.0, 0.0] for _ in json["input"]]
        return FakeResponse({"model": json["model"], "embeddings": embeddings})

    monkeypatch.setattr("src.indexing.embeddings.requests.post", fake_post)
    client = EmbeddingClient(
        EmbeddingConfig(
            provider="ollama",
            model="bge-m3",
            endpoint="http://127.0.0.1:11434/api/embed",
            batch_size=2,
            normalize=True,
        )
    )

    embeddings = client.embed(["a", "b", "c"])

    assert [call["json"]["input"] for call in calls] == [["a", "b"], ["c"]]
    assert all(call["json"]["model"] == "bge-m3" for call in calls)
    assert all(call["headers"] == {} for call in calls)
    assert all(call["endpoint"] == "http://127.0.0.1:11434/api/embed" for call in calls)
    assert np.allclose(embeddings, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])


def test_ollama_embedding_config_defaults(monkeypatch):
    monkeypatch.setattr("src.indexing.embeddings.load_dotenv", lambda: None)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.delenv("EMBEDDING_ENDPOINT", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_BATCH_SIZE", raising=False)

    config = EmbeddingConfig.from_env()

    assert config.provider == "ollama"
    assert config.model == "bge-m3"
    assert config.endpoint == "http://127.0.0.1:11434/api/embed"
    assert config.batch_size == 16


def test_embedding_client_rejects_empty_text():
    client = EmbeddingClient(
        EmbeddingConfig(
            provider="ollama",
            model="bge-m3",
            endpoint="http://127.0.0.1:11434/api/embed",
        )
    )

    try:
        client.embed("")
    except ValueError as err:
        assert "empty string" in str(err)
    else:
        raise AssertionError("Expected empty embedding text to raise ValueError")


def test_ollama_embedding_client_requires_endpoint():
    client = EmbeddingClient(
        EmbeddingConfig(
            provider="ollama",
            model="bge-m3",
            endpoint=None,
        )
    )

    try:
        client.embed("hello")
    except ValueError as err:
        assert "EMBEDDING_ENDPOINT" in str(err)
    else:
        raise AssertionError("Expected missing Ollama endpoint to raise ValueError")


def test_embedding_config_rejects_unknown_provider(monkeypatch):
    monkeypatch.setattr("src.indexing.embeddings.load_dotenv", lambda: None)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "unknown")

    try:
        EmbeddingConfig.from_env()
    except ValueError as err:
        assert "openai, http, custom_http, ollama" in str(err)
    else:
        raise AssertionError("Expected unknown embedding provider to raise ValueError")
