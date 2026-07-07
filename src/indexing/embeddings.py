import os
from dataclasses import dataclass
from typing import Iterable, List, Literal, Optional

import numpy as np
import requests
from dotenv import load_dotenv


EmbeddingProvider = Literal["openai", "http", "ollama"]


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: EmbeddingProvider = "openai"
    model: str = "text-embedding-3-large"
    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_key_header: str = "X-API-Key"
    batch_size: int = 1024
    normalize: bool = True

    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        load_dotenv()
        provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
        if provider in {"custom_http", "custom-http"}:
            provider = "http"
        if provider not in {"openai", "http", "ollama"}:
            raise ValueError(
                "EMBEDDING_PROVIDER must be one of: openai, http, custom_http, ollama"
            )

        default_model = {
            "openai": "text-embedding-3-large",
            "http": "Qwen/Qwen3-Embedding-4B",
            "ollama": "bge-m3",
        }[provider]
        default_endpoint = "http://127.0.0.1:11434/api/embed" if provider == "ollama" else None
        default_batch_size = "1024" if provider == "openai" else "16"
        normalize = os.getenv("EMBEDDING_NORMALIZE", "true").strip().lower()

        return cls(
            provider=provider,  # type: ignore[arg-type]
            model=os.getenv("EMBEDDING_MODEL", default_model),
            endpoint=os.getenv("EMBEDDING_ENDPOINT", default_endpoint),
            api_key=os.getenv("EMBEDDING_API_KEY"),
            api_key_header=os.getenv("EMBEDDING_API_KEY_HEADER", "X-API-Key"),
            batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", default_batch_size)),
            normalize=normalize not in {"0", "false", "no"},
        )


class EmbeddingClient:
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig.from_env()
        self._openai_client = None

    def embed(self, texts: str | List[str]) -> List[List[float]]:
        input_was_string = isinstance(texts, str)
        text_list = [texts] if input_was_string else list(texts)
        self._validate_texts(text_list)

        embeddings: list[list[float]] = []
        for batch in self._batches(text_list, self.config.batch_size):
            if self.config.provider == "openai":
                embeddings.extend(self._embed_openai(batch))
            elif self.config.provider == "ollama":
                embeddings.extend(self._embed_ollama(batch))
            else:
                embeddings.extend(self._embed_http(batch))

        if self.config.normalize:
            embeddings = self._normalize(embeddings)
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        return self.embed(query)[0]

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                timeout=None,
                max_retries=2,
            )
        response = self._openai_client.embeddings.create(
            input=texts,
            model=self.config.model,
        )
        return [item.embedding for item in response.data]

    def _embed_http(self, texts: List[str]) -> List[List[float]]:
        if not self.config.endpoint:
            raise ValueError("EMBEDDING_ENDPOINT is required when EMBEDDING_PROVIDER=http")

        headers = {}
        if self.config.api_key:
            headers[self.config.api_key_header] = self.config.api_key

        response = requests.post(
            self.config.endpoint,
            headers=headers,
            json={"texts": texts},
            timeout=600,
        )
        response.raise_for_status()
        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list):
            raise ValueError("Embedding endpoint response must contain an 'embeddings' list")
        if len(embeddings) != len(texts):
            raise ValueError(
                f"Embedding endpoint returned {len(embeddings)} embeddings for {len(texts)} texts"
            )
        return embeddings

    def _embed_ollama(self, texts: List[str]) -> List[List[float]]:
        if not self.config.endpoint:
            raise ValueError("EMBEDDING_ENDPOINT is required when EMBEDDING_PROVIDER=ollama")

        headers = {}
        if self.config.api_key:
            headers[self.config.api_key_header] = self.config.api_key

        response = requests.post(
            self.config.endpoint,
            headers=headers,
            json={"model": self.config.model, "input": texts},
            timeout=600,
        )
        response.raise_for_status()
        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list):
            raise ValueError("Ollama embedding response must contain an 'embeddings' list")
        if len(embeddings) != len(texts):
            raise ValueError(
                f"Ollama endpoint returned {len(embeddings)} embeddings for {len(texts)} texts"
            )
        return embeddings

    @staticmethod
    def _validate_texts(texts: List[str]) -> None:
        if not texts:
            raise ValueError("Input texts cannot be empty.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Input text cannot be an empty string.")

    @staticmethod
    def _batches(texts: List[str], batch_size: int) -> Iterable[List[str]]:
        if batch_size <= 0:
            raise ValueError("Embedding batch size must be greater than zero.")
        for start in range(0, len(texts), batch_size):
            yield texts[start : start + batch_size]

    @staticmethod
    def _normalize(embeddings: List[List[float]]) -> List[List[float]]:
        embeddings_array = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (embeddings_array / norms).tolist()
