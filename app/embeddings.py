from __future__ import annotations

import json
import urllib.request
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from app.config import Settings


class Embedder(Protocol):
    model_name: str

    def encode(self, texts: Sequence[str], *, batch_size: int) -> np.ndarray: ...


class LocalBGEEmbedder:
    def __init__(self, settings: Settings) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local embeddings require the 'local-embeddings' dependencies. "
                "Run `uv sync --extra local-embeddings`."
            ) from exc

        requested = settings.embedding_device
        if requested == "auto":
            if torch.backends.mps.is_available():
                requested = "mps"
            elif torch.cuda.is_available():
                requested = "cuda"
            else:
                requested = "cpu"
        self.torch = torch
        self.device = requested
        self.model_name = settings.embedding_model
        self.max_length = settings.embedding_max_length
        kwargs = {"local_files_only": settings.hf_local_files_only}
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
        self.model = AutoModel.from_pretrained(self.model_name, **kwargs)
        self.model.eval().to(self.device)

    def encode(self, texts: Sequence[str], *, batch_size: int) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for offset in range(0, len(texts), batch_size):
            batch = list(texts[offset : offset + batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.inference_mode():
                output = self.model(**encoded)
                pooled = output.last_hidden_state[:, 0]
                pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.float().cpu().numpy())
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        return np.asarray(np.concatenate(vectors, axis=0), dtype=np.float32)


class HTTPEmbedder:
    def __init__(self, settings: Settings, *, openai_compatible: bool) -> None:
        base = settings.openai_base_url if openai_compatible else settings.embedding_url
        if not base:
            raise RuntimeError("EMBEDDING_URL is required for the http embedding backend.")
        self.url = base.rstrip("/") + "/embeddings"
        if not self.url.endswith("/v1/embeddings") and not openai_compatible:
            self.url = base.rstrip("/") + "/v1/embeddings"
        self.api_key = settings.openai_api_key if openai_compatible else None
        if openai_compatible and not self.api_key:
            raise RuntimeError("OPENAI_API_KEY or OPENROUTER_API_KEY is required.")
        self.model_name = settings.embedding_model
        self.timeout = settings.request_timeout

    def encode(self, texts: Sequence[str], *, batch_size: int) -> np.ndarray:
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), batch_size):
            batch = list(texts[offset : offset + batch_size])
            body = {"model": self.model_name, "input": batch, "normalize_embeddings": True}
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            request = urllib.request.Request(
                self.url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            rows = sorted(payload["data"], key=lambda row: int(row.get("index", 0)))
            vectors.extend(row["embedding"] for row in rows)
        array = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        return array / np.maximum(norms, 1e-12)


def create_embedder(settings: Settings) -> Embedder | None:
    backend = settings.embedding_backend
    if backend == "none":
        return None
    if backend == "local":
        return LocalBGEEmbedder(settings)
    if backend == "http":
        return HTTPEmbedder(settings, openai_compatible=False)
    if backend == "openai":
        return HTTPEmbedder(settings, openai_compatible=True)
    raise ValueError(f"Unsupported EMBEDDING_BACKEND: {backend}")

