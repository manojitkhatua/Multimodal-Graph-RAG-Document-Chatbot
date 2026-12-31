"""Local Ollama adapters for multimodal generation (qwen3.5:4b) and embeddings."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx


def _encode_image_base64(image_path: Path) -> str:
    """Read an image file and return its base64-encoded UTF-8 string."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def _open_client(
    base_url: str,
    timeout_sec: float,
    transport: httpx.BaseTransport | None,
) -> httpx.Client:
    return httpx.Client(base_url=base_url, timeout=timeout_sec, transport=transport)


class OllamaMultimodalLLM:
    """Ollama /api/chat client supporting text, vision images, and JSON mode."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3.5:4b",
        *,
        num_ctx: int = 4096,
        timeout_sec: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.timeout_sec = timeout_sec
        self._transport = transport

    def generate(
        self,
        prompt: str,
        images: list[Path] | None = None,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
        think: bool = False,
    ) -> str:
        """Send a chat completion request to the local Ollama server."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_message["images"] = [_encode_image_base64(Path(p)) for p in images]
        messages.append(user_message)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"

        with _open_client(self.base_url, self.timeout_sec, self._transport) as client:
            response = client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise RuntimeError(f"Unexpected Ollama /api/chat response: {data}")
        return message["content"]

    def generate_stream(
        self,
        prompt: str,
        images: list[Path] | None = None,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        think: bool = False,
    ) -> Iterator[str]:
        """Stream text tokens from Ollama /api/chat as NDJSON chunks arrive."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_message["images"] = [_encode_image_base64(Path(p)) for p in images]
        messages.append(user_message)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        with _open_client(self.base_url, self.timeout_sec, self._transport) as client:
            with client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        yield str(chunk)

    def list_models(self) -> list[str]:
        """Return installed model names reported by Ollama /api/tags."""
        with _open_client(self.base_url, self.timeout_sec, self._transport) as client:
            response = client.get("/api/tags")
            response.raise_for_status()
            data = response.json()

        models = data.get("models", [])
        if not isinstance(models, list):
            raise RuntimeError(f"Unexpected Ollama /api/tags response: {data}")
        return [str(item["name"]) for item in models if isinstance(item, dict) and "name" in item]


class OllamaEmbeddingModel:
    """Ollama /api/embed client for local text embeddings (nomic-embed-text)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",
        *,
        timeout_sec: float = 120.0,
        batch_size: int = 128,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self.batch_size = batch_size
        self._transport = transport

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate dense float vectors for a list of texts using Ollama /api/embed."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        with _open_client(self.base_url, self.timeout_sec, self._transport) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = client.post(
                    "/api/embed",
                    json={"model": self.model, "input": batch},
                )
                response.raise_for_status()
                data = response.json()

                batch_vectors = data.get("embeddings")
                if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch):
                    raise RuntimeError(f"Unexpected Ollama /api/embed response: {data}")
                vectors.extend([[float(x) for x in vec] for vec in batch_vectors])

        return vectors
