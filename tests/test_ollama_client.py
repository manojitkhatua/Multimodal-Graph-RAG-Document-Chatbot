"""Unit tests for local Ollama LLM, vision, embedding clients, and llm_utils."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest

from chatbot.llm import OllamaEmbeddingModel, OllamaMultimodalLLM
from chatbot.llm_utils import client as llm_utils_client


def _make_transport(handler):
    return httpx.MockTransport(handler)


def test_ollama_text_generation_payload() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        captured.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"message": {"content": "hello back"}})

    llm = OllamaMultimodalLLM(
        model="qwen3.5:4b",
        num_ctx=4096,
        transport=_make_transport(handler),
    )
    out = llm.generate("hi", system_prompt="Be concise.", temperature=0.0, json_mode=False)

    assert out == "hello back"
    assert captured["model"] == "qwen3.5:4b"
    assert captured["stream"] is False
    assert captured["options"]["num_ctx"] == 4096
    assert captured["messages"][0]["role"] == "system"
    assert "format" not in captured


def test_ollama_vision_encodes_image_and_sets_json_mode(tmp_path: Path) -> None:
    img = tmp_path / "page.png"
    raw_bytes = b"\x89PNG\r\n\x1a\nfakedata"
    img.write_bytes(raw_bytes)
    expected_b64 = base64.b64encode(raw_bytes).decode("utf-8")

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"message": {"content": '```json\n{"ok": true}\n```'}})

    llm = OllamaMultimodalLLM(transport=_make_transport(handler))
    out = llm.generate("Extract entities", images=[img], json_mode=True)

    assert captured["format"] == "json"
    assert captured["think"] is False
    assert captured["messages"][0]["images"] == [expected_b64]
    assert llm_utils_client._strip_json_fence(out) == '{"ok": true}'


def test_ollama_missing_image_raises(tmp_path: Path) -> None:
    llm = OllamaMultimodalLLM()
    with pytest.raises(FileNotFoundError):
        llm.generate("describe", images=[tmp_path / "missing.png"])


def test_ollama_list_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen3.5:4b"}, {"name": "nomic-embed-text:latest"}]},
        )

    llm = OllamaMultimodalLLM(transport=_make_transport(handler))
    assert llm.list_models() == ["qwen3.5:4b", "nomic-embed-text:latest"]


def test_ollama_embeddings_batching() -> None:
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body["input"])
        return httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2] for _ in body["input"]]},
        )

    embedder = OllamaEmbeddingModel(
        model="nomic-embed-text",
        batch_size=2,
        transport=_make_transport(handler),
    )
    vectors = embedder.embed_texts(["a", "b", "c"])

    assert calls == [["a", "b"], ["c"]]
    assert len(vectors) == 3
    assert vectors[0] == [0.1, 0.2]
