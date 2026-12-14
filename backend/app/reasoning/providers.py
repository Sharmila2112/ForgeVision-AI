"""LLM provider abstraction.

The reasoning layer depends on the ``TextProvider`` protocol, not on a specific
model. Providers:

- ``TemplateProvider``: no model at all. Writes the report from the evidence with fixed wording.
  Always available; used when no LLM is configured or the LLM is unreachable.
- ``OllamaProvider``: optional local model served by Ollama (e.g. Qwen). Used only when reachable
  and when the configured model is installed. Any failure raises ``ProviderUnavailable``.

Nothing here requires a paid API or a network service.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx


class ProviderUnavailable(RuntimeError):
    """The provider cannot produce text right now. The caller must fall back to the template."""


class TextProvider(Protocol):
    name: str
    model_name: str | None

    def generate(self, system: str, user: str) -> str: ...


class TemplateProvider:
    name = "template"
    model_name = None

    def generate(self, system: str, user: str) -> str:  # pragma: no cover - the template is written by reports.py
        raise ProviderUnavailable("the template provider does not generate free text")


@dataclass
class OllamaProvider:
    base_url: str
    model: str
    timeout_seconds: float = 20.0
    transport: httpx.BaseTransport | None = None  # injected in tests

    name: str = "ollama"

    @property
    def model_name(self) -> str:
        return self.model

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds, transport=self.transport)

    def check_available(self) -> None:
        """Raise ProviderUnavailable unless the server answers and the configured model is installed."""
        try:
            with self._client() as client:
                response = client.get("/api/tags")
                response.raise_for_status()
                installed = {m.get("name", "") for m in response.json().get("models", [])}
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderUnavailable(f"Ollama is not reachable at {self.base_url}") from exc
        if self.model not in installed:
            raise ProviderUnavailable(f"Ollama is running but model '{self.model}' is not installed")

    def generate(self, system: str, user: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system,
            "prompt": user,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 600},
        }
        try:
            with self._client() as client:
                response = client.post("/api/generate", json=payload)
                response.raise_for_status()
                text = response.json().get("response", "")
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderUnavailable("Ollama request failed") from exc
        if not isinstance(text, str) or not text.strip():
            raise ProviderUnavailable("Ollama returned an empty response")
        return text.strip()


def build_provider(name: str, base_url: str, model: str, timeout_seconds: float) -> TextProvider:
    if name == "ollama":
        return OllamaProvider(base_url=base_url, model=model, timeout_seconds=timeout_seconds)
    return TemplateProvider()
