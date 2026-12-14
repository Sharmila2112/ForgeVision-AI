"""Provider abstraction: Ollama over HTTP with an injected transport, and graceful unavailability."""

import json

import httpx
import pytest

from app.reasoning.providers import OllamaProvider, ProviderUnavailable, TemplateProvider, build_provider

MODEL = "qwen3.5:0.8b"


def _provider(handler) -> OllamaProvider:
    return OllamaProvider(
        base_url="http://ollama.test", model=MODEL, timeout_seconds=2.0, transport=httpx.MockTransport(handler)
    )


def _tags(models: list[str]):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": name} for name in models]})

    return handler


def test_server_not_running_is_unavailable():
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderUnavailable):
        _provider(handler).check_available()


def test_missing_model_is_unavailable():
    with pytest.raises(ProviderUnavailable, match="not installed"):
        _provider(_tags(["llama3:8b"])).check_available()


def test_installed_model_is_available():
    _provider(_tags([MODEL])).check_available()


def test_generate_returns_stripped_text_and_sends_options():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={"response": "  Report text.  "})
        return _tags([MODEL])(request)

    provider = _provider(handler)
    assert provider.generate("sys", "user") == "Report text."
    assert seen["body"]["stream"] is False
    assert seen["body"]["model"] == MODEL
    assert seen["body"]["options"]["temperature"] <= 0.2


def test_http_error_from_generate_is_unavailable():
    def handler(request):
        if request.url.path == "/api/generate":
            return httpx.Response(500, json={"error": "out of memory"})
        return _tags([MODEL])(request)

    with pytest.raises(ProviderUnavailable):
        _provider(handler).generate("sys", "user")


def test_empty_generation_is_unavailable():
    def handler(request):
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "   "})
        return _tags([MODEL])(request)

    with pytest.raises(ProviderUnavailable):
        _provider(handler).generate("sys", "user")


def test_build_provider_selects_implementation():
    assert isinstance(build_provider("template", "http://x", MODEL, 1.0), TemplateProvider)
    assert isinstance(build_provider("ollama", "http://x", MODEL, 1.0), OllamaProvider)
