"""Retry behaviour for the Jev OpenRouter transport."""

from __future__ import annotations

import io
import urllib.error

import pytest
from PIL import Image

from app.services import jev_service


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return b'{"ok": true}'


def _http_error(code: int, message: str = "boom") -> urllib.error.HTTPError:
    body = io.BytesIO(f'{{"error":{{"message":"{message}"}}}}'.encode())
    return urllib.error.HTTPError("http://example.test", code, message, {}, body)


def test_openrouter_retries_5xx(monkeypatch):
    calls: list[int] = []

    def fake_urlopen(request, timeout=0):
        calls.append(timeout)
        if len(calls) == 1:
            raise _http_error(500)
        return _Response()

    monkeypatch.setattr(jev_service.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(jev_service.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(jev_service.settings, "jev_max_retries", 2)

    transport = jev_service.OpenRouterTransport("key", "http://example.test")
    result = transport.ask(
        model="jev", questions={}, headers={}, image=Image.new("RGB", (4, 4), "white")
    )

    assert result == {"ok": True}
    assert len(calls) == 2


def test_openrouter_does_not_retry_400(monkeypatch):
    calls: list[int] = []

    def fake_urlopen(request, timeout=0):
        calls.append(timeout)
        raise _http_error(400, "bad request")

    monkeypatch.setattr(jev_service.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(jev_service.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(jev_service.settings, "jev_max_retries", 2)

    transport = jev_service.OpenRouterTransport("key", "http://example.test")
    with pytest.raises(jev_service.JevRequestError):
        transport.ask(
            model="jev", questions={}, headers={}, image=Image.new("RGB", (4, 4), "white")
        )
    assert len(calls) == 1
