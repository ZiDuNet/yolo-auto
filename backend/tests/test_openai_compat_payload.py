from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from app.core.exceptions import InferenceError
from app.services import openai_compat
from app.services.provider_store import ProviderProfile


@pytest.fixture(autouse=True)
def _compat_settings(monkeypatch):
    monkeypatch.setattr(openai_compat.settings, "openai_compat_max_retries", 2)
    monkeypatch.setattr(openai_compat.settings, "openai_compat_timeout_seconds", 30.0)


def _profile() -> ProviderProfile:
    return ProviderProfile(
        provider="openai_compat",
        base_url="http://vlm.test/v1",
        api_key="test-key",
        model="test-model",
    )


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "image.jpg"
    Image.new("RGB", (20, 20), "white").save(path)
    return path


def _chat_response(text: str) -> dict:
    return {"choices": [{"message": {"content": text}}]}


def _parse(payload: dict | list) -> list[dict]:
    return openai_compat.parse_detection_payload(
        payload,
        categories=["cat"],
        sent_w=1000,
        sent_h=1000,
        original_w=1000,
        original_h=1000,
    )


def test_top_level_array_parses_into_boxes():
    payload = openai_compat._extract_json_payload(
        '[{"bbox_2d":[100,200,300,400],"label":"cat","confidence":0.9}]'
    )

    assert isinstance(payload, list)
    assert _parse(payload) == [
        {
            "class_name": "cat",
            "x1": 100,
            "y1": 200,
            "x2": 300,
            "y2": 400,
            "confidence": 0.9,
        }
    ]


@pytest.mark.parametrize(
    "text",
    [
        'Here is the result:\n```json\n{"boxes":[{"bbox":[100,200,300,400],"label":"cat"}]}\n```',
        '<json>[{"bbox_2d":[100,200,300,400],"label":"cat"}]</json>',
    ],
)
def test_wrapped_payload_parses(text):
    payload = openai_compat._extract_json_payload(text)

    assert _parse(payload)[0]["x1"] == 100


def test_prose_array_parses_via_slice_scan():
    payload = openai_compat._extract_json_payload(
        'Thinking: {"note":"ignore this"} Result: '
        '[{"bbox_2d":[100,200,300,400],"label":"cat"}] Done.'
    )

    assert isinstance(payload, list)
    assert _parse(payload)[0]["x2"] == 300


def test_empty_boxes_returns_no_objects_without_retry(tmp_path, monkeypatch):
    prompts: list[str] = []

    def fake_call(_profile, **kwargs):
        prompts.append(kwargs["prompt"])
        return _chat_response('{"boxes": []}'), "http://vlm.test/v1/chat/completions"

    monkeypatch.setattr(openai_compat, "_call_chat", fake_call)
    result = openai_compat.detect(_image(tmp_path), ["cat"], profile=_profile())

    assert result["boxes"] == []
    assert result["empty_reason"] == "no_objects"
    assert result["attempts"] == 1
    assert result["raw_text"] == '{"boxes": []}'
    assert len(prompts) == 1


def test_parse_failure_retries_with_strict_prompt(tmp_path, monkeypatch):
    prompts: list[str] = []
    responses = iter(
        [
            "not json",
            '[{"bbox_2d":[100,200,300,400],"label":"cat"}]',
        ]
    )

    def fake_call(_profile, **kwargs):
        prompts.append(kwargs["prompt"])
        return _chat_response(next(responses)), "http://vlm.test/v1/chat/completions"

    monkeypatch.setattr(openai_compat, "_call_chat", fake_call)
    result = openai_compat.detect(_image(tmp_path), ["cat"], profile=_profile())

    assert result["attempts"] == 2
    assert result["empty_reason"] is None
    assert result["boxes"][0]["x1"] == 2
    assert len(prompts) == 2
    assert prompts[1] == f"{openai_compat._STRICT_JSON_PREFIX}\n{prompts[0]}"


def test_two_parse_failures_raise_inference_error(tmp_path, monkeypatch):
    prompts: list[str] = []

    def fake_call(_profile, **kwargs):
        prompts.append(kwargs["prompt"])
        return _chat_response("still not json"), "http://vlm.test/v1/chat/completions"

    monkeypatch.setattr(openai_compat, "_call_chat", fake_call)
    with pytest.raises(InferenceError, match="valid JSON after retry"):
        openai_compat.detect(_image(tmp_path), ["cat"], profile=_profile())

    assert len(prompts) == 2


def test_transport_retries_500_then_succeeds(monkeypatch):
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_request(endpoint, **_kwargs):
        calls.append(endpoint)
        if len(calls) == 1:
            raise openai_compat.ProviderHTTPError(500, "temporary", endpoint)
        return {"choices": []}

    monkeypatch.setattr(openai_compat, "_request_json", fake_request)
    monkeypatch.setattr(openai_compat.time, "sleep", sleeps.append)

    payload, endpoint = openai_compat._call_chat(
        _profile(),
        image_b64="image",
        prompt="prompt",
        timeout=1.0,
    )

    assert payload == {"choices": []}
    assert endpoint == "http://vlm.test/v1/chat/completions"
    assert len(calls) == 2
    assert sleeps == [1.0]


def test_transport_auth_error_is_not_retried(monkeypatch):
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_request(endpoint, **_kwargs):
        calls.append(endpoint)
        raise openai_compat.ProviderHTTPError(401, "denied", endpoint)

    monkeypatch.setattr(openai_compat, "_request_json", fake_request)
    monkeypatch.setattr(openai_compat.time, "sleep", sleeps.append)

    with pytest.raises(InferenceError, match="authentication failed"):
        openai_compat._call_chat(
            _profile(),
            image_b64="image",
            prompt="prompt",
            timeout=1.0,
        )

    assert len(calls) == 1
    assert sleeps == []
