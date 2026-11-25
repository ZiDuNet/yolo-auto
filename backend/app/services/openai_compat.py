"""OpenAI-compatible VLM adapter for visual grounding.

The adapter deliberately uses only the standard library plus Pillow so it works
with hosted gateways and local OpenAI-compatible servers without adding another
SDK dependency.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..core.config import settings
from ..core.exceptions import InferenceError
from .provider_store import ProviderProfile

logger = logging.getLogger(__name__)

MAX_IMAGE_SIDE = 1600
MAX_IMAGE_BYTES = 8 * 1024 * 1024
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_JSON_TAG_RE = re.compile(r"<json>\s*([\s\S]*?)</json>", re.IGNORECASE)
_DETECTION_KEYS = ("boxes", "objects", "detections", "predictions")
_STRICT_JSON_PREFIX = (
    "IMPORTANT: return ONLY valid JSON. No markdown fences, no explanations, no extra text."
)


class ProviderHTTPError(Exception):
    def __init__(self, status: int, message: str, endpoint: str = "") -> None:
        self.status = status
        self.message = message
        self.endpoint = endpoint
        super().__init__(message)


def normalize_base_url(raw: str) -> str:
    """Normalize a user-supplied base URL to the API root.

    Accepts a host root, a ``/v1`` root, or a full ``/chat/completions`` URL.
    Query strings and fragments are intentionally discarded.
    """
    value = (raw or "").strip()
    if not value:
        raise ValueError("Base URL is required")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL must be an http(s) URL")

    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path.rstrip("/"), "", ""))


def models_url_candidates(raw_base_url: str) -> list[str]:
    base = normalize_base_url(raw_base_url)
    if base.endswith("/v1"):
        return [f"{base}/models"]
    if urllib.parse.urlsplit(base).path:
        return [f"{base}/models", f"{base}/v1/models"]
    return [
        f"{base}/v1/models",
        f"{base}/compatible-mode/v1/models",
        f"{base}/api/v1/models",
    ]


def chat_url_candidates(raw_base_url: str) -> list[str]:
    base = normalize_base_url(raw_base_url)
    if base.endswith("/v1"):
        return [f"{base}/chat/completions"]
    if urllib.parse.urlsplit(base).path:
        return [f"{base}/chat/completions", f"{base}/v1/chat/completions"]
    return [
        f"{base}/v1/chat/completions",
        f"{base}/compatible-mode/v1/chat/completions",
        f"{base}/api/v1/chat/completions",
    ]


def _error_message(status: int, body: bytes, reason: str) -> str:
    try:
        payload = json.loads(body.decode("utf-8", errors="replace"))
    except Exception:
        payload = None

    message = ""
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or error.get("code") or "")
        elif error:
            message = str(error)
        if not message:
            message = str(payload.get("message") or payload.get("detail") or "")
    if not message:
        message = body.decode("utf-8", errors="replace").strip()[:500] or reason
    return f"{status}: {message}"


def _request_json(
    endpoint: str,
    *,
    api_key: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 20.0,
    method: str | None = None,
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {
        "Accept": "application/json",
        "User-Agent": "ChaoXiFoundry/1.0",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        endpoint,
        data=body,
        headers=headers,
        method=method or ("POST" if body is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise ProviderHTTPError(
            exc.code,
            _error_message(exc.code, exc.read(), str(exc.reason)),
            endpoint,
        ) from exc
    except Exception as exc:
        raise ProviderHTTPError(0, str(exc), endpoint) from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderHTTPError(
            0,
            f"Endpoint returned non-JSON content: {raw[:200]!r}",
            endpoint,
        ) from exc
    if not isinstance(parsed, dict):
        raise ProviderHTTPError(0, "Endpoint returned unexpected JSON", endpoint)
    return parsed


def _iter_model_entries(payload: Any):
    if isinstance(payload, list):
        yield from payload
        return
    if not isinstance(payload, dict):
        return

    for key in ("data", "models", "items"):
        value = payload.get(key)
        if isinstance(value, list):
            yield from value

    for key in ("output", "result", "response"):
        nested = payload.get(key)
        if isinstance(nested, list):
            yield from nested
        elif isinstance(nested, dict):
            for inner_key in ("models", "data", "items"):
                value = nested.get(inner_key)
                if isinstance(value, list):
                    yield from value


def _model_details(entry: Any) -> dict[str, Any] | None:
    if isinstance(entry, str):
        model_id = entry.strip()
        owned_by = ""
        modalities: list[str] = []
    elif isinstance(entry, dict):
        model_id = str(
            entry.get("id")
            or entry.get("model")
            or entry.get("name")
            or entry.get("model_name")
            or ""
        ).strip()
        owned_by = str(entry.get("owned_by") or entry.get("owner") or "").strip()
        modalities = _extract_modalities(entry)
    else:
        return None
    if not model_id or len(model_id) > 256:
        return None

    vision = _looks_vision_model(model_id, modalities)
    return {
        "id": model_id,
        "ownedBy": owned_by,
        "inputModalities": modalities,
        "vision": vision,
    }


def _extract_modalities(entry: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in (
        "input_modalities",
        "inputModalities",
        "modalities",
        "request_modality",
        "requestModality",
    ):
        value = entry.get(key)
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(str(item) for item in value)
    architecture = entry.get("architecture")
    if isinstance(architecture, dict):
        value = architecture.get("input_modalities")
        if isinstance(value, list):
            values.extend(str(item) for item in value)
    return sorted({value.lower() for value in values if value})


def _looks_vision_model(model_id: str, modalities: list[str]) -> bool:
    if any("image" in item or "vision" in item for item in modalities):
        return True
    name = model_id.lower()
    return any(
        token in name for token in ("-vl", "vl-", "vision", "omni", "llava", "internvl", "gpt-4o")
    )


def fetch_models(
    raw_base_url: str,
    *,
    api_key: str = "",
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Discover models and the API root that serves them."""
    candidates = models_url_candidates(raw_base_url)
    failures: list[str] = []
    empty_success: tuple[str, list[dict[str, Any]]] | None = None

    for endpoint in candidates:
        try:
            payload = _request_json(endpoint, api_key=api_key, timeout=timeout)
        except ProviderHTTPError as exc:
            failures.append(f"{endpoint}: {exc.message}")
            if exc.status in (401, 403):
                raise ValueError(f"认证失败：{exc.message}") from exc
            continue

        models: dict[str, dict[str, Any]] = {}
        for entry in _iter_model_entries(payload):
            details = _model_details(entry)
            if details:
                models[details["id"]] = details
        ordered = sorted(
            models.values(),
            key=lambda item: (not item["vision"], item["id"].lower()),
        )
        if ordered:
            return {
                "models": ordered,
                "endpoint": endpoint,
                "resolvedBaseUrl": endpoint[: -len("/models")],
            }
        empty_success = (endpoint, ordered)

    if empty_success:
        endpoint, ordered = empty_success
        return {
            "models": ordered,
            "endpoint": endpoint,
            "resolvedBaseUrl": endpoint[: -len("/models")],
        }

    detail = "；".join(failures[-3:]) if failures else "未发现 /models 端点"
    raise ValueError(f"无法拉取模型列表：{detail}")


def probe_endpoint(raw_base_url: str, *, api_key: str = "", timeout: float = 12.0) -> dict:
    base = normalize_base_url(raw_base_url)
    try:
        _request_json(base, api_key=api_key, timeout=timeout)
    except ProviderHTTPError as exc:
        if exc.status:
            return {
                "reachable": True,
                "statusCode": exc.status,
                "message": "服务可访问；该提供方不提供标准模型目录。",
            }
        raise ValueError(f"无法连接：{exc.message}") from exc
    return {
        "reachable": True,
        "statusCode": 200,
        "message": "服务可访问。",
    }


def _prepare_image(image_path: str | Path) -> tuple[bytes, int, int, int, int]:
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        original_w, original_h = image.size
        if max(image.size) > MAX_IMAGE_SIDE:
            ratio = MAX_IMAGE_SIDE / max(image.size)
            resized = image.resize(
                (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
                Image.Resampling.LANCZOS,
            )
            image.close()
            image = resized

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88, optimize=True)
        if buffer.tell() > MAX_IMAGE_BYTES:
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=72, optimize=True)
        sent_w, sent_h = image.size
        image.close()
        return buffer.getvalue(), original_w, original_h, sent_w, sent_h


def _build_prompt(
    categories: list[str],
    *,
    extra_state: Any = None,
    extra_instructions: str = "",
    category_instructions: dict[str, str] | None = None,
    prompt_template: str = "",
    labels_text: str | None = None,
) -> str:
    labels = labels_text or json.dumps(categories, ensure_ascii=False)
    template = (prompt_template or "").strip()
    if template:
        prompt = template.replace("{categories}", labels)
        extra = (extra_instructions or "").strip()
        if extra:
            if "{instructions}" in prompt:
                prompt = prompt.replace("{instructions}", extra)
            else:
                prompt += f"\nAdditional detection instructions: {extra}"
        if category_instructions:
            pairs = {
                key: value.strip()
                for key, value in category_instructions.items()
                if not categories or key in categories
            }
            pairs = {key: value for key, value in pairs.items() if value}
            if pairs:
                prompt += "\nCategory-specific guidance: " + json.dumps(pairs, ensure_ascii=False)
        if extra_state is not None:
            try:
                state_text = json.dumps(extra_state, ensure_ascii=False)
            except TypeError:
                state_text = str(extra_state)
            prompt += f"\nScene/context metadata: {state_text[:4000]}"
        return prompt

    lines = [
        "You are a precise visual grounding engine.",
        "Detect every visible instance of the requested categories in the image.",
    ]
    lines += [
        "Return JSON only, with this exact shape:",
        '{"boxes":[{"label":"category","bbox":[x1,y1,x2,y2],"confidence":0.95}]}',
        "bbox coordinates MUST be normalized integers from 0 to 1000 "
        "relative to image width and height.",
        "Use x1,y1 for the top-left corner and x2,y2 for the bottom-right corner.",
        f"Allowed labels: {labels}",
        "Use one of the allowed labels verbatim. Do not invent labels.",
        "Include all instances, including small, partially occluded, or overlapping objects.",
        'If nothing is present, return {"boxes":[]}.',
        "Do not output markdown, explanations, or any text outside the JSON object.",
    ]
    if extra_instructions.strip():
        lines.append(f"Additional detection instructions: {extra_instructions.strip()}")
    if category_instructions:
        pairs = {
            key: value.strip()
            for key, value in category_instructions.items()
            if key in categories and value.strip()
        }
        if pairs:
            lines.append("Category-specific guidance: " + json.dumps(pairs, ensure_ascii=False))
    if extra_state is not None:
        try:
            state_text = json.dumps(extra_state, ensure_ascii=False)
        except TypeError:
            state_text = str(extra_state)
        lines.append(f"Scene/context metadata: {state_text[:4000]}")
    return "\n".join(lines)


def default_prompt_template() -> str:
    """Built-in prompt with an editable ``{categories}`` placeholder."""
    return _build_prompt([], labels_text="{categories}")


def _message_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise InferenceError("VLM response did not contain choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise InferenceError("VLM response did not contain a message")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    raise InferenceError("VLM response content was empty")


def _is_detection_payload(payload: Any) -> bool:
    if isinstance(payload, dict):
        return any(key in payload for key in _DETECTION_KEYS)
    if isinstance(payload, list):
        return not payload or all(isinstance(item, dict) for item in payload)
    return False


def _parse_json_value(text: str) -> dict[str, Any] | list[Any] | None:
    try:
        value = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(value, (dict, list)):
        return value
    return None


def _preferred_json_payload(
    values: list[dict[str, Any] | list[Any]],
) -> dict[str, Any] | list[Any] | None:
    for value in values:
        if isinstance(value, dict) and _is_detection_payload(value):
            return value
    for value in values:
        if isinstance(value, list) and _is_detection_payload(value):
            return value
    return values[0] if values else None


def _scan_json_payload(text: str) -> dict[str, Any] | list[Any] | None:
    decoder = json.JSONDecoder()
    starts = sorted({match.start() for match in re.finditer(r"[\[{]", text)})
    for start in starts:
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if _is_detection_payload(value):
            return value
    return None


def _extract_json_payload(text: str) -> dict[str, Any] | list[Any]:
    """Extract a JSON payload from direct, fenced, tagged, or prose output."""
    stripped = text.strip()
    direct = _parse_json_value(stripped)
    if direct is not None:
        return direct

    fenced = [
        parsed
        for match in _JSON_FENCE_RE.finditer(stripped)
        if (parsed := _parse_json_value(match.group(1))) is not None
    ]
    preferred = _preferred_json_payload(fenced)
    if preferred is not None:
        return preferred

    tagged = [
        parsed
        for match in _JSON_TAG_RE.finditer(stripped)
        if (parsed := _parse_json_value(match.group(1))) is not None
    ]
    preferred = _preferred_json_payload(tagged)
    if preferred is not None:
        return preferred

    scanned = _scan_json_payload(stripped)
    if scanned is not None:
        return scanned
    raise InferenceError("VLM did not return valid JSON")


def _bbox_values(item: dict[str, Any]) -> list[list[Any]]:
    """Return every bbox variant on an object.

    Some VLMs put multiple instances in one object using keys like ``bbox``,
    ``bbox_2d``, ``bbox_3d`` and ``bbox_4d``. Treat each as a separate box.
    """
    values: list[list[Any]] = []
    keys = [
        key
        for key in item
        if key in ("box", "coordinates", "xyxy") or re.fullmatch(r"bbox(?:_\d+d)?", key)
    ]
    for key in keys:
        value = item.get(key)
        candidate: list[Any] | None = None
        if isinstance(value, list) and len(value) >= 4:
            candidate = value[:4]
        elif isinstance(value, dict):
            if all(name in value for name in ("x1", "y1", "x2", "y2")):
                candidate = [value["x1"], value["y1"], value["x2"], value["y2"]]
            elif all(name in value for name in ("left", "top", "right", "bottom")):
                candidate = [
                    value["left"],
                    value["top"],
                    value["right"],
                    value["bottom"],
                ]
            elif all(name in value for name in ("x", "y", "w", "h")):
                x, y, w, h = value["x"], value["y"], value["w"], value["h"]
                candidate = [x, y, float(x) + float(w), float(y) + float(h)]
        if candidate is not None and candidate not in values:
            values.append(candidate)
    return values


def _label_value(item: dict[str, Any]) -> str:
    for key in ("label", "class_name", "className", "class", "category", "name"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _confidence_value(item: dict[str, Any]) -> float | None:
    value = item.get("confidence", item.get("score"))
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if score > 1.0 and score <= 100.0:
        score /= 100.0
    return max(0.0, min(1.0, score))


def _match_category(label: str, categories: list[str]) -> str:
    if not categories:
        return label or "object"
    normalized = label.strip().lower()
    for category in categories:
        if category.strip().lower() == normalized:
            return category
    for category in categories:
        candidate = category.strip().lower()
        if candidate and (candidate in normalized or normalized in candidate):
            return category
    return categories[0]


def _to_pixels(
    values: list[Any],
    *,
    sent_w: int,
    sent_h: int,
    original_w: int,
    original_h: int,
) -> tuple[int, int, int, int] | None:
    try:
        x1, y1, x2, y2 = (float(value) for value in values)
    except (TypeError, ValueError):
        return None

    peak = max(abs(x1), abs(y1), abs(x2), abs(y2))
    if peak <= 1.5:
        x1, x2 = x1 * sent_w, x2 * sent_w
        y1, y2 = y1 * sent_h, y2 * sent_h
    elif peak <= 1000.0:
        x1, x2 = x1 / 1000.0 * sent_w, x2 / 1000.0 * sent_w
        y1, y2 = y1 / 1000.0 * sent_h, y2 / 1000.0 * sent_h

    scale_x = original_w / sent_w if sent_w else 1.0
    scale_y = original_h / sent_h if sent_h else 1.0
    x1, x2 = sorted((x1 * scale_x, x2 * scale_x))
    y1, y2 = sorted((y1 * scale_y, y2 * scale_y))
    x1 = max(0, min(original_w, round(x1)))
    x2 = max(0, min(original_w, round(x2)))
    y1 = max(0, min(original_h, round(y1)))
    y2 = max(0, min(original_h, round(y2)))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return x1, y1, x2, y2


def parse_detection_payload(
    payload: dict[str, Any] | list[Any],
    *,
    categories: list[str],
    sent_w: int,
    sent_h: int,
    original_w: int,
    original_h: int,
) -> list[dict[str, Any]]:
    raw_boxes: list[Any] | None
    if isinstance(payload, list):
        raw_boxes = payload
    else:
        raw_boxes = None
        for key in _DETECTION_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                raw_boxes = value
                break
    if raw_boxes is None:
        return []

    boxes: list[dict[str, Any]] = []
    for item in raw_boxes:
        if not isinstance(item, dict):
            continue
        label = _match_category(_label_value(item), categories)
        for values in _bbox_values(item):
            pixels = _to_pixels(
                values,
                sent_w=sent_w,
                sent_h=sent_h,
                original_w=original_w,
                original_h=original_h,
            )
            if pixels is None:
                continue
            boxes.append(
                {
                    "class_name": label,
                    "x1": pixels[0],
                    "y1": pixels[1],
                    "x2": pixels[2],
                    "y2": pixels[3],
                    "confidence": _confidence_value(item),
                }
            )

    # Jev's tiling deduper intentionally merges overlapping same-class
    # fragments. A general VLM already sees the whole image, so that behavior
    # would incorrectly collapse adjacent/overlapping people. Only remove
    # near-identical duplicates here.
    from .box_filter import iou

    unique: list[dict[str, Any]] = []
    for box in sorted(boxes, key=lambda item: item["x2"] - item["x1"], reverse=True):
        if any(
            box["class_name"] == other["class_name"] and iou(box, other) >= 0.92 for other in unique
        ):
            continue
        unique.append(box)
    return unique


def _parse_detection_text(
    text: str,
    *,
    categories: list[str],
    sent_w: int,
    sent_h: int,
    original_w: int,
    original_h: int,
) -> list[dict[str, Any]] | None:
    try:
        payload = _extract_json_payload(text)
    except InferenceError:
        return None
    if not _is_detection_payload(payload):
        return None
    return parse_detection_payload(
        payload,
        categories=categories,
        sent_w=sent_w,
        sent_h=sent_h,
        original_w=original_w,
        original_h=original_h,
    )


def _request_json_with_retries(
    endpoint: str,
    *,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    max_retries = max(0, int(settings.openai_compat_max_retries))
    attempt = 0
    while True:
        try:
            return _request_json(
                endpoint,
                api_key=api_key,
                payload=payload,
                timeout=timeout,
            )
        except ProviderHTTPError as exc:
            retryable = exc.status == 0 or exc.status == 429 or exc.status >= 500
            if not retryable or attempt >= max_retries:
                raise
            time.sleep(min(8.0, 1.0 * 2**attempt))
            attempt += 1


def _call_chat(
    profile: ProviderProfile,
    *,
    image_b64: str,
    prompt: str,
    timeout: float,
    disable_thinking: bool | None = None,
) -> tuple[dict[str, Any], str]:
    content = [
        {"type": "text", "text": prompt},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
        },
    ]
    base_payload = {
        "model": profile.model,
        "messages": [
            {
                "role": "system",
                "content": "Return only a valid JSON object. No markdown or prose.",
            },
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": 2048,
    }
    thinking_off: list[dict[str, Any]] = []
    thinking_disabled = (
        settings.openai_compat_disable_thinking if disable_thinking is None else disable_thinking
    )
    if thinking_disabled:
        # vLLM-style gateways unwrap the nested form, while DashScope accepts
        # the top-level flag. Both are tried before falling back to defaults.
        thinking_off = [
            {"extra_body": {"enable_thinking": False}},
            {"enable_thinking": False},
        ]
    json_format = {"response_format": {"type": "json_object"}}
    payloads = (
        [{**base_payload, **json_format, **extra} for extra in thinking_off]
        + [{**base_payload, **extra} for extra in thinking_off]
        + [
            {**base_payload, **json_format},
            base_payload,
        ]
    )
    failures: list[str] = []

    for endpoint in chat_url_candidates(profile.base_url):
        for payload in payloads:
            try:
                return (
                    _request_json_with_retries(
                        endpoint,
                        api_key=profile.api_key,
                        payload=payload,
                        timeout=timeout,
                    ),
                    endpoint,
                )
            except ProviderHTTPError as exc:
                failures.append(f"{endpoint}: {exc.message}")
                if exc.status in (401, 403):
                    raise InferenceError(f"VLM authentication failed: {exc.message}") from exc
                if exc.status in (404, 405):
                    break
                if exc.status in (400, 422):
                    continue
                raise InferenceError(f"VLM request failed: {exc.message}") from exc

    detail = failures[-1] if failures else "no compatible chat endpoint"
    raise InferenceError(f"VLM request failed: {detail}")


def detect(
    image_path: str | Path,
    categories: list[str],
    *,
    profile: ProviderProfile,
    disable_thinking: bool = True,
    extra_state: Any = None,
    extra_instructions: str = "",
    category_instructions: dict[str, str] | None = None,
    prompt_template: str = "",
) -> dict[str, Any]:
    if not categories:
        raise InferenceError("At least one category is required")
    if not profile.base_url:
        raise InferenceError("VLM base URL is not configured")
    if not profile.model:
        raise InferenceError("VLM model is not configured")

    image_bytes, original_w, original_h, sent_w, sent_h = _prepare_image(image_path)
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    prompt = _build_prompt(
        categories,
        extra_state=extra_state,
        extra_instructions=extra_instructions,
        category_instructions=category_instructions,
        prompt_template=prompt_template,
    )
    timeout = max(30.0, settings.openai_compat_timeout_seconds)
    response, endpoint = _call_chat(
        profile,
        image_b64=image_b64,
        prompt=prompt,
        timeout=timeout,
        disable_thinking=disable_thinking,
    )
    text = _message_content(response)
    attempts = 1
    boxes = _parse_detection_text(
        text,
        categories=categories,
        sent_w=sent_w,
        sent_h=sent_h,
        original_w=original_w,
        original_h=original_h,
    )
    if boxes is None:
        strict_prompt = f"{_STRICT_JSON_PREFIX}\n{prompt}"
        response, endpoint = _call_chat(
            profile,
            image_b64=image_b64,
            prompt=strict_prompt,
            timeout=timeout,
            disable_thinking=disable_thinking,
        )
        text = _message_content(response)
        attempts = 2
        boxes = _parse_detection_text(
            text,
            categories=categories,
            sent_w=sent_w,
            sent_h=sent_h,
            original_w=original_w,
            original_h=original_h,
        )
        if boxes is None:
            raise InferenceError("VLM did not return valid JSON after retry: " + text[:500])

    if not boxes:
        logger.info("VLM returned no boxes from %s", endpoint)
    return {
        "raw_text": text[:20000],
        "boxes": boxes,
        "empty_reason": "no_objects" if not boxes else None,
        "attempts": attempts,
        "several_categories": [],
        "img_w": original_w,
        "img_h": original_h,
        "orig_w": original_w,
        "orig_h": original_h,
        "model_name": profile.model,
        "provider": "openai_compat",
    }
