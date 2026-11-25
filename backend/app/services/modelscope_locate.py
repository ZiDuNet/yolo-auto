"""LocateAnything on ModelScope Studio (Gradio API) adapter.

The ModelScope Studio deployment exposes a Gradio function instead of an
OpenAI-compatible chat endpoint, so requests and responses need translating.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from ..core.config import settings
from ..core.exceptions import InferenceError
from .box_filter import iou

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://studio-nv-community-locateanything.api-inference.modelscope.net"
DEFAULT_MODEL = "locateanything-3b"
API_NAME = "/run_inference"

_clients: dict[tuple[str, str], Any] = {}
_lock = threading.Lock()


def _client(base_url: str, token: str) -> Any:
    try:
        from gradio_client import Client
    except ImportError as exc:  # pragma: no cover - depends on install
        raise InferenceError("缺少 gradio_client；请运行 pip install gradio_client") from exc
    if not token:
        raise InferenceError("ModelScope 访问令牌未配置（ms- 开头）")
    root = (base_url or DEFAULT_BASE_URL).rstrip("/")
    cache_key = (root, token)
    with _lock:
        client = _clients.get(cache_key)
        if client is None:
            client = Client(
                root,
                headers={"Authorization": f"Bearer {token}"},
                httpx_kwargs={"timeout": 300.0},
                download_files=False,
                verbose=False,
            )
            _clients[cache_key] = client
    return client


def probe(base_url: str, token: str, timeout: float = 20.0) -> dict[str, Any]:
    """Validate the ModelScope token against the Studio's /config endpoint."""
    root = (base_url or DEFAULT_BASE_URL).rstrip("/")
    url = f"{root}/config"
    if not token:
        raise ValueError("ModelScope 访问令牌是必填项")
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        body = exc.read()[:300].decode("utf-8", errors="replace")
        raise ValueError(f"魔搭令牌校验失败：{exc.code} {body}") from exc
    except Exception as exc:
        raise ValueError(f"无法连接魔搭创空间：{exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("魔搭返回的 /config 不是 JSON 对象")
    return {
        "endpoint": url,
        "message": "魔搭令牌有效，已连接 LocateAnything 创空间。",
    }


def _match_label(label: str, categories: list[str]) -> str | None:
    if not categories:
        return label or "object"
    normalized = str(label).strip().lower()
    for category in categories:
        if category.strip().lower() == normalized:
            return category
    for category in categories:
        candidate = category.strip().lower()
        if candidate and (candidate in normalized or normalized in candidate):
            return category
    return None


def _confidence(item: dict[str, Any]) -> float | None:
    for key in ("confidence", "score", "prob", "probability"):
        value = item.get(key)
        if isinstance(value, (int, float)):
            number = float(value)
            if 0.0 <= number <= 1.0:
                return number
            if 1.0 < number <= 100.0:
                return number / 100.0
    return None


def _boxes_from_meta(
    meta: dict[str, Any], categories: list[str], width: int, height: int
) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    unmatched: set[str] = set()
    for item in meta.get("detections") or []:
        if not isinstance(item, dict) or item.get("type") not in ("box", "bbox"):
            continue
        coords = item.get("coords") or []
        if len(coords) < 4:
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in coords[:4])
        except (TypeError, ValueError):
            continue
        left = max(0.0, min(x1, x2)) / 1000.0 * width
        right = min(1000.0, max(x1, x2)) / 1000.0 * width
        top = max(0.0, min(y1, y2)) / 1000.0 * height
        bottom = min(1000.0, max(y1, y2)) / 1000.0 * height
        if right - left < 1 or bottom - top < 1:
            continue
        label = str(item.get("label", "")).strip()
        class_name = _match_label(label, categories)
        if class_name is None:
            unmatched.add(label)
            continue
        boxes.append(
            {
                "class_name": class_name,
                "x1": int(round(left)),
                "y1": int(round(top)),
                "x2": int(round(right)),
                "y2": int(round(bottom)),
                "confidence": _confidence(item),
            }
        )
    if unmatched:
        logger.warning(
            "ModelScope returned labels outside the requested classes: %s",
            sorted(unmatched),
        )

    unique: list[dict[str, Any]] = []
    for box in sorted(boxes, key=lambda item: item["x2"] - item["x1"], reverse=True):
        if any(
            box["class_name"] == other["class_name"] and iou(box, other) >= 0.92 for other in unique
        ):
            continue
        unique.append(box)
    return unique


def detect(
    image_path: str | Path,
    categories: list[str],
    *,
    base_url: str = "",
    api_key: str = "",
    task_type: str = "Detection",
    model_mode: str = "hybrid",
) -> dict[str, Any]:
    """Run LocateAnything through the ModelScope Studio Gradio API."""
    try:
        from gradio_client import handle_file
    except ImportError as exc:  # pragma: no cover - depends on install
        raise InferenceError("缺少 gradio_client；请运行 pip install gradio_client") from exc

    client = _client(base_url, api_key)
    category = ",".join(category.strip() for category in categories if category.strip())
    if not category:
        category = "objects"
    max_retries = max(0, int(settings.modelscope_max_retries))
    for attempt in range(max_retries + 1):
        try:
            result = client.predict(
                "Image",
                handle_file(str(image_path)),
                None,
                task_type,
                category,
                model_mode,
                0.7,
                0.9,
                20,
                None,
                None,
                4,
                api_name=API_NAME,
            )
            break
        except Exception as exc:
            if attempt >= max_retries:
                raise InferenceError(f"魔搭 LocateAnything 请求失败：{exc}") from exc
            logger.warning(
                "ModelScope LocateAnything request failed (attempt %s/%s): %s",
                attempt + 1,
                max_retries + 1,
                exc,
            )
            time.sleep(min(8.0, 1.0 * 2**attempt))

    if isinstance(result, dict):
        result = result.get("data") or result.get("output") or result
    meta: Any = result[2] if isinstance(result, (list, tuple)) and len(result) >= 3 else result
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError as exc:
            raise InferenceError(f"魔搭返回无法解析：{exc}") from exc
    if not isinstance(meta, dict):
        raise InferenceError(f"魔搭返回格式异常：{str(meta)[:300]}")
    if not meta.get("success", True):
        raise InferenceError(f"魔搭推理失败：{meta.get('error')}")

    with Image.open(image_path) as source:
        width, height = source.size
    boxes = _boxes_from_meta(meta, categories, width, height)
    logger.info("ModelScope LocateAnything returned %s boxes (%s)", len(boxes), category)
    return {
        "boxes": boxes,
        "img_w": width,
        "img_h": height,
        "orig_w": width,
        "orig_h": height,
        "raw_text": json.dumps(meta, ensure_ascii=False)[:20000],
        "several_categories": [],
        "model_name": DEFAULT_MODEL,
        "provider": "modelscope",
        "used_sam3": False,
    }
