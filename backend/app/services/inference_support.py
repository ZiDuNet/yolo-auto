"""Shared helpers for inference, benchmarking and calibration tools.

The module only imports core dependencies at import time. ``onnxruntime`` is
loaded lazily so a machine without it can still load the tool registry and use
dataset/model conversion tools.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PAD_VALUE = 114
_DEFAULT_IMGSZ = 640


def require_onnxruntime() -> Any:
    """Import onnxruntime or raise a user-facing install hint."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError(
            "未安装 onnxruntime，无法执行基准测试/模型对比。"
            "请执行 `pip install onnxruntime`；GPU 环境可使用 "
            "`pip install onnxruntime-gpu`。"
        ) from exc
    return ort


def safe_extract_zip(zip_path: Path, destination: Path) -> None:
    """Extract a ZIP while refusing entries that escape *destination*."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (root / member.filename).resolve()
            if target == root or not target.is_relative_to(root):
                continue
            archive.extract(member, destination)


def collect_image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in Path(directory).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and "__MACOSX" not in path.parts
    )


@dataclass(frozen=True)
class InputSpec:
    name: str
    layout: str
    channels: int
    height: int
    width: int

    @property
    def numpy_shape(self) -> list[int]:
        if self.layout == "nhwc":
            return [1, self.height, self.width, self.channels]
        return [1, self.channels, self.height, self.width]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layout": self.layout,
            "channels": self.channels,
            "height": self.height,
            "width": self.width,
            "shape": self.numpy_shape,
        }


def _dimension(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def resolve_input_spec(session: Any, imgsz: int = 0) -> InputSpec:
    """Read the first model input and resolve a concrete NCHW/NHWC shape."""
    meta = session.get_inputs()[0]
    shape = list(meta.shape or [])
    channels = 3
    height = 0
    width = 0
    layout = "nchw"

    if len(shape) >= 4:
        second = _dimension(shape[1])
        fourth = _dimension(shape[3])
        if second in (1, 3, 4) or fourth not in (1, 3, 4):
            layout = "nchw"
            channels = second or 3
            height = _dimension(shape[2]) or 0
            width = _dimension(shape[3]) or 0
        else:
            layout = "nhwc"
            height = _dimension(shape[1]) or 0
            width = _dimension(shape[2]) or 0
            channels = fourth or 3

    if channels not in (1, 3, 4):
        channels = 3
    if imgsz and imgsz > 0:
        height = width = int(imgsz)
    else:
        height = height or width or _DEFAULT_IMGSZ
        width = width or height
    return InputSpec(
        name=str(meta.name),
        layout=layout,
        channels=channels,
        height=max(1, height),
        width=max(1, width),
    )


def letterbox_image(
    image: Image.Image,
    width: int,
    height: int,
    *,
    pad_value: int = PAD_VALUE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resize an image with aspect ratio preserved and pad to width x height."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    original_width, original_height = image.size
    scale = min(width / max(1, original_width), height / max(1, original_height))
    new_width = max(1, int(round(original_width * scale)))
    new_height = max(1, int(round(original_height * scale)))
    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (pad_value, pad_value, pad_value))
    pad_x = (width - new_width) // 2
    pad_y = (height - new_height) // 2
    canvas.paste(resized, (pad_x, pad_y))
    info = {
        "originalWidth": original_width,
        "originalHeight": original_height,
        "width": width,
        "height": height,
        "newWidth": new_width,
        "newHeight": new_height,
        "scale": scale,
        "padX": pad_x,
        "padY": pad_y,
    }
    return np.asarray(canvas), info


def tensor_from_rgb(array: np.ndarray, spec: InputSpec) -> np.ndarray:
    """Convert an HWC uint8 RGB array to a float32 model tensor."""
    if spec.channels == 1:
        gray = np.asarray(Image.fromarray(array, mode="RGB").convert("L"))
        data = gray[:, :, None]
    elif spec.channels == 4:
        alpha = np.full((*array.shape[:2], 1), 255, dtype=np.uint8)
        data = np.concatenate([array, alpha], axis=2)
    else:
        data = array
    tensor = data.astype(np.float32) / 255.0
    if spec.layout == "nhwc":
        tensor = tensor[None, ...]
    else:
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor)


def preprocess_pil(image: Image.Image, spec: InputSpec) -> tuple[np.ndarray, dict[str, Any]]:
    rgb, info = letterbox_image(image, spec.width, spec.height)
    return tensor_from_rgb(rgb, spec), info


def preprocess_image(path: Path, spec: InputSpec) -> tuple[np.ndarray, dict[str, Any]]:
    with Image.open(path) as image:
        return preprocess_pil(image, spec)


def random_tensor(spec: InputSpec, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    rgb = rng.integers(0, 256, (spec.height, spec.width, 3), dtype=np.uint8)
    info = {
        "originalWidth": spec.width,
        "originalHeight": spec.height,
        "width": spec.width,
        "height": spec.height,
        "newWidth": spec.width,
        "newHeight": spec.height,
        "scale": 1.0,
        "padX": 0,
        "padY": 0,
    }
    return tensor_from_rgb(rgb, spec), info


def timing_stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(float(array.mean()), 4),
        "p50": round(float(np.percentile(array, 50)), 4),
        "p95": round(float(np.percentile(array, 95)), 4),
        "min": round(float(array.min()), 4),
        "max": round(float(array.max()), 4),
    }


def tensor_stats(outputs: list[np.ndarray], names: list[str] | None = None) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    for index, output in enumerate(outputs):
        array = np.asarray(output)
        flat = array.astype(np.float64, copy=False).reshape(-1)
        finite = flat[np.isfinite(flat)]
        item: dict[str, Any] = {
            "index": index,
            "name": names[index] if names and index < len(names) else f"output{index}",
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "size": int(array.size),
            "nanCount": int(flat.size - finite.size),
        }
        if finite.size:
            item.update(
                {
                    "mean": round(float(finite.mean()), 6),
                    "std": round(float(finite.std()), 6),
                    "min": round(float(finite.min()), 6),
                    "max": round(float(finite.max()), 6),
                }
            )
        else:
            item.update({"mean": None, "std": None, "min": None, "max": None})
        stats.append(item)
    return stats


def box_iou(left: list[float], right: list[float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def nms(detections: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        box = [detection["x1"], detection["y1"], detection["x2"], detection["y2"]]
        duplicate = False
        for other in kept:
            if other["classId"] != detection["classId"]:
                continue
            other_box = [other["x1"], other["y1"], other["x2"], other["y2"]]
            if box_iou(box, other_box) > threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(detection)
    return kept


def _layout_quality(array: np.ndarray, input_width: int, input_height: int) -> float:
    columns = array.shape[1]
    if columns < 5:
        return -1.0
    boxes = array[:, :4]
    end2end_six = columns == 6 and _is_end2end_six(array)
    if end2end_six:
        scores = array[:, 4]
        classes = array[:, 5]
    else:
        score_matrix = array[:, 4:]
        scores = score_matrix.max(axis=1)
        classes = score_matrix.argmax(axis=1)
    finite = np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
    if not finite.any():
        return -1.0
    score_ok = np.mean((scores[finite] >= 0.0) & (scores[finite] <= 1.5))
    width_ok = np.mean((boxes[finite, 2] > 0) & (boxes[finite, 3] > 0))
    inside = np.mean(
        (boxes[finite, 0] >= -input_width * 0.1)
        & (boxes[finite, 0] <= input_width * 1.1)
        & (boxes[finite, 1] >= -input_height * 0.1)
        & (boxes[finite, 1] <= input_height * 1.1)
    )
    nonzero = np.mean(np.any(boxes[finite] != 0, axis=1))
    if end2end_six:
        class_ok = np.mean(
            (classes[finite] >= 0)
            & (classes[finite] < 10000)
            & (np.abs(classes[finite] - np.round(classes[finite])) < 1e-3)
        )
    else:
        class_ok = 1.0
    return float(2.0 * score_ok + class_ok + width_ok + inside + 0.5 * nonzero)


def _is_end2end_six(array: np.ndarray) -> bool:
    """Distinguish (x1,y1,x2,y2,score,class) from (x,y,w,h,score0,score1)."""
    if array.shape[1] != 6 or array.shape[0] == 0:
        return False
    classes = array[:, 5]
    finite = np.isfinite(classes)
    if not finite.any():
        return False
    values = classes[finite]
    integer_ratio = np.mean(np.abs(values - np.round(values)) < 1e-3)
    in_range = np.mean((values >= 0) & (values < 10000))
    return bool(integer_ratio >= 0.9 and in_range >= 0.9)


def _prepare_detection_array(
    tensor: np.ndarray, input_width: int, input_height: int
) -> tuple[np.ndarray | None, str | None]:
    array = np.asarray(tensor)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or array.size == 0:
        return None, f"不支持的输出形状: {list(np.asarray(tensor).shape)}"
    if array.dtype.kind not in "fiu":
        return None, f"不支持的输出类型: {array.dtype}"
    array = array.astype(np.float32, copy=False)
    candidates = [array]
    if array.shape[0] != array.shape[1]:
        candidates.append(array.T)
    chosen = max(candidates, key=lambda item: _layout_quality(item, input_width, input_height))
    if chosen.shape[1] < 5:
        return None, f"无法识别的输出布局: {list(np.asarray(tensor).shape)}"
    return chosen, None


def _looks_like_xyxy(boxes: np.ndarray, input_width: int, input_height: int) -> bool:
    if boxes.size == 0:
        return True
    xyxy = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & (boxes[:, 0] >= 0)
        & (boxes[:, 1] >= 0)
        & (boxes[:, 2] <= input_width * 1.05)
        & (boxes[:, 3] <= input_height * 1.05)
    )
    xywh = (
        (boxes[:, 2] > 0)
        & (boxes[:, 3] > 0)
        & (boxes[:, 0] >= 0)
        & (boxes[:, 1] >= 0)
        & (boxes[:, 0] <= input_width * 1.05)
        & (boxes[:, 1] <= input_height * 1.05)
    )
    return float(xyxy.mean()) >= float(xywh.mean())


def decode_yolo_tensor(
    tensor: np.ndarray,
    *,
    input_width: int,
    input_height: int,
    original_width: int,
    original_height: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf: float = 0.25,
    iou: float = 0.45,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Decode a common YOLO detection tensor into original-image pixels.

    Supported layouts are ``(1,N,4+nc)``, ``(1,N,6)`` and ``(1,4+nc,N)``.
    The returned detections use ``classId`` (zero based) so two different
    models can be compared without class-name metadata.
    """
    array, error = _prepare_detection_array(tensor, input_width, input_height)
    if array is None:
        return [], False, error

    columns = array.shape[1]
    end2end_six = columns == 6 and _is_end2end_six(array)
    if end2end_six:
        boxes = array[:, :4].copy()
        scores = array[:, 4]
        class_ids = array[:, 5]
    elif columns == 5:
        boxes = array[:, :4].copy()
        scores = array[:, 4]
        class_ids = np.zeros(len(array), dtype=np.float32)
    else:
        boxes = array[:, :4].copy()
        score_matrix = array[:, 4:]
        class_ids = score_matrix.argmax(axis=1).astype(np.float32)
        scores = score_matrix[np.arange(score_matrix.shape[0]), class_ids.astype(int)]

    finite = np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
    boxes = boxes[finite]
    scores = scores[finite]
    class_ids = class_ids[finite]
    if boxes.size == 0:
        return [], True, None

    if float(np.abs(boxes).max()) <= 2.0:
        boxes[:, [0, 2]] *= float(input_width)
        boxes[:, [1, 3]] *= float(input_height)

    is_xywh = not end2end_six or not _looks_like_xyxy(boxes, input_width, input_height)
    if is_xywh:
        xywh = boxes.copy()
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

    keep = scores > conf
    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]
    if boxes.size == 0:
        return [], True, None

    boxes[:, 0] = np.clip(boxes[:, 0], 0, input_width)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, input_width)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, input_height)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, input_height)

    safe_scale = scale if scale > 0 else 1.0
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / safe_scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / safe_scale
    boxes[:, 0] = np.clip(boxes[:, 0], 0, original_width)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, original_width)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, original_height)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, original_height)

    detections: list[dict[str, Any]] = []
    for box, score, class_id in zip(boxes, scores, class_ids, strict=True):
        x1, y1, x2, y2 = (float(value) for value in box)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        detections.append(
            {
                "classId": int(round(float(class_id))),
                "score": round(float(score), 6),
                "x1": round(x1, 3),
                "y1": round(y1, 3),
                "x2": round(x2, 3),
                "y2": round(y2, 3),
            }
        )
    return nms(detections, iou), True, None


def decode_yolo_outputs(
    outputs: list[np.ndarray],
    *,
    input_width: int,
    input_height: int,
    original_width: int,
    original_height: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf: float = 0.25,
    iou: float = 0.45,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    if not outputs:
        return [], False, "模型没有输出"
    return decode_yolo_tensor(
        outputs[0],
        input_width=input_width,
        input_height=input_height,
        original_width=original_width,
        original_height=original_height,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf=conf,
        iou=iou,
    )
