"""LabelMe JSON format parser."""

import json
import logging
from pathlib import Path

from .helpers import find_image_by_name, read_image_size, save_image

logger = logging.getLogger(__name__)


def parse_labelme_zip(extract_dir: str) -> list[dict]:
    """Parse a LabelMe dataset (one JSON file per image)."""
    extract = Path(extract_dir)
    items: list[dict] = []

    for json_path in sorted(extract.rglob("*.json")):
        if "__MACOSX" in json_path.parts:
            continue
        try:
            data = json.loads(json_path.read_text())
        except (OSError, ValueError):
            logger.warning("Invalid LabelMe JSON: %s, skipping", json_path.name)
            continue
        if not isinstance(data, dict) or "shapes" not in data:
            continue

        image_name = data.get("imagePath") or data.get("image_path") or ""
        img_file = _resolve_image(json_path, str(image_name), extract)
        if img_file is None:
            logger.warning("LabelMe image not found: %s, skipping", image_name or json_path.name)
            continue

        width = _to_int(data.get("imageWidth") or data.get("image_width"))
        height = _to_int(data.get("imageHeight") or data.get("image_height"))
        if width <= 0 or height <= 0:
            width, height = read_image_size(str(img_file))
        if width <= 0 or height <= 0:
            logger.warning("Invalid image size for %s, skipping", img_file.name)
            continue

        boxes: list[dict] = []
        for shape in data.get("shapes") or []:
            box = _shape_to_box(shape)
            if box is not None:
                boxes.append(box)

        saved_path = save_image(str(img_file), img_file.name)
        items.append(
            {
                "image_path": saved_path,
                "image_name": img_file.name,
                "image_width": width,
                "image_height": height,
                "boxes": boxes,
            }
        )

    if not items:
        raise ValueError("No valid image-annotation pairs found in LabelMe dataset")
    return items


def _resolve_image(json_path: Path, image_path: str, extract: Path) -> Path | None:
    """Resolve ``imagePath`` relative to the JSON file, then fall back to search."""
    if image_path:
        raw = Path(image_path)
        candidates = [raw] if raw.is_absolute() else [json_path.parent / raw, extract / raw]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        found = find_image_by_name(extract, raw.name)
        if found is not None:
            return found

    # No (valid) imagePath: use the annotation file stem and common extensions.
    for suffix in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        candidate = json_path.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return find_image_by_name(extract, json_path.stem)


def _shape_to_box(shape: object) -> dict | None:
    if not isinstance(shape, dict):
        return None

    label = str(shape.get("label") or "object")
    shape_type = str(shape.get("shape_type") or "").lower()
    points = shape.get("points") or []
    if not isinstance(points, list):
        return None

    valid: list[list[float]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            valid.append([float(point[0]), float(point[1])])
        except (TypeError, ValueError):
            continue

    if shape_type == "rectangle" and len(valid) >= 2:
        xs = [p[0] for p in valid[:2]]
        ys = [p[1] for p in valid[:2]]
        return _box(label, min(xs), min(ys), max(xs), max(ys), None)

    if shape_type in ("polygon", "linestrip", "freehand", "") and len(valid) >= 3:
        xs = [p[0] for p in valid]
        ys = [p[1] for p in valid]
        return _box(label, min(xs), min(ys), max(xs), max(ys), valid)

    if len(valid) >= 3:
        xs = [p[0] for p in valid]
        ys = [p[1] for p in valid]
        return _box(label, min(xs), min(ys), max(xs), max(ys), valid)

    return None


def _box(
    class_name: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    mask_polygon: list[list[float]] | None,
) -> dict | None:
    if x2 <= x1 or y2 <= y1:
        return None
    return {
        "class_name": class_name,
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "confidence": None,
        "mask_polygon": mask_polygon if mask_polygon and len(mask_polygon) >= 3 else None,
    }


def _to_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
