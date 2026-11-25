"""YOLO detection format parser."""

import ast
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

from .helpers import find_dirs, iter_image_files, read_image_size, save_image

logger = logging.getLogger(__name__)


def parse_yolo_zip(extract_dir: str) -> list[dict]:
    """Parse a YOLO dataset with top-level or per-split images/labels folders.

    Images without a matching label file are imported as empty detections so
    negative images are preserved for training and review.
    """
    extract = Path(extract_dir)
    class_names = _read_yolo_names(extract)

    items: list[dict] = []
    for img_path, label_file in iter_yolo_pairs(extract):
        w, h = read_image_size(str(img_path))
        if w == 0 or h == 0:
            logger.warning("Invalid image size for %s, skipping", img_path.name)
            continue

        boxes = []
        if label_file is not None:
            for line in label_file.read_text(errors="ignore").strip().splitlines():
                box = _parse_yolo_line(line, class_names, w, h)
                if box:
                    boxes.append(box)
        else:
            logger.info("No label file for %s, importing as an empty image", img_path.name)

        saved_path = save_image(str(img_path), img_path.name)
        items.append(
            {
                "image_path": saved_path,
                "image_name": img_path.name,
                "image_width": w,
                "image_height": h,
                "boxes": boxes,
            }
        )

    if not items:
        raise ValueError("No valid image-label pairs found in YOLO dataset")
    return items


def iter_yolo_pairs(extract: Path, *, label: str = "YOLO") -> Iterator[tuple[Path, Path | None]]:
    """Yield ``(image, label_or_none)`` across all split directories."""
    label_dirs = find_dirs(extract, "labels")
    image_dirs = find_dirs(extract, "images")
    if not label_dirs or not image_dirs:
        raise ValueError(f"{label} dataset must contain 'labels/' and 'images/' directories")

    labels_by_stem: dict[str, Path] = {}
    for labels_dir in label_dirs:
        for label_file in sorted(labels_dir.rglob("*.txt")):
            if "__MACOSX" in label_file.parts:
                continue
            key = label_file.stem.lower()
            if key in labels_by_stem:
                logger.warning("Duplicate label stem %s, using %s", key, labels_by_stem[key])
                continue
            labels_by_stem[key] = label_file

    # Keep the deepest image directory for each file so ``images`` and
    # ``images/train`` (both discovered by the recursive search) do not
    # overwrite the split-specific match.
    image_dirs_by_file: dict[Path, Path] = {}
    for images_dir in image_dirs:
        for image_file in iter_image_files(images_dir):
            resolved = image_file.resolve()
            existing = image_dirs_by_file.get(resolved)
            if existing is None or len(images_dir.parts) > len(existing.parts):
                image_dirs_by_file[resolved] = images_dir

    if not image_dirs_by_file:
        raise ValueError(
            f"{label} dataset must contain 'labels/' and at least one image in 'images/'"
        )

    labels_by_root = {labels_dir.parent.resolve(): labels_dir for labels_dir in label_dirs}
    matched_stems: set[str] = set()
    for img_path in sorted(image_dirs_by_file):
        image_dir = image_dirs_by_file[img_path]
        label_file = None
        labels_dir = labels_by_root.get(image_dir.parent.resolve())
        if labels_dir is not None:
            relative = img_path.relative_to(image_dir.resolve()).with_suffix(".txt")
            candidate = labels_dir / relative
            if candidate.is_file():
                label_file = candidate
        if label_file is None:
            label_file = labels_by_stem.get(img_path.stem.lower())

        stem = img_path.stem.lower()
        if label_file is not None:
            matched_stems.add(stem)
        yield img_path, label_file

    for stem, label_file in labels_by_stem.items():
        if stem not in matched_stems:
            logger.warning("No image found for label %s, skipping", label_file.name)


def _read_yolo_names(extract: Path) -> dict[int, str]:
    """Read class names from data.yaml, or derive from label files."""
    names: dict[int, str] = {}
    for yaml_path in _yaml_files(extract):
        try:
            content = yaml_path.read_text(errors="ignore")
            data = yaml.safe_load(content)
        except (OSError, yaml.YAMLError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        names = _coerce_names(data.get("names"))
        if names:
            return names

        # Fall back to the common inline/list syntaxes when PyYAML cannot
        # parse a hand-written data.yaml.
        for pattern in (r"names\s*:\s*(\[[^\]]*\])", r"names\s*:\s*(\{[^}]*\})"):
            match = re.search(pattern, content)
            if not match:
                continue
            names = _coerce_names(_literal(match.group(1)))
            if names:
                return names

    if not names:
        max_id = -1
        for labels_dir in find_dirs(extract, "labels"):
            for f in labels_dir.rglob("*.txt"):
                for line in f.read_text(errors="ignore").strip().splitlines():
                    try:
                        cid = int(line.split()[0])
                    except (ValueError, IndexError):
                        continue
                    max_id = max(max_id, cid)
        names = {i: f"class_{i}" for i in range(max_id + 1)}

    return names


def _yaml_files(extract: Path) -> list[Path]:
    files = [
        path
        for path in extract.rglob("*")
        if path.is_file()
        and path.suffix.lower() in (".yaml", ".yml")
        and "__MACOSX" not in path.parts
        and path.name.lower().startswith("data")
    ]
    return sorted(files, key=lambda item: (len(item.parts), str(item)))


def _literal(text: str) -> object:
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _coerce_names(value: object) -> dict[int, str]:
    """Normalise YOLO ``names`` values (list, dict, or inline string)."""
    if isinstance(value, str):
        value = _literal(value)
    if isinstance(value, dict):
        result: dict[int, str] = {}
        for key, name in value.items():
            try:
                index = int(key)
            except (TypeError, ValueError):
                continue
            if isinstance(name, (list, tuple)) and name:
                result[index] = str(name[0]).strip().strip("\"'")
            elif name is not None:
                result[index] = str(name).strip().strip("\"'")
        return result
    if isinstance(value, (list, tuple)):
        return {
            index: str(name).strip().strip("\"'")
            for index, name in enumerate(value)
            if name is not None
        }
    if isinstance(value, str):
        parts = [part.strip().strip("\"'") for part in value.split(",")]
        return {index: part for index, part in enumerate(parts) if part}
    return {}


def _parse_yolo_line(line: str, class_names: dict[int, str], img_w: int, img_h: int) -> dict | None:
    """Parse a single YOLO label line, returning a box dict or None."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        cid = int(parts[0])
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except (ValueError, IndexError):
        return None

    cx = max(0, min(1, cx))
    cy = max(0, min(1, cy))
    bw = max(0, min(1, bw))
    bh = max(0, min(1, bh))

    x1 = int((cx - bw / 2) * img_w)
    y1 = int((cy - bh / 2) * img_h)
    x2 = int((cx + bw / 2) * img_w)
    y2 = int((cy + bh / 2) * img_h)

    return {
        "class_name": class_names.get(cid, f"class_{cid}"),
        "x1": max(0, x1),
        "y1": max(0, y1),
        "x2": min(img_w, x2),
        "y2": min(img_h, y2),
        "confidence": None,
        "mask_polygon": None,
    }
