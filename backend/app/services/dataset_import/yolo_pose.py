"""YOLO pose format parser."""

import logging
import re
from pathlib import Path

from .helpers import read_image_size, save_image
from .yolo import _read_yolo_names, iter_yolo_pairs

logger = logging.getLogger(__name__)


def parse_yolo_pose_zip(extract_dir: str) -> list[dict]:
    """Parse a YOLO pose dataset.

    Label line: ``class cx cy w h (x y v) * k`` with normalized coordinates.
    """
    extract = Path(extract_dir)
    class_names = _read_yolo_names(extract)
    kpt_shape = _read_kpt_shape(extract)

    items: list[dict] = []
    for img_path, label_file in iter_yolo_pairs(extract, label="YOLO Pose"):
        w, h = read_image_size(str(img_path))
        if w == 0 or h == 0:
            continue

        boxes = []
        if label_file is not None:
            for line in label_file.read_text(errors="ignore").strip().splitlines():
                box = _parse_yolo_pose_line(line, class_names, w, h, kpt_shape)
                if box:
                    boxes.append(box)

        items.append(
            {
                "image_path": save_image(str(img_path), img_path.name),
                "image_name": img_path.name,
                "image_width": w,
                "image_height": h,
                "boxes": boxes,
            }
        )

    if not items:
        raise ValueError("No valid image-label pairs found in YOLO Pose dataset")
    return items


def _parse_yolo_pose_line(
    line: str,
    class_names: dict[int, str],
    img_w: int,
    img_h: int,
    kpt_shape: int | None = None,
) -> dict | None:
    parts = line.strip().split()
    if len(parts) < 8:
        return None
    body = parts[1:]
    # Some exporters omit visibility, giving (x, y) pairs.
    if kpt_shape:
        channels = 3 if len(body) - 4 == kpt_shape * 3 else 2
    else:
        channels = 3 if (len(body) - 4) % 3 == 0 else 2
    if (len(body) - 4) % channels != 0:
        return None
    try:
        cid = int(parts[0])
        cx, cy, bw, bh = (float(value) for value in body[:4])
        raw = [float(value) for value in body[4:]]
    except ValueError:
        return None

    x1 = max(0, int(round((cx - bw / 2) * img_w)))
    y1 = max(0, int(round((cy - bh / 2) * img_h)))
    x2 = min(img_w, int(round((cx + bw / 2) * img_w)))
    y2 = min(img_h, int(round((cy + bh / 2) * img_h)))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None

    keypoints: list[list[float]] = []
    for index in range(0, len(raw), channels):
        px = max(0.0, min(float(img_w), raw[index] * img_w))
        py = max(0.0, min(float(img_h), raw[index + 1] * img_h))
        visibility = raw[index + 2] if channels == 3 else 2.0
        keypoints.append([round(px, 2), round(py, 2), int(visibility)])
    if not keypoints:
        return None

    return {
        "class_name": class_names.get(cid, f"class_{cid}"),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "confidence": None,
        "mask_polygon": None,
        "angle": None,
        "keypoints": keypoints,
    }


def _read_kpt_shape(extract: Path) -> int | None:
    for yaml_path in sorted(
        path for path in extract.rglob("*.y*ml") if path.is_file() and "__MACOSX" not in path.parts
    ):
        match = re.search(
            r"kpt_shape\s*:\s*\[\s*(\d+)\s*,",
            yaml_path.read_text(errors="ignore"),
        )
        if match:
            return int(match.group(1))
    return None
