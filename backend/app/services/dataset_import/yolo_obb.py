"""YOLO OBB (oriented bounding box) format parser."""

import logging
from pathlib import Path

from ..yolo_format import corners_to_obb
from .helpers import read_image_size, save_image
from .yolo import _read_yolo_names, iter_yolo_pairs

logger = logging.getLogger(__name__)


def parse_yolo_obb_zip(extract_dir: str) -> list[dict]:
    """Parse a YOLO OBB dataset: ``class x1 y1 ... x4 y4`` (normalized)."""
    extract = Path(extract_dir)
    class_names = _read_yolo_names(extract)

    items: list[dict] = []
    for img_path, label_file in iter_yolo_pairs(extract, label="YOLO OBB"):
        w, h = read_image_size(str(img_path))
        if w == 0 or h == 0:
            continue

        boxes = []
        if label_file is not None:
            for line in label_file.read_text(errors="ignore").strip().splitlines():
                box = _parse_yolo_obb_line(line, class_names, w, h)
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
        raise ValueError("No valid image-label pairs found in YOLO OBB dataset")
    return items


def _parse_yolo_obb_line(
    line: str, class_names: dict[int, str], img_w: int, img_h: int
) -> dict | None:
    parts = line.strip().split()
    if len(parts) != 9:
        return None
    try:
        cid = int(parts[0])
        values = [float(value) for value in parts[1:]]
    except ValueError:
        return None

    points = [
        [
            max(0.0, min(float(img_w), values[index] * img_w)),
            max(0.0, min(float(img_h), values[index + 1] * img_h)),
        ]
        for index in range(0, 8, 2)
    ]
    try:
        obb = corners_to_obb(points)
    except ValueError:
        return None

    x1 = max(0, int(round(obb["x1"])))
    y1 = max(0, int(round(obb["y1"])))
    x2 = min(img_w, int(round(obb["x2"])))
    y2 = min(img_h, int(round(obb["y2"])))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None

    return {
        "class_name": class_names.get(cid, f"class_{cid}"),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "confidence": None,
        "mask_polygon": None,
        "angle": obb["angle"],
        "keypoints": None,
    }
