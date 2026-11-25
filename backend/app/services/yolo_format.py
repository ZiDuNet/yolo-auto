"""Shared YOLO label format utilities — single source of truth."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .box_filter import apply_filter

if TYPE_CHECKING:
    from ..models.detection import Detection


def _get_filtered_boxes(detection: Detection) -> list[dict]:
    """Return boxes after applying saved filter settings, if any."""
    boxes = [
        {
            "x1": b.x1,
            "y1": b.y1,
            "x2": b.x2,
            "y2": b.y2,
            "class_name": b.class_name,
            "mask_polygon": getattr(b, "mask_polygon", None),
            "angle": getattr(b, "angle", None),
            "keypoints": getattr(b, "keypoints", None),
        }
        for b in detection.boxes
    ]
    return apply_filter(boxes, detection.filter_mode, detection.filter_nms_iou)


def detection_to_yolo(detection: Detection, class_map: dict[str, int]) -> str:
    """Convert a detection record to YOLO label string.

    Format: class_id x_center y_center width height  (all normalized 0–1)
    Applies saved filter settings if present.
    """
    img_w = detection.image_width or 1
    img_h = detection.image_height or 1
    boxes = _get_filtered_boxes(detection)
    lines: list[str] = []

    for box in boxes:
        class_id = class_map[box["class_name"]]
        x_center = ((box["x1"] + box["x2"]) / 2) / img_w
        y_center = ((box["y1"] + box["y2"]) / 2) / img_h
        bw = (box["x2"] - box["x1"]) / img_w
        bh = (box["y2"] - box["y1"]) / img_h
        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

    return "\n".join(lines)


def detection_to_yolo_seg(detection: Detection, class_map: dict[str, int]) -> str:
    """Convert to YOLO segmentation format.

    Format: class_id x1 y1 x2 y2 ... xn yn  (normalized 0–1 polygon points)
    Falls back to bbox if no mask_polygon.
    """
    img_w = detection.image_width or 1
    img_h = detection.image_height or 1
    boxes = _get_filtered_boxes(detection)
    lines: list[str] = []

    for box in boxes:
        class_id = class_map[box["class_name"]]
        poly = box.get("mask_polygon")
        if poly and len(poly) >= 3:
            pts = " ".join(f"{p[0] / img_w:.6f} {p[1] / img_h:.6f}" for p in poly)
            lines.append(f"{class_id} {pts}")
        else:
            x_center = ((box["x1"] + box["x2"]) / 2) / img_w
            y_center = ((box["y1"] + box["y2"]) / 2) / img_h
            bw = (box["x2"] - box["x1"]) / img_w
            bh = (box["y2"] - box["y1"]) / img_h
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

    return "\n".join(lines)


def obb_corners(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    angle: float | None,
) -> list[tuple[float, float]]:
    """Return the four corners of a rotated box, clockwise in image space.

    ``x1..y2`` is the unrotated extent; ``angle`` rotates the rectangle around
    its centre (degrees, positive = clockwise because the y axis points down).
    """
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half_w = max(0.0, (x2 - x1) / 2.0)
    half_h = max(0.0, (y2 - y1) / 2.0)
    theta = math.radians(float(angle or 0.0))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    local = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
    return [(cx + px * cos_t - py * sin_t, cy + px * sin_t + py * cos_t) for px, py in local]


def corners_to_obb(
    points: list[list[float]] | list[tuple[float, float]],
) -> dict[str, float]:
    """Convert four polygon corners to centre/size/angle form."""
    if len(points) != 4:
        raise ValueError("OBB requires exactly 4 points")
    (p0, p1, p2, p3) = [(float(p[0]), float(p[1])) for p in points]
    width = (math.dist(p0, p1) + math.dist(p3, p2)) / 2.0
    height = (math.dist(p1, p2) + math.dist(p0, p3)) / 2.0
    cx = sum(p[0] for p in (p0, p1, p2, p3)) / 4.0
    cy = sum(p[1] for p in (p0, p1, p2, p3)) / 4.0
    angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    angle = (angle + 180.0) % 360.0 - 180.0
    return {
        "x1": cx - width / 2.0,
        "y1": cy - height / 2.0,
        "x2": cx + width / 2.0,
        "y2": cy + height / 2.0,
        "angle": round(angle, 3),
    }


def detection_to_yolo_obb(detection: Detection, class_map: dict[str, int]) -> str:
    """Convert to YOLO OBB format.

    Format: class_id x1 y1 x2 y2 x3 y3 x4 y4 (normalized corners).
    """
    img_w = detection.image_width or 1
    img_h = detection.image_height or 1
    lines: list[str] = []
    for box in _get_filtered_boxes(detection):
        class_id = class_map[box["class_name"]]
        corners = obb_corners(box["x1"], box["y1"], box["x2"], box["y2"], box.get("angle"))
        pts = " ".join(f"{px / img_w:.6f} {py / img_h:.6f}" for px, py in corners)
        lines.append(f"{class_id} {pts}")
    return "\n".join(lines)


def detection_to_yolo_pose(detection: Detection, class_map: dict[str, int]) -> str:
    """Convert to YOLO pose format.

    Format: class_id cx cy w h (x y v) * k. Boxes without keypoints are skipped
    because Ultralytics cannot train them as pose instances.
    """
    img_w = detection.image_width or 1
    img_h = detection.image_height or 1
    lines: list[str] = []
    for box in _get_filtered_boxes(detection):
        keypoints = box.get("keypoints")
        if not keypoints:
            continue
        class_id = class_map[box["class_name"]]
        cx = ((box["x1"] + box["x2"]) / 2) / img_w
        cy = ((box["y1"] + box["y2"]) / 2) / img_h
        bw = (box["x2"] - box["x1"]) / img_w
        bh = (box["y2"] - box["y1"]) / img_h
        parts = [f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
        for point in keypoints:
            px = float(point[0]) / img_w
            py = float(point[1]) / img_h
            visibility = float(point[2]) if len(point) > 2 else 2.0
            parts.append(f"{px:.6f} {py:.6f} {int(visibility)}")
        lines.append(" ".join(parts))
    return "\n".join(lines)
