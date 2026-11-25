"""Frame-level YOLO inference and annotation drawing.

Shared by MJPEG streaming and SSE video prediction endpoints.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from .trainer import predict_trained_model
from .yolo_format import obb_corners

_COCO_SKELETON = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


def draw_frame(
    model_path: str,
    jpg: bytes,
    device: str,
    conf: float,
    iou: float,
    frame_num: int,
    fps: float,
) -> bytes | None:
    """Run YOLO, draw boxes on frame, return annotated JPEG bytes."""
    try:
        img = Image.open(io.BytesIO(jpg))
        r = predict_trained_model(model_path, img, device=device, conf=conf, iou=iou)

        frame = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        for b in r["boxes"]:
            if b.get("angle") is not None:
                corners = obb_corners(b["x1"], b["y1"], b["x2"], b["y2"], b["angle"])
                points = np.array([[int(x), int(y)] for x, y in corners], dtype=np.int32)
                cv2.polylines(frame, [points], True, (0, 255, 0), 2)
            else:
                cv2.rectangle(frame, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 255, 0), 2)
            keypoints = b.get("keypoints")
            if keypoints:
                for index, point in enumerate(keypoints):
                    if len(point) > 2 and int(point[2]) <= 0:
                        continue
                    cv2.circle(frame, (int(point[0]), int(point[1])), 3, (0, 165, 255), -1)
                    if len(keypoints) == 17:
                        for start, end in _COCO_SKELETON:
                            start_visibility = (
                                keypoints[start][2] if len(keypoints[start]) > 2 else 1
                            )
                            if end == index and int(start_visibility) > 0:
                                cv2.line(
                                    frame,
                                    (int(keypoints[start][0]), int(keypoints[start][1])),
                                    (int(point[0]), int(point[1])),
                                    (0, 255, 255),
                                    1,
                                )
            label = f"{b['class_name']} {b['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                frame, (b["x1"], b["y1"] - th - 4), (b["x1"] + tw + 4, b["y1"]), (0, 255, 0), -1
            )
            cv2.putText(
                frame,
                label,
                (b["x1"] + 2, b["y1"] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
            )

        # Add info overlay
        ts_str = f"Frame {frame_num} | {frame_num / fps:.1f}s" if fps > 0 else f"Frame {frame_num}"
        cv2.putText(frame, ts_str, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes()
    except Exception:
        return None


def predict_frame(model_path: str, jpg_data: bytes, device: str, conf: float, iou: float) -> dict:
    """Run YOLO on a single JPEG frame. Called in thread pool."""
    img = Image.open(io.BytesIO(jpg_data))
    return predict_trained_model(model_path, img, device=device, conf=conf, iou=iou)
