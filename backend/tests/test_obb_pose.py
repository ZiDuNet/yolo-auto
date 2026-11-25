"""OBB / pose label conversion and import parsing."""

from __future__ import annotations

import math

from app.services.dataset_import.yolo_obb import _parse_yolo_obb_line
from app.services.dataset_import.yolo_pose import _parse_yolo_pose_line
from app.services.export_ops import build_data_yaml
from app.services.trainer import _write_data_yaml
from app.services.yolo_format import (
    corners_to_obb,
    detection_to_yolo_obb,
    detection_to_yolo_pose,
    obb_corners,
)


class DummyBox:
    def __init__(self, **kwargs):
        self.x1 = kwargs.get("x1", 100)
        self.y1 = kwargs.get("y1", 100)
        self.x2 = kwargs.get("x2", 300)
        self.y2 = kwargs.get("y2", 200)
        self.class_name = kwargs.get("class_name", "car")
        self.confidence = kwargs.get("confidence")
        self.mask_polygon = kwargs.get("mask_polygon")
        self.angle = kwargs.get("angle")
        self.keypoints = kwargs.get("keypoints")


class DummyDetection:
    def __init__(self, boxes, image_width=1000, image_height=1000):
        self.boxes = boxes
        self.image_width = image_width
        self.image_height = image_height
        self.filter_mode = None
        self.filter_nms_iou = None


def test_obb_corners_rotate_around_center():
    corners = obb_corners(0, 0, 10, 10, 90)
    assert math.isclose(corners[0][0], 10, abs_tol=1e-6)
    assert math.isclose(corners[0][1], 0, abs_tol=1e-6)
    assert math.isclose(corners[2][0], 0, abs_tol=1e-6)
    assert math.isclose(corners[2][1], 10, abs_tol=1e-6)


def test_corners_to_obb_roundtrip():
    corners = obb_corners(100, 200, 300, 400, 30)
    obb = corners_to_obb(corners)
    assert math.isclose(obb["x1"], 100, abs_tol=1e-6)
    assert math.isclose(obb["y1"], 200, abs_tol=1e-6)
    assert math.isclose(obb["x2"], 300, abs_tol=1e-6)
    assert math.isclose(obb["y2"], 400, abs_tol=1e-6)
    assert math.isclose(obb["angle"], 30, abs_tol=1e-3)


def test_detection_to_yolo_obb_eight_coordinates():
    det = DummyDetection([DummyBox(angle=0)], 1000, 1000)
    line = detection_to_yolo_obb(det, {"car": 0})
    values = line.split()
    assert values[0] == "0"
    assert len(values) == 9
    assert [round(float(value), 2) for value in values[1:]] == [
        0.1,
        0.1,
        0.3,
        0.1,
        0.3,
        0.2,
        0.1,
        0.2,
    ]


def test_detection_to_yolo_pose_skips_boxes_without_keypoints():
    det = DummyDetection(
        [
            DummyBox(keypoints=[[100, 150, 2], [200, 150, 1]]),
            DummyBox(),
        ],
        1000,
        1000,
    )
    lines = detection_to_yolo_pose(det, {"car": 0}).splitlines()
    assert len(lines) == 1
    values = lines[0].split()
    assert values[0] == "0"
    assert [round(float(v), 3) for v in values[1:5]] == [0.2, 0.15, 0.2, 0.1]
    assert [round(float(v), 3) for v in values[5:]] == [0.1, 0.15, 2.0, 0.2, 0.15, 1.0]


def test_pose_data_yaml_contains_kpt_shape(tmp_path):
    path = _write_data_yaml(tmp_path, {"person": 0}, task_type="pose", kpt_shape=(17, 3))
    content = path.read_text()
    assert "kpt_shape: [17, 3]" in content


def test_export_data_yaml_marks_non_detect_task():
    obb_yaml = build_data_yaml(["car"], task="obb")
    pose_yaml = build_data_yaml(["person"], task="pose", kpt_shape=(17, 3))
    assert "task: obb" in obb_yaml
    assert "task: pose" in pose_yaml
    assert "task: detect" not in build_data_yaml(["car"])


def test_parse_yolo_obb_line():
    line = "0 0.1 0.1 0.3 0.1 0.3 0.2 0.1 0.2"
    box = _parse_yolo_obb_line(line, {0: "car"}, 1000, 1000)
    assert box is not None
    assert box["class_name"] == "car"
    assert box["angle"] == 0
    assert (box["x1"], box["y1"], box["x2"], box["y2"]) == (100, 100, 300, 200)


def test_parse_yolo_pose_line():
    line = "0 0.2 0.15 0.2 0.1 0.1 0.15 2 0.2 0.15 1"
    box = _parse_yolo_pose_line(line, {0: "person"}, 1000, 1000)
    assert box is not None
    assert box["keypoints"] == [[100.0, 150.0, 2], [200.0, 150.0, 1]]
