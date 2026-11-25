"""Tests for export validation and stratified split."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from app.services.export import export_all


def _image(path: Path, color: tuple[int, int, int] = (10, 20, 30)) -> Path:
    Image.new("RGB", (100, 100), color).save(path, "PNG")
    return path


def _box(
    class_name: str = "cat",
    x1: int = 10,
    y1: int = 10,
    x2: int = 50,
    y2: int = 50,
    mask_polygon: list | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        class_name=class_name,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        mask_polygon=mask_polygon,
    )


def _detection(
    image_path: Path,
    boxes: list[SimpleNamespace],
    image_name: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        image_path=str(image_path),
        image_name=image_name or image_path.name,
        image_width=100,
        image_height=100,
        filter_mode=None,
        filter_nms_iou=None,
        boxes=boxes,
    )


def _mock_db(detections: list[SimpleNamespace]) -> MagicMock:
    db = MagicMock()
    db.query.return_value.order_by.return_value.all.return_value = detections
    return db


def _archive(payload: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(payload))


def _report(payload: bytes) -> dict:
    with _archive(payload) as archive:
        return json.loads(archive.read("report.json"))


def test_split_ratio_data_yaml_and_report(tmp_path: Path) -> None:
    detections = [
        _detection(_image(tmp_path / f"img_{index}.png", (index * 20, 0, 0)), [_box("cat")])
        for index in range(6)
    ]

    payload = export_all(
        _mock_db(detections), format="yolo", split={"train": 0.7, "val": 0.2, "test": 0.1}
    )
    report = _report(payload)

    assert report["split"]["enabled"] is True
    assert report["splits"]["train"]["images"] == 4
    assert report["splits"]["val"]["images"] == 1
    assert report["splits"]["test"]["images"] == 1
    assert report["totals"]["exported_images"] == 6

    with _archive(payload) as archive:
        names = archive.namelist()
        assert "data.yaml" in names
        assert "report.json" in names
        yaml_text = archive.read("data.yaml").decode()
        assert "path: ." in yaml_text
        assert "train: images/train" in yaml_text
        assert "val: images/val" in yaml_text
        assert "test: images/test" in yaml_text
        assert "nc: 1" in yaml_text
        assert "names:" in yaml_text

    image_names = [name for name in names if name.startswith("images/") and not name.endswith("/")]
    train_images = [name for name in image_names if name.startswith("images/train/")]
    val_images = [name for name in image_names if name.startswith("images/val/")]
    test_images = [name for name in image_names if name.startswith("images/test/")]
    assert (len(train_images), len(val_images), len(test_images)) == (4, 1, 1)


def test_split_is_stratified_and_seeded(tmp_path: Path) -> None:
    detections = []
    for index in range(4):
        detections.append(
            _detection(_image(tmp_path / f"cat_{index}.png", (index * 30 + 1, 0, 0)), [_box("cat")])
        )
    for index in range(2):
        detections.append(
            _detection(_image(tmp_path / f"dog_{index}.png", (0, index * 40 + 1, 0)), [_box("dog")])
        )

    first = export_all(_mock_db(detections), format="yolo", split=[0.7, 0.2, 0.1], seed=7)
    second = export_all(_mock_db(detections), format="yolo", split=[0.7, 0.2, 0.1], seed=7)

    with _archive(first) as archive:
        first_names = sorted(archive.namelist())
    with _archive(second) as archive:
        second_names = sorted(archive.namelist())
    assert first_names == second_names

    report = _report(first)
    assert report["splits"]["train"]["class_counts"] == {"cat": 3, "dog": 1}
    assert report["splits"]["val"]["class_counts"] == {"cat": 1, "dog": 1}
    assert report["classes"] == ["cat", "dog"]
    with _archive(first) as archive:
        for name in archive.namelist():
            if name.startswith("labels/train/"):
                for line in archive.read(name).decode().splitlines():
                    assert line.split()[0] in {"0", "1"}


def test_out_of_bounds_boxes_are_clipped(tmp_path: Path) -> None:
    det = _detection(_image(tmp_path / "oob.png"), [_box("cat", 50, 50, 150, 150)])

    payload = export_all(_mock_db([det]), format="yolo", split=[0.7, 0.2, 0.1])
    report = _report(payload)
    assert report["warnings"]["clipped_boxes"] == 1
    assert report["skip_reasons"] == {}

    with _archive(payload) as archive:
        label_name = next(name for name in archive.namelist() if name.startswith("labels/train/"))
        class_id, cx, cy, width, height = archive.read(label_name).decode().split()
        assert class_id == "0"
        assert float(cx) == pytest.approx(0.75)
        assert float(cy) == pytest.approx(0.75)
        assert float(width) == pytest.approx(0.5)
        assert float(height) == pytest.approx(0.5)


def test_oob_policy_skip_drops_boxes(tmp_path: Path) -> None:
    det = _detection(_image(tmp_path / "oob.png"), [_box("cat", 50, 50, 150, 150)])

    with pytest.raises(ValueError, match="No exportable images"):
        export_all(_mock_db([det]), format="yolo", split=[0.7, 0.2, 0.1], oob_policy="skip")


def test_empty_labels_are_skipped_unless_allowed(tmp_path: Path) -> None:
    empty = _detection(_image(tmp_path / "empty.png", (1, 2, 3)), [])
    full = _detection(_image(tmp_path / "full.png", (4, 5, 6)), [_box("cat")])

    payload = export_all(_mock_db([empty, full]), format="yolo", split=[0.7, 0.2, 0.1])
    report = _report(payload)
    assert report["skip_reasons"] == {"empty_label": 1}
    assert report["totals"]["exported_images"] == 1

    allowed = export_all(
        _mock_db([empty, full]),
        format="yolo",
        split=[0.7, 0.2, 0.1],
        allow_empty=True,
    )
    allowed_report = _report(allowed)
    assert allowed_report["totals"]["exported_images"] == 2
    assert allowed_report["warnings"]["empty_labels_allowed"] == 1


def test_duplicate_images_are_skipped(tmp_path: Path) -> None:
    first = _image(tmp_path / "first.png", (99, 10, 10))
    second = tmp_path / "second.png"
    second.write_bytes(first.read_bytes())

    detections = [
        _detection(first, [_box("cat")]),
        _detection(second, [_box("cat")]),
    ]
    payload = export_all(_mock_db(detections), format="yolo", split=[0.7, 0.2, 0.1])
    report = _report(payload)

    assert report["skip_reasons"] == {"duplicate_image": 1}
    assert report["totals"]["exported_images"] == 1


def test_yolo_seg_split_writes_polygons(tmp_path: Path) -> None:
    det = _detection(
        _image(tmp_path / "seg.png"),
        [_box("cat", 10, 10, 50, 50, mask_polygon=[[10, 10], [50, 10], [50, 50]])],
    )

    payload = export_all(_mock_db([det]), format="yolo-seg", split=[0.7, 0.2, 0.1])
    with _archive(payload) as archive:
        label_name = next(name for name in archive.namelist() if name.startswith("labels/train/"))
        parts = archive.read(label_name).decode().split()
        assert parts[0] == "0"
        assert len(parts) == 7
