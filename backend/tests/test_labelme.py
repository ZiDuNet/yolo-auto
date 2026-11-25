"""Tests for the LabelMe dataset parser."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from app.services.dataset_import import detect_format
from app.services.dataset_import.helpers import upload_dir_override
from app.services.dataset_import.labelme import parse_labelme_zip


def _png(width: int = 100, height: int = 100) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 200, 200)).save(buf, "PNG")
    return buf.getvalue()


def _labelme(
    image_path: str,
    shapes: list[dict],
    width: int = 100,
    height: int = 100,
) -> str:
    return json.dumps(
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": image_path,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width,
        }
    )


def _extract(zip_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination)


def test_parse_labelme_rectangle_and_polygon(tmp_path: Path) -> None:
    rectangle = _labelme(
        "rect.png",
        [
            {
                "label": "cat",
                "points": [[10, 20], [60, 70]],
                "group_id": 7,
                "shape_type": "rectangle",
                "flags": {},
            }
        ],
    )
    polygon = _labelme(
        "images/poly.png",
        [
            {
                "label": "dog",
                "points": [[10, 10], [50, 10], [50, 50], [10, 50]],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
        ],
    )

    zip_path = tmp_path / "labelme.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("rect.png", _png())
        archive.writestr("rect.json", rectangle)
        archive.writestr("images/poly.png", _png())
        archive.writestr("poly.json", polygon)

    extract = tmp_path / "extract"
    _extract(zip_path, extract)

    assert detect_format(str(extract)) == "labelme"

    with upload_dir_override(tmp_path / "uploads"):
        items = parse_labelme_zip(str(extract))

    assert len(items) == 2
    by_name = {item["image_name"]: item for item in items}

    rect_item = by_name["rect.png"]
    assert rect_item["image_width"] == 100
    assert rect_item["image_height"] == 100
    assert len(rect_item["boxes"]) == 1
    rect_box = rect_item["boxes"][0]
    assert rect_box["class_name"] == "cat"
    assert (rect_box["x1"], rect_box["y1"], rect_box["x2"], rect_box["y2"]) == (10, 20, 60, 70)
    assert rect_box["mask_polygon"] is None

    poly_item = by_name["poly.png"]
    assert len(poly_item["boxes"]) == 1
    poly_box = poly_item["boxes"][0]
    assert poly_box["class_name"] == "dog"
    assert (poly_box["x1"], poly_box["y1"], poly_box["x2"], poly_box["y2"]) == (10, 10, 50, 50)
    assert poly_box["mask_polygon"] == [
        [10.0, 10.0],
        [50.0, 10.0],
        [50.0, 50.0],
        [10.0, 50.0],
    ]
