"""Dataset export operations: validation, stratified split, and multi-format ZIPs.

The functions here operate on :class:`ExportItem` objects so they can be used
both by the detection export path and by dataset tools that start from an
uploaded archive.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from .dataset_import.helpers import read_image_size

if TYPE_CHECKING:
    from ..models.detection import Detection

SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
EXPORT_FORMATS = {
    "yolo",
    "yolo-seg",
    "yolo-obb",
    "yolo-pose",
    "coco",
    "voc",
    "createml",
    "labelme",
}
OOB_POLICIES = {"clip", "skip"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EMPTY_CLASS = "__empty__"


@dataclass
class ExportBox:
    class_name: str
    x1: int
    y1: int
    x2: int
    y2: int
    mask_polygon: list | None = None
    angle: float | None = None
    keypoints: list | None = None


@dataclass
class ExportItem:
    image_path: str
    image_name: str
    image_width: int
    image_height: int
    boxes: list[ExportBox] = field(default_factory=list)

    def with_boxes(self, boxes: list[ExportBox]) -> ExportItem:
        return ExportItem(
            image_path=self.image_path,
            image_name=self.image_name,
            image_width=self.image_width,
            image_height=self.image_height,
            boxes=boxes,
        )


# ── adapters ───────────────────────────────────────


def items_from_detections(detections: list[Detection]) -> list[ExportItem]:
    from .yolo_format import _get_filtered_boxes

    items: list[ExportItem] = []
    for det in detections:
        boxes = [
            ExportBox(
                class_name=box["class_name"],
                x1=int(box["x1"]),
                y1=int(box["y1"]),
                x2=int(box["x2"]),
                y2=int(box["y2"]),
                mask_polygon=box.get("mask_polygon"),
                angle=box.get("angle"),
                keypoints=box.get("keypoints"),
            )
            for box in _get_filtered_boxes(det)
        ]
        items.append(
            ExportItem(
                image_path=str(det.image_path),
                image_name=det.image_name,
                image_width=det.image_width or 0,
                image_height=det.image_height or 0,
                boxes=boxes,
            )
        )
    return items


def items_from_parsed(parsed: list[dict]) -> list[ExportItem]:
    """Convert parser output (dataset_import) to export items."""
    items: list[ExportItem] = []
    for entry in parsed:
        boxes = [
            ExportBox(
                class_name=str(box.get("class_name") or "object"),
                x1=int(box.get("x1") or 0),
                y1=int(box.get("y1") or 0),
                x2=int(box.get("x2") or 0),
                y2=int(box.get("y2") or 0),
                mask_polygon=box.get("mask_polygon"),
                angle=box.get("angle"),
                keypoints=box.get("keypoints"),
            )
            for box in entry.get("boxes", [])
        ]
        items.append(
            ExportItem(
                image_path=str(entry["image_path"]),
                image_name=str(entry["image_name"]),
                image_width=int(entry.get("image_width") or 0),
                image_height=int(entry.get("image_height") or 0),
                boxes=boxes,
            )
        )
    return items


# ── validation ─────────────────────────────────────


def sha1_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_items(
    items: list[ExportItem],
    *,
    allow_empty: bool = False,
    oob_policy: str = "clip",
) -> tuple[list[ExportItem], dict[str, Any]]:
    """Validate images and boxes before export.

    Checks missing/unreadable images, empty labels, out-of-bounds boxes and
    duplicate images (SHA-1). Returns kept items plus a report dictionary.
    """
    if oob_policy not in OOB_POLICIES:
        raise ValueError(f"Unsupported oob_policy: {oob_policy}. Use one of {sorted(OOB_POLICIES)}")

    kept: list[ExportItem] = []
    skipped: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    seen_hashes: dict[str, str] = {}
    clipped_boxes = 0
    dropped_boxes = 0
    empty_allowed = 0

    for item in items:
        path = Path(item.image_path)
        if not path.is_file():
            _skip(skipped, skip_reasons, item, "missing_image")
            continue

        width, height = item.image_width, item.image_height
        if width <= 0 or height <= 0:
            width, height = read_image_size(str(path))
        if width <= 0 or height <= 0:
            _skip(skipped, skip_reasons, item, "bad_image")
            continue

        digest = sha1_file(path)
        original = seen_hashes.get(digest)
        if original is not None:
            _skip(skipped, skip_reasons, item, "duplicate_image", detail=original)
            continue
        seen_hashes[digest] = item.image_name

        boxes: list[ExportBox] = []
        for box in item.boxes:
            normalized, status = _normalize_box(box, width, height, oob_policy)
            if normalized is None:
                dropped_boxes += 1
                continue
            if status == "clipped":
                clipped_boxes += 1
            boxes.append(normalized)

        if not boxes and not allow_empty:
            _skip(skipped, skip_reasons, item, "empty_label")
            continue
        if not boxes:
            empty_allowed += 1

        kept.append(
            ExportItem(
                image_path=str(path),
                image_name=item.image_name,
                image_width=width,
                image_height=height,
                boxes=boxes,
            )
        )

    report: dict[str, Any] = {
        "totals": {
            "input_images": len(items),
            "exported_images": len(kept),
            "skipped_images": len(skipped),
            "boxes": sum(len(item.boxes) for item in kept),
        },
        "skip_reasons": dict(skip_reasons),
        "skipped": skipped,
        "warnings": {
            "clipped_boxes": clipped_boxes,
            "dropped_boxes": dropped_boxes,
            "empty_labels_allowed": empty_allowed,
        },
    }
    return kept, report


def _skip(
    skipped: list[dict[str, Any]],
    reasons: Counter[str],
    item: ExportItem,
    reason: str,
    detail: str = "",
) -> None:
    reasons[reason] += 1
    entry: dict[str, Any] = {"image": item.image_name, "reason": reason}
    if detail:
        entry["detail"] = detail
    skipped.append(entry)


def _normalize_box(
    box: ExportBox, width: int, height: int, oob_policy: str
) -> tuple[ExportBox | None, str]:
    x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    if x2 <= x1 or y2 <= y1:
        return None, "invalid"

    outside = x1 < 0 or y1 < 0 or x2 > width or y2 > height
    if not outside:
        return box, "ok"
    if oob_policy == "skip":
        return None, "out_of_bounds"

    nx1, ny1 = max(0, min(width, x1)), max(0, min(height, y1))
    nx2, ny2 = max(0, min(width, x2)), max(0, min(height, y2))
    if nx2 <= nx1 or ny2 <= ny1:
        return None, "out_of_bounds"

    polygon = box.mask_polygon
    clipped_polygon = None
    if polygon and len(polygon) >= 3:
        points: list[list[float]] = []
        for point in polygon:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            points.append(
                [
                    max(0.0, min(float(width), float(point[0]))),
                    max(0.0, min(float(height), float(point[1]))),
                ]
            )
        clipped_polygon = points if len(points) >= 3 else None

    return (
        ExportBox(
            class_name=box.class_name,
            x1=nx1,
            y1=ny1,
            x2=nx2,
            y2=ny2,
            mask_polygon=clipped_polygon,
            angle=box.angle,
            keypoints=box.keypoints,
        ),
        "clipped",
    )


# ── stratified split ───────────────────────────────


def normalize_ratios(ratios: dict[str, float] | list[float] | tuple[float, ...] | None) -> dict:
    if ratios is None:
        values = tuple(DEFAULT_RATIOS[key] for key in SPLITS)
    elif isinstance(ratios, dict):
        values = tuple(float(ratios.get(key, 0) or 0) for key in SPLITS)
    elif isinstance(ratios, (list, tuple)):
        if len(ratios) == 2:
            values = (float(ratios[0]), float(ratios[1]), 0.0)
        elif len(ratios) == 3:
            values = tuple(float(value) for value in ratios)
        else:
            raise ValueError("ratios must have 2 or 3 values (train, val, test)")
    else:
        raise ValueError("ratios must be a dict, list or tuple")

    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("ratios must be finite and non-negative")
    total = sum(values)
    if total <= 0:
        raise ValueError("At least one split ratio must be greater than zero")
    return {key: value / total for key, value in zip(SPLITS, values, strict=True)}


def split_items(
    items: list[ExportItem],
    ratios: dict[str, float] | list[float] | tuple[float, ...] | None = None,
    seed: int = 42,
) -> dict[str, list[ExportItem]]:
    """Stratified train/val/test split by primary class."""
    normalized = normalize_ratios(ratios)
    rng = random.Random(seed)

    groups: dict[str, list[ExportItem]] = defaultdict(list)
    for item in items:
        groups[_primary_class(item)].append(item)

    result: dict[str, list[ExportItem]] = {key: [] for key in SPLITS}
    for class_name in sorted(groups):
        group = list(groups[class_name])
        rng.shuffle(group)
        counts = _allocate(len(group), normalized)
        start = 0
        for split in SPLITS:
            end = start + counts[split]
            result[split].extend(group[start:end])
            start = end
    return result


def _primary_class(item: ExportItem) -> str:
    return item.boxes[0].class_name if item.boxes else EMPTY_CLASS


def _allocate(count: int, ratios: dict[str, float]) -> dict[str, int]:
    if count <= 0:
        return dict.fromkeys(SPLITS, 0)

    raw = [count * ratios[split] for split in SPLITS]
    allocation = [int(value) for value in raw]
    remainder = count - sum(allocation)
    order = sorted(range(len(SPLITS)), key=lambda index: (-(raw[index] - allocation[index]), index))
    for index in range(remainder):
        allocation[order[index % len(SPLITS)]] += 1

    overflow = 0
    for index, split in enumerate(SPLITS):
        if ratios[split] == 0 and allocation[index]:
            overflow += allocation[index]
            allocation[index] = 0
    if overflow:
        target = (
            0 if ratios["train"] > 0 else next(i for i, s in enumerate(SPLITS) if ratios[s] > 0)
        )
        allocation[target] += overflow

    # Every class must contribute at least one training image.
    if ratios["train"] > 0 and allocation[0] == 0:
        donors = [index for index in (1, 2) if allocation[index] > 0]
        if donors:
            donor = max(donors, key=lambda index: allocation[index])
            allocation[donor] -= 1
            allocation[0] += 1

    return dict(zip(SPLITS, allocation, strict=True))


# ── reporting ──────────────────────────────────────


def summarize_items(items: list[ExportItem]) -> dict[str, Any]:
    class_counter: Counter[str] = Counter()
    empty_labels = 0
    out_of_bounds = 0
    for item in items:
        if not item.boxes:
            empty_labels += 1
        for box in item.boxes:
            class_counter[box.class_name] += 1
            if box.x1 < 0 or box.y1 < 0 or box.x2 > item.image_width or box.y2 > item.image_height:
                out_of_bounds += 1

    return {
        "images": len(items),
        "boxes": sum(class_counter.values()),
        "classes": len(class_counter),
        "class_counts": dict(sorted(class_counter.items())),
        "empty_labels": empty_labels,
        "out_of_bounds_boxes": out_of_bounds,
    }


def find_duplicates(paths: list[Path]) -> list[dict[str, Any]]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        if path.is_file():
            by_hash[sha1_file(path)].append(str(path))
    return [{"sha1": digest, "files": files} for digest, files in by_hash.items() if len(files) > 1]


def find_bad_images(paths: list[Path]) -> list[str]:
    bad: list[str] = []
    for path in paths:
        if not path.is_file():
            bad.append(str(path))
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception:
            bad.append(str(path))
    return bad


def audit_items(items: list[ExportItem], *, check_images: bool = True) -> dict[str, Any]:
    """Build a dataset audit report from parsed items."""
    report = summarize_items(items)
    if check_images:
        paths = [Path(item.image_path) for item in items]
        report["bad_images"] = find_bad_images(paths)
        report["duplicate_groups"] = find_duplicates(paths)
        report["duplicate_images"] = sum(
            len(group["files"]) - 1 for group in report["duplicate_groups"]
        )
    return report


# ── ZIP writers ────────────────────────────────────


def build_data_yaml(
    class_names: list[str],
    splits: list[str] | None = None,
    *,
    kpt_shape: tuple[int, int] | None = None,
    task: str | None = None,
) -> str:
    lines = ["path: ."]
    if splits:
        for split in splits:
            lines.append(f"{split}: images/{split}")
    else:
        lines.append("train: images")
    lines.append(f"nc: {len(class_names)}")
    lines.append("names:")
    for index, name in enumerate(class_names):
        lines.append(f"  {index}: {json.dumps(name, ensure_ascii=False)}")
    if task and task != "detect":
        lines.append(f"task: {task}")
    if kpt_shape is not None:
        lines.append(f"kpt_shape: [{kpt_shape[0]}, {kpt_shape[1]}]")
    return "\n".join(lines) + "\n"


def build_export_zip(
    items: list[ExportItem],
    *,
    fmt: str = "yolo",
    ratios: dict[str, float] | list[float] | tuple[float, ...] | None = None,
    seed: int = 42,
    split: bool = False,
    allow_empty: bool = False,
    oob_policy: str = "clip",
) -> bytes:
    """Validate items and write a ZIP in the requested format.

    ``split=True`` (or passing ratios) produces ``images|labels/{train,val,test}``,
    ``data.yaml`` and ``report.json`` for YOLO formats. Other formats keep one
    annotation file per split.
    """
    if fmt not in EXPORT_FORMATS:
        raise ValueError(f"Unsupported format: {fmt}. Supported: {sorted(EXPORT_FORMATS)}")

    kept, report = validate_items(items, allow_empty=allow_empty, oob_policy=oob_policy)
    if not kept:
        raise ValueError("No exportable images after validation")

    class_names = sorted({box.class_name for item in kept for box in item.boxes})
    class_map = {name: index for index, name in enumerate(class_names)}

    split_enabled = bool(split)
    if split_enabled:
        active_ratios = normalize_ratios(ratios)
        buckets = split_items(kept, active_ratios, seed=seed)
        splits = [name for name in SPLITS if buckets[name]]
    else:
        active_ratios = None
        splits = []
        buckets = {"train": kept}

    report["format"] = fmt
    report["classes"] = class_names
    report["class_counts"] = dict(
        sorted(Counter(box.class_name for item in kept for box in item.boxes).items())
    )
    report["split"] = {"enabled": split_enabled, "ratios": active_ratios, "seed": seed}
    report["splits"] = {
        name: {
            "images": len(buckets[name]),
            "boxes": sum(len(item.boxes) for item in buckets[name]),
            "class_counts": dict(
                sorted(
                    Counter(box.class_name for item in buckets[name] for box in item.boxes).items()
                )
            ),
        }
        for name in splits
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        if fmt in ("yolo", "yolo-seg", "yolo-obb", "yolo-pose"):
            _write_yolo(
                archive,
                buckets,
                splits,
                class_map,
                class_names,
                mode=_yolo_mode(fmt),
            )
        elif fmt == "coco":
            _write_coco(archive, buckets, splits, class_map)
        elif fmt == "voc":
            _write_voc(archive, buckets, splits)
        elif fmt == "createml":
            _write_createml(archive, buckets, splits)
        elif fmt == "labelme":
            _write_labelme(archive, buckets, splits)
        archive.writestr("report.json", json.dumps(report, ensure_ascii=False, indent=2))

    buf.seek(0)
    return buf.getvalue()


def build_split_zip(
    items: list[ExportItem],
    *,
    ratios: dict[str, float] | list[float] | tuple[float, ...] | None = None,
    seed: int = 42,
    allow_empty: bool = False,
    oob_policy: str = "clip",
    seg_mode: bool = False,
    label_mode: str | None = None,
) -> bytes:
    """Build a split YOLO dataset ZIP (detect/seg/obb/pose)."""
    if label_mode is None:
        label_mode = "seg" if seg_mode else "detect"
    fmt = "yolo" if label_mode == "detect" else f"yolo-{label_mode}"
    return build_export_zip(
        items,
        fmt=fmt,
        ratios=ratios,
        seed=seed,
        split=True,
        allow_empty=allow_empty,
        oob_policy=oob_policy,
    )


def _write_yolo(
    archive: zipfile.ZipFile,
    buckets: dict[str, list[ExportItem]],
    splits: list[str],
    class_map: dict[str, int],
    class_names: list[str],
    *,
    mode: str,
) -> None:
    kpt_shape = _kpt_shape(buckets, splits) if mode == "pose" else None
    task = mode if mode != "detect" else None
    if splits:
        for split in splits:
            _write_yolo_split(archive, buckets[split], split, class_map, mode)
        archive.writestr(
            "data.yaml",
            build_data_yaml(class_names, splits, kpt_shape=kpt_shape, task=task),
        )
    else:
        _write_yolo_split(archive, buckets["train"], "", class_map, mode)
        archive.writestr(
            "data.yaml",
            build_data_yaml(class_names, kpt_shape=kpt_shape, task=task),
        )


def _kpt_shape(buckets: dict[str, list[ExportItem]], splits: list[str]) -> tuple[int, int] | None:
    counts = [
        len(box.keypoints)
        for split in (splits or ["train"])
        for item in buckets.get(split, [])
        for box in item.boxes
        if box.keypoints
    ]
    if not counts:
        return None
    count = Counter(counts).most_common(1)[0][0]
    channels = 3 if any(len(point) > 2 for point in _all_keypoints(buckets, splits)) else 2
    return count, channels


def _all_keypoints(buckets: dict[str, list[ExportItem]], splits: list[str]) -> list[list]:
    return [
        point
        for split in (splits or ["train"])
        for item in buckets.get(split, [])
        for box in item.boxes
        for point in (box.keypoints or [])
    ]


def _write_yolo_split(
    archive: zipfile.ZipFile,
    items: list[ExportItem],
    split: str,
    class_map: dict[str, int],
    mode: str,
) -> None:
    used: set[str] = set()
    image_prefix = f"images/{split}/" if split else "images/"
    label_prefix = f"labels/{split}/" if split else "labels/"

    for item in items:
        base = _unique_base(item.image_name, used)
        suffix = Path(item.image_path).suffix or Path(item.image_name).suffix or ".jpg"
        archive.write(item.image_path, f"{image_prefix}{base}{suffix}")
        archive.writestr(f"{label_prefix}{base}.txt", _yolo_label(item, class_map, mode))


def _yolo_mode(fmt: str) -> str:
    if fmt == "yolo":
        return "detect"
    return fmt.removeprefix("yolo-") or "detect"


def _yolo_label(item: ExportItem, class_map: dict[str, int], mode: str = "detect") -> str:
    width = item.image_width or 1
    height = item.image_height or 1
    lines: list[str] = []
    for box in item.boxes:
        class_id = class_map[box.class_name]
        polygon = box.mask_polygon
        if mode == "obb":
            from .yolo_format import obb_corners

            corners = obb_corners(box.x1, box.y1, box.x2, box.y2, box.angle)
            points = " ".join(f"{px / width:.6f} {py / height:.6f}" for px, py in corners)
            lines.append(f"{class_id} {points}")
            continue
        if mode == "pose":
            if not box.keypoints:
                continue
            x_center = ((box.x1 + box.x2) / 2) / width
            y_center = ((box.y1 + box.y2) / 2) / height
            box_width = (box.x2 - box.x1) / width
            box_height = (box.y2 - box.y1) / height
            parts = [f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"]
            for point in box.keypoints:
                visibility = float(point[2]) if len(point) > 2 else 2.0
                parts.append(
                    f"{float(point[0]) / width:.6f} "
                    f"{float(point[1]) / height:.6f} {int(visibility)}"
                )
            lines.append(" ".join(parts))
            continue
        if mode == "seg" and polygon and len(polygon) >= 3:
            points = " ".join(
                f"{float(point[0]) / width:.6f} {float(point[1]) / height:.6f}" for point in polygon
            )
            lines.append(f"{class_id} {points}")
        else:
            x_center = ((box.x1 + box.x2) / 2) / width
            y_center = ((box.y1 + box.y2) / 2) / height
            box_width = (box.x2 - box.x1) / width
            box_height = (box.y2 - box.y1) / height
            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
            )
    return "\n".join(lines)


def _write_coco(
    archive: zipfile.ZipFile,
    buckets: dict[str, list[ExportItem]],
    splits: list[str],
    class_map: dict[str, int],
) -> None:
    for split in splits or ["train"]:
        items = buckets[split]
        used: set[str] = set()
        names: dict[int, str] = {}
        image_prefix = f"images/{split}/" if splits else "images/"
        for item in items:
            base = _unique_base(item.image_name, used)
            suffix = Path(item.image_path).suffix or Path(item.image_name).suffix or ".jpg"
            names[id(item)] = f"{base}{suffix}"
            archive.write(item.image_path, f"{image_prefix}{base}{suffix}")

        coco = _build_coco(items, class_map, names)
        target = f"annotations/instances_{split}.json" if splits else "annotations.json"
        archive.writestr(target, json.dumps(coco, ensure_ascii=False, indent=2))


def _build_coco(
    items: list[ExportItem], class_map: dict[str, int], names: dict[int, str]
) -> dict[str, Any]:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    annotation_id = 1

    for image_id, item in enumerate(items, start=1):
        images.append(
            {
                "id": image_id,
                "file_name": names[id(item)],
                "width": item.image_width,
                "height": item.image_height,
            }
        )
        for box in item.boxes:
            width, height = box.x2 - box.x1, box.y2 - box.y1
            annotation = {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": class_map[box.class_name],
                "bbox": [box.x1, box.y1, width, height],
                "area": width * height,
                "iscrowd": 0,
            }
            if box.mask_polygon and len(box.mask_polygon) >= 3:
                annotation["segmentation"] = [
                    [coord for point in box.mask_polygon for coord in point]
                ]
            else:
                annotation["segmentation"] = [
                    [box.x1, box.y1, box.x1, box.y2, box.x2, box.y2, box.x2, box.y1]
                ]
            annotations.append(annotation)
            annotation_id += 1

    categories = [
        {"id": class_id, "name": name, "supercategory": "none"}
        for name, class_id in sorted(class_map.items(), key=lambda pair: pair[1])
    ]
    return {"images": images, "annotations": annotations, "categories": categories}


def _write_voc(
    archive: zipfile.ZipFile, buckets: dict[str, list[ExportItem]], splits: list[str]
) -> None:
    for split in splits or ["train"]:
        used: set[str] = set()
        image_prefix = f"images/{split}/" if splits else "images/"
        label_prefix = f"labels/{split}/" if splits else "labels/"
        for item in buckets[split]:
            base = _unique_base(item.image_name, used)
            suffix = Path(item.image_path).suffix or Path(item.image_name).suffix or ".jpg"
            archive.write(item.image_path, f"{image_prefix}{base}{suffix}")
            archive.writestr(f"{label_prefix}{base}.xml", _voc_xml(item, f"{base}{suffix}"))


def _voc_xml(item: ExportItem, filename: str) -> str:
    lines = ["<annotation>", f"  <filename>{filename}</filename>", "  <size>"]
    lines.append(f"    <width>{item.image_width}</width>")
    lines.append(f"    <height>{item.image_height}</height>")
    lines.append("    <depth>3</depth>")
    lines.append("  </size>")
    for box in item.boxes:
        lines.append("  <object>")
        lines.append(f"    <name>{box.class_name}</name>")
        lines.append("    <pose>Unspecified</pose>")
        lines.append("    <truncated>0</truncated>")
        lines.append("    <difficult>0</difficult>")
        lines.append("    <bndbox>")
        lines.append(f"      <xmin>{box.x1}</xmin>")
        lines.append(f"      <ymin>{box.y1}</ymin>")
        lines.append(f"      <xmax>{box.x2}</xmax>")
        lines.append(f"      <ymax>{box.y2}</ymax>")
        lines.append("    </bndbox>")
        lines.append("  </object>")
    lines.append("</annotation>")
    return "\n".join(lines)


def _write_createml(
    archive: zipfile.ZipFile, buckets: dict[str, list[ExportItem]], splits: list[str]
) -> None:
    for split in splits or ["train"]:
        used: set[str] = set()
        image_prefix = f"images/{split}/" if splits else "images/"
        entries: list[dict[str, Any]] = []
        for item in buckets[split]:
            base = _unique_base(item.image_name, used)
            suffix = Path(item.image_path).suffix or Path(item.image_name).suffix or ".jpg"
            archive.write(item.image_path, f"{image_prefix}{base}{suffix}")
            entries.append(
                {
                    "imagefilename": f"{base}{suffix}",
                    "annotations": [
                        {
                            "label": box.class_name,
                            "coordinates": {
                                "x": box.x1,
                                "y": box.y1,
                                "width": box.x2 - box.x1,
                                "height": box.y2 - box.y1,
                            },
                        }
                        for box in item.boxes
                    ],
                }
            )
        target = f"annotations/{split}.json" if splits else "annotations.json"
        archive.writestr(target, json.dumps(entries, ensure_ascii=False, indent=2))


def _write_labelme(
    archive: zipfile.ZipFile, buckets: dict[str, list[ExportItem]], splits: list[str]
) -> None:
    for split in splits or ["train"]:
        used: set[str] = set()
        image_prefix = f"images/{split}/" if splits else "images/"
        for item in buckets[split]:
            base = _unique_base(item.image_name, used)
            suffix = Path(item.image_path).suffix or Path(item.image_name).suffix or ".jpg"
            image_name = f"{base}{suffix}"
            archive.write(item.image_path, f"{image_prefix}{image_name}")
            payload = {
                "version": "5.0.1",
                "flags": {},
                "shapes": [_labelme_shape(box) for box in item.boxes],
                "imagePath": image_name,
                "imageData": None,
                "imageHeight": item.image_height,
                "imageWidth": item.image_width,
            }
            archive.writestr(
                f"{image_prefix}{base}.json", json.dumps(payload, ensure_ascii=False, indent=2)
            )


def _labelme_shape(box: ExportBox) -> dict[str, Any]:
    if box.mask_polygon and len(box.mask_polygon) >= 3:
        points = [[float(point[0]), float(point[1])] for point in box.mask_polygon]
        shape_type = "polygon"
    else:
        points = [[box.x1, box.y1], [box.x2, box.y2]]
        shape_type = "rectangle"
    return {
        "label": box.class_name,
        "points": points,
        "group_id": None,
        "shape_type": shape_type,
        "flags": {},
    }


def _unique_base(image_name: str, used: set[str]) -> str:
    stem = Path(image_name).stem or "image"
    base = stem
    counter = 1
    while base in used:
        counter += 1
        base = f"{stem}_{counter}"
    used.add(base)
    return base


def collect_images(directory: Path) -> list[Path]:
    """All image files under a directory (used by dataset audit)."""
    return sorted(
        path
        for path in Path(directory).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
