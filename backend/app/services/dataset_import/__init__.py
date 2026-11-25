"""Dataset import — parse annotation files from ZIP archives and create Detection records.

Supports: YOLO, YOLO Seg, COCO, Pascal VOC, CreateML, LabelMe.
"""

import json
import logging
import tempfile
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path

from ...models.project import Project
from ...repositories.detection import DetectionRepository
from .coco import parse_coco_zip
from .createml import parse_createml_zip
from .helpers import find_dirs
from .labelme import parse_labelme_zip
from .voc import parse_voc_zip
from .yolo import parse_yolo_zip
from .yolo_obb import parse_yolo_obb_zip
from .yolo_pose import parse_yolo_pose_zip
from .yolo_seg import parse_yolo_seg_zip

logger = logging.getLogger(__name__)

IMPORT_FORMATS = {
    "yolo",
    "yolo-seg",
    "yolo-obb",
    "yolo-pose",
    "coco",
    "voc",
    "createml",
    "labelme",
}
BATCH_SIZE = 20

_PARSERS = {
    "yolo": parse_yolo_zip,
    "yolo-seg": parse_yolo_seg_zip,
    "yolo-obb": parse_yolo_obb_zip,
    "yolo-pose": parse_yolo_pose_zip,
    "coco": parse_coco_zip,
    "voc": parse_voc_zip,
    "createml": parse_createml_zip,
    "labelme": parse_labelme_zip,
}


def parse_dataset_dir(extract_dir: str, fmt: str) -> list[dict]:
    """Parse an already-extracted dataset directory with the requested format."""
    parser = _PARSERS.get(fmt)
    if parser is None:
        raise ValueError(f"Unsupported format: {fmt}. Must be one of {sorted(IMPORT_FORMATS)}")
    return parser(extract_dir)


def detect_format(extract_dir: str) -> str:
    """Best-effort format detection for a dataset directory."""
    extract = Path(extract_dir)
    json_files = sorted(
        p for p in extract.rglob("*.json") if p.is_file() and "__MACOSX" not in p.parts
    )
    for path in json_files:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "shapes" in data:
            return "labelme"
        if isinstance(data, dict) and "images" in data and "annotations" in data:
            return "coco"
        if isinstance(data, list):
            return "createml"

    if any(
        p.suffix.lower() == ".xml" and "__MACOSX" not in p.parts for p in extract.rglob("*.xml")
    ):
        return "voc"

    label_dirs = find_dirs(extract, "labels")
    image_dirs = find_dirs(extract, "images")
    if label_dirs and image_dirs:
        yaml_texts = [
            path.read_text(errors="ignore")
            for path in extract.rglob("*")
            if path.is_file()
            and path.suffix.lower() in (".yaml", ".yml")
            and "__MACOSX" not in path.parts
        ]
        combined_yaml = "\n".join(yaml_texts).lower()
        if "kpt_shape" in combined_yaml or "task: pose" in combined_yaml:
            return "yolo-pose"
        if "task: obb" in combined_yaml:
            return "yolo-obb"
        if "task: segment" in combined_yaml:
            return "yolo-seg"
        if "obb" in extract.name.lower():
            return "yolo-obb"
        files = sorted(
            label_file
            for labels_dir in label_dirs
            for label_file in labels_dir.rglob("*.txt")
            if label_file.name.lower() != "classes.txt"
        )
        lines = [
            line.strip()
            for label_file in files
            for line in label_file.read_text(errors="ignore").splitlines()
            if line.strip()
        ]
        if lines:
            tokens = [len(line.split()) for line in lines]
            if all(count == 9 for count in tokens):
                return "yolo-obb"
            if all(
                count >= 8 and (count - 5) % 3 == 0 and (count - 5) % 2 == 1 for count in tokens
            ):
                return "yolo-pose"
        if any(len(line.split()) > 5 for line in lines):
            return "yolo-seg"
        return "yolo"

    raise ValueError(
        "Unable to detect dataset format. Supported: " + ", ".join(sorted(IMPORT_FORMATS))
    )


def import_dataset(
    db,
    repo: DetectionRepository,
    zip_path: str,
    fmt: str,
    cancel_event: threading.Event | None = None,
    project_id=None,
    *,
    review_status: str = "pending",
    on_progress: Callable[[int, int, dict], None] | None = None,
) -> list[str]:
    """Parse a ZIP dataset and create Detection records.

    ``fmt="auto"`` detects the format after extraction. ``on_progress`` is
    called with ``(completed, total, stats)`` while images are imported.
    """
    if fmt != "auto" and fmt not in IMPORT_FORMATS:
        raise ValueError(f"Unsupported format: {fmt}. Must be one of {sorted(IMPORT_FORMATS)}")
    if review_status not in ("pending", "accepted", "rejected"):
        raise ValueError("review_status must be pending, accepted, or rejected")

    if cancel_event is None:
        cancel_event = threading.Event()

    with tempfile.TemporaryDirectory() as extract_dir:
        extract_path = Path(extract_dir).resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = (extract_path / member.filename).resolve()
                if not member_path.is_relative_to(extract_path):
                    logger.warning("Skipping suspicious path in ZIP: %s", member.filename)
                    continue
                zf.extract(member, extract_path)

        resolved_fmt = detect_format(extract_dir) if fmt == "auto" else fmt
        parser = _PARSERS[resolved_fmt]
        parsed = parser(extract_dir)

        detection_ids: list[str] = []
        imported_categories: list[str] = []
        box_count = 0
        empty_count = 0
        stats = {
            "detectedFormat": resolved_fmt,
            "boxCount": 0,
            "emptyCount": 0,
        }
        if on_progress is not None:
            on_progress(0, len(parsed), stats)

        for i, item in enumerate(parsed):
            if cancel_event.is_set():
                logger.info("Import cancelled after %d/%d images", i, len(parsed))
                break

            _import_one(db, repo, item, project_id=project_id, review_status=review_status)
            detection_ids.append(item["detection_id"])
            for category in item.get("categories", []):
                if category not in imported_categories:
                    imported_categories.append(category)
            box_count += len(item.get("boxes") or [])
            if not item.get("boxes"):
                empty_count += 1

            stats = {
                "detectedFormat": resolved_fmt,
                "boxCount": box_count,
                "emptyCount": empty_count,
            }
            if on_progress is not None:
                on_progress(i + 1, len(parsed), stats)

            if (i + 1) % BATCH_SIZE == 0:
                db.commit()

        _merge_project_categories(db, project_id, imported_categories)
        db.commit()
        return detection_ids


def _import_one(
    db,
    repo: DetectionRepository,
    item: dict,
    project_id=None,
    review_status: str = "pending",
) -> None:
    """Import a single parsed image + boxes into the database."""
    boxes = item.get("boxes") or []
    categories: list[str] = []
    for box in boxes:
        name = box.get("class_name")
        if name and name not in categories:
            categories.append(name)
    item["categories"] = categories

    det = repo.create(
        image_path=item["image_path"],
        image_name=item["image_name"],
        image_width=item["image_width"],
        image_height=item["image_height"],
        categories=categories,
        model_name="imported",
        project_id=project_id,
    )
    det.model_type = None
    det.filter_mode = "all"
    det.is_empty = not boxes
    det.empty_reason = "no_objects" if not boxes else None
    det.review_status = review_status

    item["detection_id"] = str(det.id)

    if boxes:
        repo.add_boxes(str(det.id), boxes)


def _merge_project_categories(db, project_id, categories: list[str]) -> None:
    """Ensure classes discovered in an imported dataset appear on the project."""
    if project_id is None or not categories:
        return
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        return
    merged = list(project.categories or [])
    for category in categories:
        if category not in merged:
            merged.append(category)
    project.categories = merged
