from __future__ import annotations

import io
import json
import uuid
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

from .coco_format import export_coco_json
from .createml_format import export_createml_json
from .export_ops import build_split_zip, items_from_detections
from .voc_format import detection_to_voc
from .yolo_format import (
    detection_to_yolo,
    detection_to_yolo_obb,
    detection_to_yolo_pose,
    detection_to_yolo_seg,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from ..models.detection import Detection

FORMAT_LABELS = {
    "yolo": "YOLO",
    "yolo-seg": "YOLO Segmentation",
    "yolo-obb": "YOLO OBB",
    "yolo-pose": "YOLO Pose",
    "coco": "COCO JSON",
    "voc": "Pascal VOC",
    "createml": "CreateML JSON",
}


def export_single(db: Session, detection_id: str) -> tuple[str, str]:
    """Return (yolo_content, image_name) for a single detection."""
    from ..models.detection import Detection

    det = db.query(Detection).filter(Detection.id == detection_id).first()
    if not det:
        raise ValueError(f"Detection not found: {detection_id}")

    class_map = _build_class_map([det])
    return detection_to_yolo(det, class_map), det.image_name


def export_single_zip(db: Session, detection_id: str, format: str = "yolo") -> bytes:
    """Export a single detection as a zip in the requested format."""
    return export_batch(db, [detection_id], format=format)


def export_batch(
    db: Session,
    detection_ids: list[str],
    format: str = "yolo",
    *,
    split: dict | list | tuple | None = None,
    seed: int = 42,
    allow_empty: bool = False,
    oob_policy: str = "clip",
    exclude_empty: bool = False,
) -> bytes:
    """Export multiple detections as a zip file in the requested format."""
    from ..models.detection import Detection

    dets: list[Detection] = []
    for det_id in detection_ids:
        detection_uuid = det_id if isinstance(det_id, uuid.UUID) else uuid.UUID(str(det_id))
        det = db.query(Detection).filter(Detection.id == detection_uuid).first()
        if det:
            dets.append(det)
    if exclude_empty:
        dets = [det for det in dets if not det.is_empty]
    if not dets:
        raise ValueError("No detections available for export")

    return _export_detections(
        dets,
        format,
        split=split,
        seed=seed,
        allow_empty=allow_empty,
        oob_policy=oob_policy,
        exclude_empty=exclude_empty,
    )


def export_all(
    db: Session,
    format: str = "yolo",
    project_id=None,
    *,
    split: dict | list | tuple | None = None,
    seed: int = 42,
    allow_empty: bool = False,
    oob_policy: str = "clip",
    exclude_empty: bool = False,
) -> bytes:
    """Export saved detections as a zip file in the requested format."""
    from ..models.detection import Detection

    q = db.query(Detection)
    if project_id is not None:
        q = q.filter(Detection.project_id == project_id)
    dets: list[Detection] = q.order_by(Detection.created_at.asc()).all()
    if exclude_empty:
        dets = [det for det in dets if not det.is_empty]
    if not dets:
        raise ValueError("No detections available for export")

    return _export_detections(
        dets,
        format,
        split=split,
        seed=seed,
        allow_empty=allow_empty,
        oob_policy=oob_policy,
        exclude_empty=exclude_empty,
    )


def _export_detections(
    dets: list[Detection],
    format: str,
    *,
    split: dict | list | tuple | None = None,
    seed: int = 42,
    allow_empty: bool = False,
    oob_policy: str = "clip",
    exclude_empty: bool = False,
) -> bytes:
    if exclude_empty:
        dets = [det for det in dets if not det.is_empty]
    if not dets:
        raise ValueError("No detections available for export")

    unified_map = _build_class_map(dets)

    if format == "yolo":
        if split is not None:
            return build_split_zip(
                items_from_detections(dets),
                ratios=split,
                seed=seed,
                allow_empty=allow_empty,
                oob_policy=oob_policy,
            )
        return _export_yolo(dets, unified_map)
    if format == "yolo-seg":
        if split is not None:
            return build_split_zip(
                items_from_detections(dets),
                ratios=split,
                seed=seed,
                allow_empty=allow_empty,
                oob_policy=oob_policy,
                seg_mode=True,
            )
        return _export_yolo(dets, unified_map, seg_mode=True)
    if format == "yolo-obb":
        if split is not None:
            return build_split_zip(
                items_from_detections(dets),
                ratios=split,
                seed=seed,
                allow_empty=allow_empty,
                oob_policy=oob_policy,
                label_mode="obb",
            )
        return _export_yolo(dets, unified_map, label_mode="obb")
    if format == "yolo-pose":
        if split is not None:
            return build_split_zip(
                items_from_detections(dets),
                ratios=split,
                seed=seed,
                allow_empty=allow_empty,
                oob_policy=oob_policy,
                label_mode="pose",
            )
        return _export_yolo(dets, unified_map, label_mode="pose")
    if format == "coco":
        return _export_coco(dets, unified_map)
    if format == "voc":
        return _export_voc(dets, unified_map)
    if format == "createml":
        return _export_createml(dets, unified_map)
    raise ValueError(f"Unsupported format: {format}. Supported: {list(FORMAT_LABELS)}")


def _export_yolo(
    dets: list[Detection],
    unified_map: dict[str, int],
    seg_mode: bool = False,
    label_mode: str | None = None,
) -> bytes:
    from .yolo_format import _get_filtered_boxes

    mode = label_mode or ("seg" if seg_mode else "detect")
    fmt_fn = {
        "detect": detection_to_yolo,
        "seg": detection_to_yolo_seg,
        "obb": detection_to_yolo_obb,
        "pose": detection_to_yolo_pose,
    }[mode]
    label_dir = "labels"
    buf = io.BytesIO()
    seen_names: dict[str, int] = {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for det in dets:
            base = _unique_base(det, seen_names)
            zf.writestr(f"{label_dir}/{base}.txt", fmt_fn(det, unified_map))
            zf.write(det.image_path, f"images/{base}{Path(det.image_name).suffix}")
        names = {i: name for name, i in sorted(unified_map.items(), key=lambda x: x[1])}
        yaml_text = f"nc: {len(names)}\nnames: {json.dumps(names)}\n"
        if mode == "pose":
            kpt_count = max(
                (
                    len(box["keypoints"])
                    for det in dets
                    for box in _get_filtered_boxes(det)
                    if box.get("keypoints")
                ),
                default=0,
            )
            if kpt_count:
                yaml_text += f"kpt_shape: [{kpt_count}, 3]\n"
        zf.writestr("data.yaml", yaml_text)
    buf.seek(0)
    return buf.getvalue()


def _export_coco(dets: list[Detection], unified_map: dict[str, int]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("annotations.json", export_coco_json(dets, unified_map))
    buf.seek(0)
    return buf.getvalue()


def _export_voc(dets: list[Detection], unified_map: dict[str, int]) -> bytes:
    buf = io.BytesIO()
    seen_names: dict[str, int] = {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for det in dets:
            base = _unique_base(det, seen_names)
            zf.writestr(f"{base}.xml", detection_to_voc(det, unified_map))
    buf.seek(0)
    return buf.getvalue()


def _export_createml(dets: list[Detection], unified_map: dict[str, int]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("annotations.json", export_createml_json(dets, unified_map))
    buf.seek(0)
    return buf.getvalue()


def _unique_base(det: Detection, seen_names: dict[str, int]) -> str:
    base = Path(det.image_name).stem or str(uuid.uuid4())[:8]
    if base in seen_names:
        seen_names[base] += 1
        base = f"{base}_{seen_names[base]}"
    else:
        seen_names[base] = 1
    return base


def _build_class_map(detections: list[Detection]) -> dict[str, int]:
    """Build a unified class_name → class_id mapping across all given detections."""
    from .yolo_format import _get_filtered_boxes

    class_map: dict[str, int] = {}
    for det in detections:
        for box in _get_filtered_boxes(det):
            if box["class_name"] not in class_map:
                class_map[box["class_name"]] = len(class_map)
    return class_map
