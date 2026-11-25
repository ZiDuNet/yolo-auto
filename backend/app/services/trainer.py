"""YOLO training service.

Takes a set of detection records → assembles YOLO dataset → trains → exports model.
"""

from __future__ import annotations

import contextlib
import csv
import gc
import json
import logging
import math
import re
import shutil
import uuid as uuid_lib
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.config import settings
from . import yolo_format

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from ..models.detection import Detection

logger = logging.getLogger(__name__)


def _as_uuid(value: str | uuid_lib.UUID) -> uuid_lib.UUID:
    return value if isinstance(value, uuid_lib.UUID) else uuid_lib.UUID(str(value))


YOLO_SERIES = {
    "yolo26": {
        "label": "YOLOv26 (2026, latest)",
        "variants": {
            "yolo26n": "Nano (fastest)",
            "yolo26s": "Small",
            "yolo26m": "Medium",
            "yolo26l": "Large",
            "yolo26x": "XLarge (most accurate)",
        },
    },
    "yolo11": {
        "label": "YOLOv11 (2024, stable)",
        "variants": {
            "yolo11n": "Nano",
            "yolo11s": "Small",
            "yolo11m": "Medium",
            "yolo11l": "Large",
            "yolo11x": "XLarge",
        },
    },
    "yolov8": {
        "label": "YOLOv8 (2023, classic)",
        "variants": {
            "yolov8n": "Nano",
            "yolov8s": "Small",
            "yolov8m": "Medium",
            "yolov8l": "Large",
            "yolov8x": "XLarge",
        },
    },
    "yolov5": {
        "label": "YOLOv5 (legacy)",
        "variants": {
            "yolov5n": "Nano",
            "yolov5s": "Small",
            "yolov5m": "Medium",
            "yolov5l": "Large",
            "yolov5x": "XLarge",
        },
    },
}


_AUGMENT_RANGES: dict[str, tuple[float, float]] = {
    "mosaic": (0.0, 1.0),
    "mixup": (0.0, 1.0),
    "degrees": (0.0, 180.0),
    "scale": (0.0, 1.0),
    "fliplr": (0.0, 1.0),
    "hsv_h": (0.0, 1.0),
    "hsv_s": (0.0, 1.0),
    "hsv_v": (0.0, 1.0),
}

_METRIC_FIELDS = (
    "epoch",
    "box_loss",
    "cls_loss",
    "dfl_loss",
    "precision",
    "recall",
    "map50",
    "map50_95",
    "top1",
    "top5",
    "lr",
)

# Ultralytics renamed results.csv columns across versions and tasks (detect vs segment).
_METRIC_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "box_loss": ("train/box_loss", "box_loss", "val/box_loss"),
    "cls_loss": ("train/cls_loss", "cls_loss", "val/cls_loss"),
    "dfl_loss": ("train/dfl_loss", "dfl_loss", "val/dfl_loss"),
    "precision": (
        "metrics/precision(b)",
        "metrics/precision(m)",
        "metrics/precision(p)",
        "metrics/precision",
        "precision",
    ),
    "recall": (
        "metrics/recall(b)",
        "metrics/recall(m)",
        "metrics/recall(p)",
        "metrics/recall",
        "recall",
    ),
    "map50": (
        "metrics/map50(b)",
        "metrics/map50(m)",
        "metrics/map50(p)",
        "metrics/map50",
        "metrics/map_0.5",
        "map_0.5",
        "map50",
    ),
    "map50_95": (
        "metrics/map50-95(b)",
        "metrics/map50-95(m)",
        "metrics/map50-95(p)",
        "metrics/map50-95",
        "metrics/map_0.5:0.95",
        "map_0.5:0.95",
        "map50-95",
    ),
    "lr": ("lr/pg0", "lr/pg1", "lr", "learning_rate"),
    "top1": ("metrics/accuracy_top1", "accuracy_top1", "top1"),
    "top5": ("metrics/accuracy_top5", "accuracy_top5", "top5"),
}

_CLASSIFY_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_CLASSIFY_AUGMENT_KEYS = {"hsv_h", "hsv_s", "hsv_v", "fliplr", "scale", "degrees", "mixup"}
_DIR_UNSAFE = re.compile(r"[^\w.-]+", re.UNICODE)

MAX_METRICS_HISTORY = 1000


def validate_train_options(
    *,
    resume: bool = False,
    save_period: int = 5,
    augment: dict[str, Any] | None = None,
    batch: int | None = None,
) -> dict[str, Any]:
    """Validate and normalise training options.

    Raises ``ValueError`` with a user-facing message; the API layer turns this
    into HTTP 400. Only augmentation keys explicitly present in ``augment`` are
    returned so ultralytics defaults are never overwritten silently.
    """
    if isinstance(save_period, bool) or not isinstance(save_period, int):
        raise ValueError("save_period must be an integer")
    if save_period != -1 and not 1 <= save_period <= 1000:
        raise ValueError("save_period must be -1 (disabled) or between 1 and 1000")

    if batch is not None:
        if isinstance(batch, bool) or not isinstance(batch, int):
            raise ValueError("batch must be an integer")
        if batch == 0 or batch < -1 or batch > 4096:
            raise ValueError("batch must be -1 (auto) or a positive integer")

    normalised_augment: dict[str, float] = {}
    if augment is not None:
        if not isinstance(augment, dict):
            raise ValueError("augment must be an object")
        unknown = sorted(set(augment) - set(_AUGMENT_RANGES))
        if unknown:
            raise ValueError(f"Unknown augment key(s): {', '.join(unknown)}")
        for key, value in augment.items():
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"augment.{key} must be a number")
            low, high = _AUGMENT_RANGES[key]
            numeric = float(value)
            if not math.isfinite(numeric) or not low <= numeric <= high:
                raise ValueError(f"augment.{key} must be between {low:g} and {high:g}")
            normalised_augment[key] = numeric

    return {
        "resume": bool(resume),
        "save_period": int(save_period),
        "augment": normalised_augment,
    }


def find_last_checkpoint(work_dir: Path) -> Path | None:
    """Find an Ultralytics ``last.pt`` checkpoint inside a training directory."""
    work_dir = Path(work_dir)
    for candidate in (work_dir / "weights" / "last.pt", work_dir / "last.pt"):
        if candidate.is_file():
            return candidate

    try:
        found = [path for path in work_dir.rglob("last.pt") if path.is_file()]
    except OSError:
        return None
    if not found:
        return None
    found.sort(key=lambda path: (path.parent.name != "weights", -path.stat().st_mtime))
    return found[0]


def _resolve_resume_checkpoint(work_dir: Path, options: dict | None = None) -> Path | None:
    """Resolve the checkpoint to resume from (explicit path first, then work dir)."""
    resume_from = (options or {}).get("resumeFrom")
    if resume_from:
        candidate = Path(str(resume_from))
        if candidate.is_file():
            return candidate
    return find_last_checkpoint(work_dir)


def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _resolve_metric_columns(header: list[str]) -> dict[str, int]:
    normalised = {cell.strip().lower(): index for index, cell in enumerate(header) if cell.strip()}
    columns: dict[str, int] = {}
    epoch_index = normalised.get("epoch")
    if epoch_index is not None:
        columns["epoch"] = epoch_index
    for field, aliases in _METRIC_COLUMN_ALIASES.items():
        for alias in aliases:
            index = normalised.get(alias)
            if index is not None:
                columns[field] = index
                break
    return columns


def _parse_results_csv(path: Path) -> list[dict[str, Any]]:
    """Parse an Ultralytics ``results.csv`` into a chart-friendly history list."""
    path = Path(path)
    if not path.is_file():
        return []

    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return []

    columns = _resolve_metric_columns(rows[0])
    if not columns:
        return []

    history: list[dict[str, Any]] = []
    for fallback_epoch, row in enumerate(rows[1:], start=1):
        if not any(cell.strip() for cell in row):
            continue
        record: dict[str, Any] = {}
        for field in _METRIC_FIELDS:
            index = columns.get(field)
            if index is None and field in ("top1", "top5"):
                continue
            value = row[index] if index is not None and index < len(row) else ""
            if field == "epoch":
                parsed_epoch = _to_float(value)
                record["epoch"] = int(parsed_epoch) if parsed_epoch is not None else fallback_epoch
            else:
                record[field] = _to_float(value)
        history.append(record)

    return history[-MAX_METRICS_HISTORY:]


def _find_results_csv(save_dir: Path | None, work_dir: Path | None = None) -> Path | None:
    bases = [Path(base) for base in (save_dir, work_dir) if base is not None]
    for base in bases:
        candidate = base / "results.csv"
        if candidate.is_file():
            return candidate
    for base in bases:
        try:
            found = [path for path in base.rglob("results.csv") if path.is_file()]
        except OSError:
            continue
        if found:
            return max(found, key=lambda path: path.stat().st_mtime)
    return None


def collect_metrics_history(
    save_dir: Path | None, work_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Read the full per-epoch history from the run's ``results.csv``."""
    csv_path = _find_results_csv(save_dir, work_dir)
    return _parse_results_csv(csv_path) if csv_path is not None else []


def _empty_cuda_cache() -> None:
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    gc.collect()


def _train_with_oom_retry(
    model: Any,
    train_kwargs: dict[str, Any],
    *,
    initial_batch: int,
    max_retries: int = 3,
    on_retry: Any = None,
) -> tuple[Any, int, list[dict[str, Any]]]:
    """Call ``model.train`` and halve the batch on CUDA OOM, up to ``max_retries``."""
    batch = initial_batch
    retries: list[dict[str, Any]] = []

    while True:
        kwargs = {**train_kwargs, "batch": batch}
        try:
            return model.train(**kwargs), batch, retries
        except Exception as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if len(retries) >= max_retries:
                raise
            next_batch = 16 if batch <= 0 else max(1, batch // 2)
            if next_batch == batch:
                raise
            retries.append(
                {
                    "attempt": len(retries) + 1,
                    "from": batch,
                    "to": next_batch,
                    "error": str(exc)[:300],
                }
            )
            logger.warning(
                "CUDA OOM at batch=%s; retrying with batch=%s (%d/%d)",
                batch,
                next_batch,
                len(retries),
                max_retries,
            )
            _empty_cuda_cache()
            batch = next_batch
            if on_retry is not None:
                on_retry(retries, batch)


def sync_unified_job(
    db: Session,
    training_job: Any,
    *,
    status: str | None = None,
    progress: float | None = None,
    message: str | None = None,
    error: str | None = None,
    result: dict | None = None,
    stage: str | None = None,
    current: int | None = None,
    total: int | None = None,
    started: bool = False,
) -> bool:
    """Mirror training state into the unified ``jobs`` row (``kind="train"``).

    The unified job id lives in ``TrainingJob.options["jobId"]`` so no extra
    database column is required. Returns ``True`` when a row was updated.
    """
    if training_job is None:
        return False
    raw_job_id = (training_job.options or {}).get("jobId")
    if not raw_job_id:
        return False

    from ..models.job import Job
    from .jobs import publish

    try:
        unified = db.get(Job, _as_uuid(raw_job_id))
    except (ValueError, TypeError):
        return False
    if unified is None:
        return False

    now = datetime.now(UTC)
    if status:
        unified.status = status
    if (started or status == "running") and unified.started_at is None:
        unified.started_at = now
    if progress is not None:
        unified.progress = max(0.0, min(100.0, float(progress)))
    if message is not None:
        unified.message = message
    if stage is not None:
        unified.stage = stage
    if current is not None:
        unified.current = current
    if total is not None:
        unified.total = total
    if error is not None:
        unified.error = error[:2000]
    if result is not None:
        unified.result = result
    if status in ("succeeded", "failed", "canceled"):
        unified.finished_at = now
        if status == "succeeded":
            unified.progress = 100.0

    db.commit()
    publish(unified)
    return True


def _class_dirs(class_names: list[str]) -> dict[str, str]:
    """Map class names to unique, filesystem-safe directory names."""
    dirs: dict[str, str] = {}
    used: set[str] = set()
    for name in class_names:
        base = _DIR_UNSAFE.sub("_", name).strip("._") or "class"
        candidate = base
        suffix = 2
        while candidate.lower() in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate.lower())
        dirs[name] = candidate
    return dirs


def _write_classify_crop(
    src: Path, dst: Path, bbox: tuple[float, float, float, float] | None
) -> bool:
    """Write a full-image or bbox-cropped classification sample."""
    from PIL import Image

    try:
        with Image.open(src) as image:
            image = image.convert("RGB")
            if bbox is None:
                crop = image
            else:
                width, height = image.size
                left = max(0, min(width - 1, int(round(bbox[0]))))
                top = max(0, min(height - 1, int(round(bbox[1]))))
                right = max(left + 1, min(width, int(round(bbox[2]))))
                bottom = max(top + 1, min(height, int(round(bbox[3]))))
                if right - left < 2 or bottom - top < 2:
                    return False
                crop = image.crop((left, top, right, bottom))
            crop.save(dst, quality=95)
            return True
    except Exception:  # noqa: BLE001 - a broken image must not abort the build
        logger.debug("Failed to build classification sample from %s", src, exc_info=True)
        return False


def _build_classify_dataset(
    detection_ids: list[str],
    db: Session,
    work_dir: Path,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, dict[str, int], int, int, int]:
    """Build an ImageFolder dataset (``<split>/<class>/image.jpg``).

    Every annotated box becomes one crop labelled with its class; empty
    detections that carry a category contribute the whole image. Splits are
    grouped by detection so crops from the same image never leak across sets.
    """
    import random

    from ..models.detection import Detection
    from .yolo_format import _get_filtered_boxes

    random.seed(42)
    groups: list[tuple[str, Path, list[dict[str, Any]]]] = []
    class_order: list[str] = []

    for det_id in detection_ids:
        try:
            det_uuid = _as_uuid(det_id)
        except (ValueError, TypeError):
            continue
        det = db.query(Detection).filter(Detection.id == det_uuid).first()
        if not det or det.status != "completed":
            continue
        src = Path(det.image_path)
        if not src.exists():
            continue
        samples = [
            {
                "class_name": box["class_name"],
                "bbox": (box["x1"], box["y1"], box["x2"], box["y2"]),
            }
            for box in _get_filtered_boxes(det)
            if box.get("class_name")
        ]
        if not samples and getattr(det, "is_empty", False):
            categories = [name for name in (det.categories or []) if name]
            if categories:
                samples = [{"class_name": categories[0], "bbox": None}]
        if not samples:
            continue
        for sample in samples:
            if sample["class_name"] not in class_order:
                class_order.append(sample["class_name"])
        groups.append((str(det.id), src, samples))

    if not groups or not class_order:
        return 0, {}, 0, 0, 0

    dirs = _class_dirs(class_order)
    ordered_dirs = sorted(dirs.values())
    class_map = {name: ordered_dirs.index(dirs[name]) for name in class_order}

    random.shuffle(groups)
    total = len(groups)
    has_test = max(0.0, 1.0 - train_ratio - val_ratio) > 0
    train_end = max(1, int(total * train_ratio))
    val_end = max(train_end + 1, int(total * (train_ratio + val_ratio))) if has_test else total
    if val_end == train_end and total > 1:
        train_end = max(1, train_end - 1)
    if val_end == total and total > 1:
        train_end = max(1, total - 1)
        if not has_test:
            val_end = total

    splits = {"train": groups[:train_end], "val": groups[train_end:val_end]}
    if has_test:
        splits["test"] = groups[val_end:]

    counts = {"train": 0, "val": 0, "test": 0}
    for split, items in splits.items():
        for det_id, src, samples in items:
            suffix = src.suffix.lower() if src.suffix.lower() in _CLASSIFY_SUFFIXES else ".jpg"
            for index, sample in enumerate(samples):
                class_dir = work_dir / split / dirs[sample["class_name"]]
                class_dir.mkdir(parents=True, exist_ok=True)
                dst = class_dir / f"{det_id}_{index}{suffix}"
                if _write_classify_crop(src, dst, sample["bbox"]):
                    counts[split] += 1

    (work_dir / "class_map.json").write_text(
        json.dumps(
            {
                "classMap": class_map,
                "dirs": dirs,
                "dirNames": {index: name for name, index in class_map.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return (
        counts["train"] + counts["val"] + counts["test"],
        class_map,
        counts["train"],
        counts["val"],
        counts["test"],
    )


def _build_dataset(
    detection_ids: list[str],
    db: Session,
    work_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    task_type: str = "detect",
) -> tuple[int, dict[str, int], int, int, int]:
    """Copy images + write YOLO labels into train/val(/test) split.

    test = 1 - train_ratio - val_ratio. When test=0, only train/val are created.
    Returns (total_samples, class_map, train_count, val_count, test_count).
    """
    if task_type in ("classify", "reid"):
        return _build_classify_dataset(detection_ids, db, work_dir, train_ratio, val_ratio)

    import random

    from ..models.detection import Detection
    from .yolo_format import _get_filtered_boxes

    random.seed(42)

    test_ratio = max(0, 1.0 - train_ratio - val_ratio)
    has_test = test_ratio > 0

    subsets = ["images/train", "images/val", "labels/train", "labels/val"]
    if has_test:
        subsets += ["images/test", "labels/test"]
    for sub in subsets:
        (work_dir / sub).mkdir(parents=True, exist_ok=True)

    class_map: dict[str, int] = {}
    detections: list[Detection] = []

    for det_id in detection_ids:
        try:
            det_uuid = _as_uuid(det_id)
        except (ValueError, TypeError):
            continue
        det = db.query(Detection).filter(Detection.id == det_uuid).first()
        if not det or det.status != "completed":
            continue
        src = Path(det.image_path)
        if not src.exists():
            continue
        for box in _get_filtered_boxes(det):
            if task_type == "pose" and not box.get("keypoints"):
                continue
            if box["class_name"] not in class_map:
                class_map[box["class_name"]] = len(class_map)
        detections.append(det)

    if not detections:
        return 0, class_map, 0, 0, 0

    random.shuffle(detections)
    n = len(detections)
    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio))) if has_test else n
    # Ensure val has at least 1 image
    if val_end == train_end and n > 1:
        train_end = max(1, train_end - 1)
    if val_end == n and n > 1:
        train_end = max(1, n - 1)
        if not has_test:
            val_end = n
    train_dets = detections[:train_end]
    val_dets = detections[train_end:val_end]
    test_dets = detections[val_end:] if has_test else []

    def _write_set(dets: list[Detection], subset: str) -> int:
        fmt_fn = {
            "segment": yolo_format.detection_to_yolo_seg,
            "obb": yolo_format.detection_to_yolo_obb,
            "pose": yolo_format.detection_to_yolo_pose,
        }.get(task_type, yolo_format.detection_to_yolo)
        for det in dets:
            src = Path(det.image_path)
            dst_img = work_dir / "images" / subset / f"{det.id}{src.suffix}"
            shutil.copy2(src, dst_img)
            dst_lbl = work_dir / "labels" / subset / f"{det.id}.txt"
            dst_lbl.write_text(fmt_fn(det, class_map))
        return len(dets)

    train_n = _write_set(train_dets, "train")
    val_n = _write_set(val_dets, "val")
    test_n = _write_set(test_dets, "test") if has_test else 0
    return train_n + val_n + test_n, class_map, train_n, val_n, test_n


def _loss_value(loss_items: object | None) -> float:
    """Normalise Ultralytics loss tensor/dict/list variants to a float."""
    if hasattr(loss_items, "mean"):
        return float(loss_items.mean())
    if isinstance(loss_items, dict) and loss_items:
        return float(sum(float(v) for v in loss_items.values()) / len(loss_items))
    if isinstance(loss_items, (list, tuple)) and loss_items:
        return float(sum(float(v) for v in loss_items) / len(loss_items))
    return 0.0


def _metrics_dict(metrics_obj: object | None) -> dict[str, float]:
    """Return Ultralytics metrics without touching removed DetMetrics.results."""
    if metrics_obj is None:
        return {}

    results_dict = getattr(metrics_obj, "results_dict", None)
    if isinstance(results_dict, dict):
        return results_dict

    if isinstance(metrics_obj, dict):
        return metrics_obj

    mean_results = getattr(metrics_obj, "mean_results", None)
    keys = getattr(metrics_obj, "keys", None)
    if callable(mean_results) and isinstance(keys, list):
        try:
            return dict(zip(keys, mean_results(), strict=False))
        except (TypeError, ValueError):
            return {}

    return {}


def _training_metrics(
    metrics_obj: object | None,
    sample_count: int,
    class_map: dict[str, int],
    task_type: str = "detect",
) -> dict:
    rd = _metrics_dict(metrics_obj)

    def pick(*keys: str) -> float:
        for key in keys:
            if key in rd:
                return float(rd[key])
        return 0.0

    if task_type in ("classify", "reid"):
        return {
            "top1": pick("metrics/accuracy_top1", "accuracy_top1", "top1"),
            "top5": pick("metrics/accuracy_top5", "accuracy_top5", "top5"),
            "num_samples": sample_count,
            "num_classes": len(class_map),
            "class_map": {v: k for k, v in class_map.items()},
            "task": "reid" if task_type == "reid" else "classify",
        }

    return {
        "mAP50": pick("metrics/mAP50(B)", "metrics/mAP50(M)", "metrics/mAP50(P)", "metrics/mAP50"),
        "mAP50-95": pick(
            "metrics/mAP50-95(B)",
            "metrics/mAP50-95(M)",
            "metrics/mAP50-95(P)",
            "metrics/mAP50-95",
        ),
        "precision": pick(
            "metrics/precision(B)",
            "metrics/precision(M)",
            "metrics/precision(P)",
            "metrics/precision",
        ),
        "recall": pick(
            "metrics/recall(B)",
            "metrics/recall(M)",
            "metrics/recall(P)",
            "metrics/recall",
        ),
        "num_samples": sample_count,
        "num_classes": len(class_map),
        "class_map": {v: k for k, v in class_map.items()},
    }


def _write_data_yaml(
    work_dir: Path,
    class_map: dict[str, int],
    *,
    task_type: str = "detect",
    kpt_shape: tuple[int, int] | None = None,
) -> Path:
    """Write a YOLO data.yaml."""
    names = {v: k for k, v in sorted(class_map.items(), key=lambda x: x[1])}
    extra = ""
    if task_type == "pose" and kpt_shape is not None:
        extra += f"kpt_shape: [{kpt_shape[0]}, {kpt_shape[1]}]\n"
    yaml_path = work_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {work_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(names)}\n"
        f"names: {json.dumps(names)}\n" + extra,
        encoding="utf-8",
    )
    return yaml_path


def _write_classify_yaml(work_dir: Path, class_map: dict[str, int]) -> Path:
    """Write an ultralytics classification data.yaml (root + train/val folders)."""
    names = {v: k for k, v in sorted(class_map.items(), key=lambda item: item[1])}
    yaml_path = work_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {work_dir.as_posix()}\n"
        f"train: train\n"
        f"val: val\n"
        f"nc: {len(names)}\n"
        f"names: {json.dumps(names, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    return yaml_path


def _resolve_classify_weights(pretrained_dir: Path, model_variant: str) -> Path:
    """Find an ultralytics ``-cls`` checkpoint, falling back to yolo11n-cls."""
    candidates = [
        pretrained_dir / f"{model_variant}-cls.pt",
        pretrained_dir / "yolo11n-cls.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    # Fall back to the canonical asset name so Ultralytics can download it.
    logger.warning("No local -cls checkpoint found, falling back to yolo11n-cls.pt download")
    return Path("yolo11n-cls.pt")


def _resolve_task_weights(pretrained_dir: Path, model_variant: str, task_type: str) -> Path:
    """Resolve a task-specific ultralytics checkpoint with sensible fallbacks."""
    if task_type in ("classify", "reid"):
        return _resolve_classify_weights(pretrained_dir, model_variant)
    if task_type in ("pose", "obb"):
        candidates = [
            pretrained_dir / f"{model_variant}-{task_type}.pt",
            pretrained_dir / f"yolo11n-{task_type}.pt",
        ]
        for path in candidates:
            if path.is_file():
                return path
        logger.warning(
            "No local -%s checkpoint found, falling back to yolo11n-%s.pt download",
            task_type,
            task_type,
        )
        return Path(f"yolo11n-{task_type}.pt")
    return pretrained_dir / f"{model_variant}.pt"


def _write_model_info(
    path: Path,
    *,
    task_type: str,
    class_map: dict[str, int],
    imgsz: int,
    metrics: dict,
    model_variant: str,
    kpt_shape: tuple[int, int] | None = None,
) -> Path:
    """Write a portable model_info.json next to the exported ONNX model."""
    names = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]
    doc = {
        "format": "onnx",
        "task": task_type,
        "framework": "ultralytics",
        "modelVariant": model_variant,
        "classes": names,
        "classCount": len(names),
        "inputSize": [imgsz, imgsz],
        "inputShape": [1, 3, imgsz, imgsz],
        "inputSizeText": f"{imgsz}x{imgsz}",
        "mean": [0, 0, 0],
        "std": [255, 255, 255],
        "layout": "nchw",
        "preprocess": "letterbox",
        "metrics": metrics,
        "generatedAt": datetime.now(UTC).isoformat(),
        "generator": "ChaoXi Foundry trainer",
    }
    if kpt_shape is not None:
        doc["kptShape"] = [kpt_shape[0], kpt_shape[1]]
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _pose_kpt_shape(detection_ids: list[str], db: Session) -> tuple[int, int] | None:
    """Return ``(kpt_count, 3)`` for a pose dataset, validating consistency."""
    from ..models.detection import Detection
    from .yolo_format import _get_filtered_boxes

    counts: set[int] = set()
    for det_id in detection_ids:
        try:
            det_uuid = _as_uuid(det_id)
        except (ValueError, TypeError):
            continue
        det = db.query(Detection).filter(Detection.id == det_uuid).first()
        if not det:
            continue
        for box in _get_filtered_boxes(det):
            keypoints = box.get("keypoints")
            if keypoints:
                counts.add(len(keypoints))
    if not counts:
        return None
    if len(counts) > 1:
        raise ValueError(
            "姿态训练要求所有标注的关键点数量一致；当前存在 "
            + " / ".join(str(count) for count in sorted(counts))
            + " 个关键点"
        )
    return counts.pop(), 3


def run_training(
    *,
    job_id: str,
    detection_ids: list[str],
    db: Session,
    model_variant: str = "yolo26n",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    task_type: str = "detect",
    options: dict[str, Any] | None = None,
) -> str:
    """Run YOLO training synchronously. Returns the path to the trained model.

    Call this inside a background thread or task queue.

    ``options`` carries the extended training switches:

    - ``resume``: continue from ``weights/last.pt`` instead of starting over
    - ``resumeFrom``: explicit checkpoint path (used by the retrain endpoint)
    - ``save_period``: ultralytics checkpoint interval (default 5)
    - ``augment``: only explicitly provided ultralytics augmentation keys
    - ``jobId``: id of the mirrored row in the unified ``jobs`` table
    """
    provided_options = dict(options or {})
    options = dict(provided_options)
    resume = bool(options.get("resume", False))
    save_period = int(options.get("save_period", 5))
    augment = dict(options.get("augment") or {})
    try:
        validate_train_options(
            resume=resume,
            save_period=save_period,
            augment=augment,
            batch=batch,
        )
    except ValueError as exc:
        raise ValueError(f"Invalid training options: {exc}") from exc
    options.update({"resume": resume, "save_period": save_period, "augment": augment})

    framework = str(options.get("framework") or "ultralytics").strip().lower()
    if framework not in ("ultralytics", "dfine"):
        raise ValueError("framework must be 'ultralytics' or 'dfine'")
    options["framework"] = framework

    from ..models.train import TrainingJob

    job = (
        db.query(TrainingJob).filter(TrainingJob.id == _as_uuid(job_id)).first()
        if db is not None
        else None
    )
    if job is not None:
        # Keep persisted-only keys such as ``jobId`` when callers omit them.
        for key, value in dict(job.options or {}).items():
            if key not in provided_options:
                options[key] = value

    if framework == "dfine":
        if task_type != "detect":
            raise ValueError("D-FINE 仅支持 detect 任务")
        if resume:
            raise ValueError("D-FINE 暂不支持断点续训（resume）")
        if db is None:
            raise ValueError("D-FINE 训练需要数据库会话")
        from .trainers.dfine_trainer import run_dfine_training

        options.setdefault("modelVariant", model_variant)
        return run_dfine_training(
            job_id=job_id,
            detection_ids=detection_ids,
            db=db,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            options=options,
        )

    work_dir = settings.project_root / "training_runs" / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    models_dir = settings.project_root / "trained_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    resume_checkpoint: Path | None = None
    kpt_shape: tuple[int, int] | None = None
    if resume:
        resume_checkpoint = _resolve_resume_checkpoint(work_dir, options)
        if resume_checkpoint is None:
            raise ValueError(
                "Resume requested but no checkpoint found: expected "
                f"{work_dir / 'weights' / 'last.pt'} or {work_dir / 'last.pt'}; "
                "train a first run before resuming"
            )

    if resume:
        class_map = dict(job.class_map or {}) if job else {}
        if not class_map:
            raise ValueError("Resume requested but the training job has no class map")
        previous_metrics = (job.metrics or {}) if job else {}
        sample_count = int(previous_metrics.get("num_samples", 0)) or len(detection_ids)
        train_n = val_n = test_n = 0
        logger.info("Resuming training %s from %s", job_id, resume_checkpoint)
    else:
        # 1. Build dataset with train/val(/test) split
        sample_count, class_map, train_n, val_n, test_n = _build_dataset(
            detection_ids,
            db,
            work_dir,
            train_ratio,
            val_ratio,
            task_type,
        )
        if sample_count == 0:
            raise ValueError("No valid training samples found")
        if len(class_map) == 0:
            raise ValueError("No classes found in training data")
        if task_type in ("classify", "reid") and (train_n == 0 or val_n == 0):
            raise ValueError(
                "分类训练至少需要 2 张可切分的图片（train/val 各至少 1 张）；"
                "请增加标注图片，或降低测试集比例"
            )

        kpt_shape = _pose_kpt_shape(detection_ids, db) if task_type == "pose" else None
        if task_type == "pose" and kpt_shape is None:
            raise ValueError("姿态训练需要至少一个带关键点的标注框")

        if task_type in ("classify", "reid"):
            _write_classify_yaml(work_dir, class_map)
        else:
            _write_data_yaml(work_dir, class_map, task_type=task_type, kpt_shape=kpt_shape)
        options["kptShape"] = list(kpt_shape) if kpt_shape else None
        parts = [f"{train_n} train / {val_n} val"]
        if test_n > 0:
            parts.append(f"{test_n} test")
        logger.info(
            "Training dataset built: %d samples (%s), %d classes → %s",
            sample_count,
            " / ".join(parts),
            len(class_map),
            work_dir,
        )

    # 2. Train — with progress tracking
    progress_file = work_dir / "progress.json"

    def on_fit_epoch_end(trainer):
        """Callback: write progress and persist per-epoch metrics after each epoch."""
        total_epochs = int(getattr(trainer, "epochs", epochs) or epochs)
        current_epoch = min(int(getattr(trainer, "epoch", 0)) + 1, total_epochs)
        data = {
            "epoch": current_epoch,
            "totalEpochs": total_epochs,
            "loss": _loss_value(getattr(trainer, "loss_items", None)),
        }
        trainer_metrics = getattr(trainer, "metrics", None)
        if trainer_metrics:
            rd = _metrics_dict(trainer_metrics)
            data["mAP50"] = float(rd.get("metrics/mAP50(B)", rd.get("metrics/mAP50(P)", 0)))
            data["mAP50_95"] = float(
                rd.get("metrics/mAP50-95(B)", rd.get("metrics/mAP50-95(P)", 0))
            )
            if task_type in ("classify", "reid"):
                data["top1"] = float(
                    rd.get("metrics/accuracy_top1", rd.get("accuracy_top1", 0)) or 0
                )
        progress_file.write_text(json.dumps(data))

        if job is None:
            return
        try:
            trainer_save_dir = getattr(trainer, "save_dir", None) or work_dir
            history = collect_metrics_history(Path(trainer_save_dir), work_dir)
            if history:
                job.metrics_history = history
            trainer_batch = getattr(trainer, "batch_size", None)
            if trainer_batch:
                options["effectiveBatch"] = int(trainer_batch)
            job.options = dict(options)
            synced = sync_unified_job(
                db,
                job,
                status="running",
                progress=current_epoch / total_epochs * 100 if total_epochs else None,
                current=current_epoch,
                total=total_epochs,
                message=f"epoch {current_epoch}/{total_epochs}",
            )
            if not synced:
                db.commit()
        except Exception:
            logger.debug("Failed to persist epoch metrics", exc_info=True)

    pretrained_dir = settings.project_root / "pretrained"
    pretrained_dir.mkdir(exist_ok=True)

    from ultralytics import YOLO

    if resume_checkpoint is not None:
        model = YOLO(str(resume_checkpoint))
        checkpoint = getattr(model, "ckpt", None) or {}
        if not (
            isinstance(checkpoint, dict)
            and checkpoint.get("epoch", -1) >= 0
            and checkpoint.get("optimizer") is not None
        ):
            raise ValueError(
                f"Checkpoint {resume_checkpoint} is not a resumable training checkpoint "
                "(missing epoch/optimizer state)"
            )
        train_kwargs: dict[str, Any] = {
            "resume": True,
            "device": settings.resolved_device,
            "save_period": save_period,
        }
    else:
        model = YOLO(str(_resolve_task_weights(pretrained_dir, model_variant, task_type)))
        train_kwargs = {
            "data": str(work_dir / "data.yaml"),
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": settings.resolved_device,
            "verbose": False,
            "save_period": save_period,
            "project": str(work_dir / "runs"),
            "name": "train",
            "exist_ok": True,
        }
        if task_type in ("classify", "reid"):
            train_kwargs.update(
                {key: value for key, value in augment.items() if key in _CLASSIFY_AUGMENT_KEYS}
            )
        else:
            train_kwargs.update(augment)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    # Write initial progress
    progress_file.write_text(json.dumps({"epoch": 0, "totalEpochs": epochs, "loss": 0}))

    def on_oom_retry(retries: list[dict[str, Any]], next_batch: int) -> None:
        options["oomRetries"] = [dict(item) for item in retries]
        options["effectiveBatch"] = next_batch
        if job is None:
            return
        job.options = dict(options)
        try:
            synced = sync_unified_job(
                db,
                job,
                status="running",
                message=f"CUDA OOM，batch 降为 {next_batch} 后重试",
            )
            if not synced:
                db.commit()
        except Exception:
            logger.debug("Failed to persist OOM retry", exc_info=True)

    try:
        results, effective_batch, oom_retries = _train_with_oom_retry(
            model,
            train_kwargs,
            initial_batch=batch,
            max_retries=3,
            on_retry=on_oom_retry,
        )
    except AssertionError as exc:
        if resume_checkpoint is not None and "nothing to resume" in str(exc).lower():
            raise ValueError(
                f"Checkpoint {resume_checkpoint} has already finished its configured epochs; "
                "start a new run instead of resuming"
            ) from exc
        raise
    options["effectiveBatch"] = int(effective_batch)
    if oom_retries:
        options["oomRetries"] = oom_retries

    # 3. Copy training artifacts (charts + model) to our directories
    run_dir = Path(results.save_dir)
    weights_src = run_dir / "weights" / "best.pt"
    if not weights_src.exists():
        weights_src = run_dir / "weights" / "last.pt"
    if not weights_src.exists():
        raise FileNotFoundError(f"Training finished but no weights were written under {run_dir}")
    output_path = models_dir / f"{job_id}.pt"
    shutil.copy2(weights_src, output_path)

    # Copy chart images
    for chart in run_dir.glob("*.png"):
        shutil.copy2(chart, work_dir / chart.name)

    # 4. Export ONNX
    onnx_path = models_dir / f"{job_id}.onnx"
    try:
        model.export(format="onnx", imgsz=imgsz, half=False)
        # Ultralytics saves onnx next to the pt file
        onnx_src = run_dir / "weights" / "best.onnx"
        if onnx_src.exists():
            shutil.copy2(onnx_src, onnx_path)
            logger.info("ONNX exported: %s", onnx_path)
    except Exception:
        logger.warning("ONNX export failed, continuing", exc_info=True)

    # 4. Collect metrics
    metrics = _training_metrics(results, sample_count, class_map, task_type)
    history = collect_metrics_history(run_dir, work_dir)

    model_info_path: Path | None = None
    if onnx_path.exists():
        try:
            model_info_path = _write_model_info(
                models_dir / f"{job_id}_model_info.json",
                task_type=task_type,
                class_map=class_map,
                imgsz=imgsz,
                metrics=metrics,
                model_variant=model_variant,
                kpt_shape=kpt_shape if task_type == "pose" else None,
            )
            options["modelInfoPath"] = str(model_info_path)
        except Exception:  # noqa: BLE001 - model_info is optional metadata
            logger.warning("Failed to write model_info.json", exc_info=True)

    # 5. Update DB
    if job:
        job.status = "completed"
        job.metrics = metrics
        job.class_map = class_map
        if history:
            job.metrics_history = history
        job.options = dict(options)
        job.model_path = str(output_path)
        job.onnx_path = str(onnx_path) if onnx_path.exists() else None
        job.completed_at = datetime.now(UTC)
        db.commit()
        try:
            sync_unified_job(
                db,
                job,
                status="succeeded",
                progress=100.0,
                message="训练完成",
                stage="completed",
                result={
                    "trainingJobId": job_id,
                    "modelPath": str(output_path),
                    "onnxPath": str(onnx_path) if onnx_path.exists() else None,
                    "modelInfoPath": str(model_info_path) if model_info_path else None,
                    "metrics": metrics,
                },
            )
        except Exception:
            logger.warning("Failed to sync unified job on completion", exc_info=True)

    logger.info("Training completed: %s → %s", job_id, output_path)
    return str(output_path)


# Model cache — avoid reloading YOLO for every frame
_model_cache: dict[str, object] = {}


def _get_model(model_path: str, device: str) -> object:
    # Device is part of the cache key so a CPU/GPU switch loads a fresh model.
    cache_key = f"{model_path}::{device}"
    if cache_key in _model_cache:
        val = _model_cache.pop(cache_key)
        _model_cache[cache_key] = val
    else:
        if len(_model_cache) >= 3:
            oldest = next(iter(_model_cache))
            logger.info("Evicting YOLO model from cache (limit reached): %s", oldest)
            _model_cache.pop(oldest)

        from ultralytics import YOLO

        logger.info("Loading YOLO model: %s (device=%s)", model_path, device)
        _model_cache[cache_key] = YOLO(model_path)
    return _model_cache[cache_key]


def predict_trained_model(
    model_path: str,
    image_source: Any,
    *,
    device: str = "cpu",
    conf: float = 0.25,
    iou: float = 0.45,
) -> dict:
    """Run inference with a trained YOLO model.

    Returns:
        dict with keys: image_width, image_height, task, boxes
        boxes is a list of dicts with: class_name, confidence, x1, y1, x2, y2
        plus ``angle`` for OBB and ``keypoints`` for pose models.
    """
    model = _get_model(model_path, device)
    results = model.predict(
        image_source, device=device, imgsz=640, conf=conf, iou=iou, verbose=False
    )

    boxes_out: list[dict] = []
    task = getattr(model, "task", None) or "detect"
    if results and getattr(results[0], "obb", None) is not None:
        r = results[0]
        obb = r.obb
        for i in range(len(obb)):
            x1, y1, x2, y2 = obb.xyxy[i].tolist()
            cx, cy, width, height, rotation = obb.xywhr[i].tolist()
            conf_val = float(obb.conf[i])
            cls_id = int(obb.cls[i])
            cls_name = r.names.get(cls_id, str(cls_id)) if r.names else str(cls_id)
            boxes_out.append(
                {
                    "class_name": cls_name,
                    "confidence": round(conf_val, 4),
                    "x1": int(round(cx - width / 2)),
                    "y1": int(round(cy - height / 2)),
                    "x2": int(round(cx + width / 2)),
                    "y2": int(round(cy + height / 2)),
                    "angle": round(math.degrees(float(rotation)), 3),
                    "bounds": [int(x1), int(y1), int(x2), int(y2)],
                }
            )
        task = "obb"
    elif results and results[0].boxes is not None:
        r = results[0]
        pose_keypoints = getattr(r, "keypoints", None)
        for i in range(len(r.boxes)):
            x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
            conf_val = float(r.boxes.conf[i])
            cls_id = int(r.boxes.cls[i])
            cls_name = r.names.get(cls_id, str(cls_id)) if r.names else str(cls_id)
            item: dict[str, Any] = {
                "class_name": cls_name,
                "confidence": round(conf_val, 4),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            }
            if pose_keypoints is not None and i < len(pose_keypoints.xy):
                xy = pose_keypoints.xy[i].tolist()
                conf = (
                    pose_keypoints.conf[i].tolist()
                    if getattr(pose_keypoints, "conf", None) is not None
                    else [1.0] * len(xy)
                )
                item["keypoints"] = [
                    [
                        round(float(point[0]), 2),
                        round(float(point[1]), 2),
                        2
                        if float(conf[index] or 0) >= 0.5
                        else (1 if float(conf[index] or 0) > 0 else 0),
                    ]
                    for index, point in enumerate(xy)
                ]
                task = "pose"
            boxes_out.append(item)

    w, h = 0, 0
    if results:
        shape = results[0].orig_shape
        h, w = shape if shape else (0, 0)

    return {"image_width": w, "image_height": h, "boxes": boxes_out, "task": task}


def run_training_safe(
    job_id: str,
    detection_ids: list[str],
    model_variant: str,
    epochs: int,
    imgsz: int,
    batch: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    task_type: str = "detect",
    options: dict[str, Any] | None = None,
) -> None:
    """Run training in background, updating DB status on completion/failure."""
    from ..core.database import SessionLocal
    from ..models.train import TrainingJob

    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.id == _as_uuid(job_id)).first()
        if job:
            job.status = "running"
            db.commit()
            try:
                sync_unified_job(db, job, status="running", progress=0, message="训练中")
            except Exception:
                logger.warning("Failed to sync unified job on start", exc_info=True)

        run_training(
            job_id=job_id,
            detection_ids=detection_ids,
            db=db,
            model_variant=model_variant,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            task_type=task_type,
            options=options,
        )
    except Exception as exc:
        logger.exception("Training job %s failed", job_id)
        try:
            job = db.query(TrainingJob).filter(TrainingJob.id == _as_uuid(job_id)).first()
            if job:
                job.status = "failed"
                job.error_message = str(exc)[:1000]
                db.commit()
                try:
                    sync_unified_job(
                        db,
                        job,
                        status="failed",
                        message="训练失败",
                        stage="failed",
                        error=str(exc)[:1000],
                    )
                except Exception:
                    logger.warning("Failed to sync unified job on failure", exc_info=True)
        except Exception:
            logger.exception("Failed to update job status")
    finally:
        with contextlib.suppress(Exception):
            db.close()
