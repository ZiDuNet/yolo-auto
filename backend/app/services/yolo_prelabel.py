"""YOLO pre-annotation: resolve a local checkpoint and run box inference."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from sqlalchemy.orm import Session

from ..core.config import settings
from ..core.exceptions import InferenceError
from ..models.train import TrainingJob
from .trainer import predict_trained_model

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")


def _external_model_path(token: str) -> Path:
    return settings.project_root / "external_models" / f"{token}.pt"


def resolve_yolo_model(
    db: Session,
    *,
    job_id: str = "",
    token: str = "",
) -> tuple[str, str]:
    """Return ``(checkpoint_path, display_name)`` for a YOLO prelabel request."""
    clean_token = token.strip()
    if clean_token:
        if not _TOKEN_RE.fullmatch(clean_token):
            raise ValueError("Invalid uploaded YOLO model token")
        path = _external_model_path(clean_token)
        if not path.is_file():
            raise ValueError("Uploaded YOLO model was not found; please upload it again")
        return str(path), "YOLO · Uploaded .pt"

    clean_job_id = job_id.strip()
    if not clean_job_id:
        raise ValueError("Select a trained YOLO model or upload a .pt checkpoint")
    try:
        parsed_id = uuid.UUID(clean_job_id)
    except ValueError as exc:
        raise ValueError("Invalid training job id") from exc

    job = db.query(TrainingJob).filter(TrainingJob.id == parsed_id).first()
    if not job or not job.model_path:
        raise ValueError("Trained YOLO model not found")
    if job.status != "completed":
        raise ValueError("The selected training job has not completed")
    if not Path(job.model_path).is_file():
        raise ValueError("Trained YOLO checkpoint is missing on disk")

    label = job.name or job.model_variant or "trained"
    return job.model_path, f"YOLO · {label}"


def predict_boxes(
    image_path: str,
    *,
    model_path: str,
    categories: list[str],
    conf: float = 0.25,
    iou: float = 0.45,
) -> dict[str, Any]:
    """Run a YOLO checkpoint and optionally keep only requested class names."""
    checkpoint = Path(model_path)
    if not checkpoint.is_file():
        raise InferenceError("YOLO checkpoint is missing on disk")

    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        try:
            width, height = image.size
            result = predict_trained_model(
                str(checkpoint),
                image,
                device=settings.resolved_device,
                conf=conf,
                iou=iou,
            )
        finally:
            image.close()
    except InferenceError:
        raise
    except Exception as exc:
        logger.exception("YOLO pre-annotation failed")
        raise InferenceError(f"YOLO pre-annotation failed: {exc}") from exc

    boxes = list(result.get("boxes") or [])
    if categories:
        allowed = {name.strip().casefold() for name in categories if name.strip()}
        boxes = [
            box for box in boxes if str(box.get("class_name", "")).strip().casefold() in allowed
        ]

    return {
        "boxes": boxes,
        "img_w": int(result.get("image_width") or width),
        "img_h": int(result.get("image_height") or height),
    }
