from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, field_validator

from .common import BaseSchema, _coerce_uuid


class AugmentOptions(BaseSchema):
    """Ultralytics augmentation knobs.

    Only explicitly provided keys are forwarded to ``model.train`` so that
    ultralytics defaults are preserved.
    """

    mosaic: float | None = None
    mixup: float | None = None
    degrees: float | None = None
    scale: float | None = None
    fliplr: float | None = None
    hsv_h: float | None = None
    hsv_s: float | None = None
    hsv_v: float | None = None


class TrainRequest(BaseSchema):
    project_id: str | None = None
    detection_ids: list[str] = Field(..., min_length=1)
    model_variant: str = Field(default="yolo26n")
    epochs: int = Field(default=100, ge=1, le=1000)
    imgsz: int = Field(default=640, ge=320, le=1920)
    batch: int = Field(
        default=16,
        ge=-1,
        le=128,
        description="-1 enables ultralytics auto-batch (GPU memory aware)",
    )
    train_ratio: float = Field(default=0.7, ge=0.1, le=1.0, description="training set ratio")
    val_ratio: float = Field(
        default=0.2, ge=0.0, le=0.9, description="validation set ratio (test = 1 - train - val)"
    )
    task_type: str = Field(
        default="detect",
        description="detect | segment | classify | pose | obb | reid",
    )
    framework: str = Field(default="ultralytics", description="ultralytics | dfine")
    resume: bool = Field(default=False, description="continue from weights/last.pt")
    save_period: int = Field(
        default=5,
        ge=-1,
        le=1000,
        description="checkpoint interval in epochs (-1 disables periodic saves)",
    )
    resume_job_id: str | None = Field(
        default=None,
        description="training job id whose last.pt should be resumed when resume=true",
    )
    augment: AugmentOptions | None = None


class RetrainRequest(BaseSchema):
    """Optional overrides for ``POST /train/jobs/{id}/retrain``."""

    epochs: int | None = Field(default=None, ge=1, le=1000)
    imgsz: int | None = Field(default=None, ge=320, le=1920)
    batch: int | None = Field(default=None, ge=-1, le=128)
    train_ratio: float | None = Field(default=None, ge=0.1, le=1.0)
    val_ratio: float | None = Field(default=None, ge=0.0, le=0.9)
    task_type: str | None = None
    framework: str | None = None
    resume: bool | None = None
    save_period: int | None = Field(default=None, ge=-1, le=1000)
    augment: AugmentOptions | None = None


class TrainingJobOut(BaseSchema):
    id: str
    project_id: str | None = None
    name: str | None = None
    model_variant: str
    epochs: int
    imgsz: int
    batch: int
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    task_type: str = "detect"
    framework: str = "ultralytics"
    detection_ids: list[str] = []
    class_map: dict | None = None
    status: str
    metrics: dict | None = None
    metrics_history: list | None = None
    options: dict | None = None
    job_id: str | None = Field(
        default=None,
        description="read-only id of the mirrored row in the unified jobs table",
    )
    model_path: str | None = None
    onnx_path: str | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}

    @field_validator("id", "project_id", mode="before")
    @classmethod
    def coerce_id(cls, v: Any) -> str | None:
        return _coerce_uuid(v) if v is not None else None


def training_job_out(job: Any) -> TrainingJobOut:
    """Serialise a TrainingJob and lift ``jobId`` out of its options blob."""
    out = TrainingJobOut.model_validate(job)
    options = job.options or {}
    if out.job_id is None:
        out.job_id = options.get("jobId")
    out.framework = options.get("framework") or "ultralytics"
    return out
