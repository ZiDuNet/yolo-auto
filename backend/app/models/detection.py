from __future__ import annotations

import enum
import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..core.database import Base


class ModelType(enum.StrEnum):
    jev = "jev"
    jev_sam2 = "jev+sam2"
    jev_sam3 = "jev+sam3"
    vlm = "vlm"
    vlm_sam2 = "vlm+sam2"
    yolo = "yolo"
    sam3 = "sam3"


class FilterMode(enum.StrEnum):
    best = "best"
    nms = "nms"
    all = "all"


class DetectionStatus(enum.StrEnum):
    completed = "completed"
    failed = "failed"


class ReviewStatus(enum.StrEnum):
    pending = "pending"
    accepted = "accepted"
    rejected = "rejected"


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True
    )
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    image_name: Mapped[str] = mapped_column(String(512), nullable=False)
    categories: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    model_name: Mapped[str] = mapped_column(String(256), default="Jev")
    model_type: Mapped[ModelType | None] = mapped_column(
        Enum(ModelType, values_callable=lambda x: [e.value for e in x]), nullable=True
    )
    image_width: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    elapsed_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    filter_mode: Mapped[FilterMode | None] = mapped_column(Enum(FilterMode), nullable=True)
    filter_nms_iou: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[DetectionStatus] = mapped_column(
        Enum(DetectionStatus),
        default=DetectionStatus.completed,
    )
    review_status: Mapped[ReviewStatus] = mapped_column(
        Enum(ReviewStatus),
        default=ReviewStatus.pending,
    )
    is_empty: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    empty_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
    )

    boxes: Mapped[list[DetectionBox]] = relationship(
        "DetectionBox",
        back_populates="detection",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_detections_created_at", "created_at"),
        Index("ix_detections_status", "status"),
        Index("ix_detections_project_id", "project_id"),
        Index("ix_detections_review_status", "review_status"),
        Index("ix_detections_is_empty", "is_empty"),
    )


class DetectionBox(Base):
    __tablename__ = "detection_boxes"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    detection_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("detections.id", ondelete="CASCADE"),
        nullable=False,
    )
    class_name: Mapped[str] = mapped_column(String(256), nullable=False)
    x1: Mapped[int] = mapped_column(Integer, nullable=False)
    y1: Mapped[int] = mapped_column(Integer, nullable=False)
    x2: Mapped[int] = mapped_column(Integer, nullable=False)
    y2: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    mask_polygon: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # OBB: rotation in degrees around the box centre; bbox stays the unrotated extent.
    angle: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Pose: [[x, y, v], ...] in image pixels; v = 0 missing / 1 occluded / 2 visible.
    keypoints: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
    )

    detection: Mapped[Detection] = relationship("Detection", back_populates="boxes")

    __table_args__ = (Index("ix_detection_boxes_detection_id", "detection_id"),)
