from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, field_validator

from ..models.detection import DetectionStatus, FilterMode, ReviewStatus
from .common import BaseSchema, _coerce_uuid


class DetectionParams(BaseSchema):
    use_vlm: bool = False
    model_provider: str = ""
    disable_thinking: bool = True
    extra_state: dict | list | str | None = None
    extra_instructions: str = ""
    category_instructions: dict[str, str] | None = None
    prompt_template: str = ""
    use_sam2: bool = False
    use_sam3: bool = False
    sam2_score_threshold: float = 0.0
    sam3_text: str = ""
    use_sam3_seg: bool = True
    sam3_threshold: float = 0.5
    sam3_mask_threshold: float = 0.5


class DetectionBoxOut(BaseSchema):
    id: str
    class_name: str
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float | None = None
    mask_polygon: list | None = None
    angle: float | None = None
    keypoints: list | None = None

    model_config = {"from_attributes": True}

    @field_validator("id", mode="before")
    @classmethod
    def coerce_id(cls, v: Any) -> str:
        return _coerce_uuid(v)


class DetectionBoxItem(BaseSchema):
    """Lightweight box without mask_polygon for list views."""

    id: str
    class_name: str
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float | None = None
    angle: float | None = None
    keypoints: list | None = None

    model_config = {"from_attributes": True}

    @field_validator("id", mode="before")
    @classmethod
    def coerce_id(cls, v: Any) -> str:
        return _coerce_uuid(v)


class DetectionListItem(BaseSchema):
    """Lightweight detection for list endpoint — boxes without mask polygons."""

    id: str
    project_id: str | None = None
    image_name: str
    categories: list[str] = []
    model_name: str
    model_type: str | None = None
    image_width: int
    image_height: int
    elapsed_ms: int | None = None
    filter_mode: FilterMode | None = None
    filter_nms_iou: float | None = None
    status: DetectionStatus
    review_status: ReviewStatus = ReviewStatus.pending
    is_empty: bool = False
    empty_reason: str | None = None
    created_at: datetime
    boxes: list[DetectionBoxItem] = []

    model_config = {"from_attributes": True}

    @field_validator("id", "project_id", mode="before")
    @classmethod
    def coerce_id(cls, v: Any) -> str | None:
        return _coerce_uuid(v) if v is not None else None


class DetectionOut(DetectionListItem):
    """Full detection with mask polygons — for detail endpoint."""

    boxes: list[DetectionBoxOut] = []


class ExportBatchIn(BaseSchema):
    detection_ids: list[str] = Field(..., min_length=1)
    format: str = "yolo"
    exclude_empty: bool = False


class ExportAllIn(BaseSchema):
    format: str = "yolo"
    project_id: str | None = None
    exclude_empty: bool = False


class MarkEmptyIn(BaseSchema):
    is_empty: bool = True


class DeleteBulkIn(BaseSchema):
    detection_ids: list[str] = Field(default_factory=list)


class ReviewStatusIn(BaseSchema):
    status: ReviewStatus


class AddBoxBody(BaseSchema):
    class_name: str
    x1: int | None = None
    y1: int | None = None
    x2: int | None = None
    y2: int | None = None
    mask_polygon: list[list[int]] | None = None
    angle: float | None = None
    keypoints: list[list[float]] | None = None


class UpdateBoxBody(BaseSchema):
    """Partial box update. Only fields present in the request are applied."""

    class_name: str | None = None
    x1: int | None = None
    y1: int | None = None
    x2: int | None = None
    y2: int | None = None
    mask_polygon: list[list[int]] | None = None
    angle: float | None = None
    keypoints: list[list[float]] | None = None


class ReplaceBoxItem(BaseSchema):
    class_name: str
    x1: int | None = None
    y1: int | None = None
    x2: int | None = None
    y2: int | None = None
    mask_polygon: list[list[int]] | None = None
    angle: float | None = None
    keypoints: list[list[float]] | None = None


class ReplaceBoxesBody(BaseSchema):
    boxes: list[ReplaceBoxItem] = Field(default_factory=list)


class RedetectIn(DetectionParams):
    categories: list[str] | None = None
