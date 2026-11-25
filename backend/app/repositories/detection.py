"""Data-access layer for Detection / DetectionBox.

All DB queries live here — routes and services never touch Session directly.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy.orm import Session

from ..models.detection import Detection, DetectionBox


def _as_uuid(value: str | uuid.UUID) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(value)


class DetectionRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    # ── write ──────────────────────────────────────────

    def create(
        self,
        *,
        image_path: str,
        image_name: str,
        image_width: int,
        image_height: int,
        categories: list,  # JSONB stores Python list directly
        model_name: str = "Jev",
        project_id: uuid.UUID | None = None,
        commit: bool = False,
    ) -> Detection:
        det = Detection(
            project_id=project_id,
            image_path=image_path,
            image_name=image_name,
            image_width=image_width,
            image_height=image_height,
            categories=categories,
            model_name=model_name,
        )
        self.db.add(det)
        if commit:
            self.db.commit()
            self.db.refresh(det)
        else:
            self.db.flush()  # get id without committing
        return det

    def add_boxes(
        self, detection_id: str | uuid.UUID, boxes: list[dict], commit: bool = False
    ) -> list[DetectionBox]:
        """boxes: [{"x1","y1","x2","y2","class_name","confidence", ...}, ...]

        Optional keys: ``mask_polygon``, ``angle`` (OBB, degrees), ``keypoints``
        (pose, ``[[x, y, v], ...]``).
        """
        detection_uuid = _as_uuid(detection_id)
        entities = [
            DetectionBox(
                detection_id=detection_uuid,
                class_name=b["class_name"],
                x1=b["x1"],
                y1=b["y1"],
                x2=b["x2"],
                y2=b["y2"],
                confidence=b.get("confidence"),
                mask_polygon=b.get("mask_polygon"),
                angle=b.get("angle"),
                keypoints=b.get("keypoints"),
            )
            for b in boxes
        ]
        self.db.add_all(entities)
        if commit:
            self.db.commit()
        else:
            self.db.flush()
        return entities

    def replace_boxes(
        self, detection_id: str | uuid.UUID, boxes: list[dict], commit: bool = False
    ) -> list[DetectionBox]:
        """Delete all existing boxes for a detection and insert new ones."""
        detection_uuid = _as_uuid(detection_id)
        self.db.query(DetectionBox).filter(
            DetectionBox.detection_id == detection_uuid,
        ).delete()
        # Note: If commit=True, the flush on delete is skipped, and the subsequent
        # add_boxes(commit=True) will commit both the delete and the inserts
        # in a single transaction.
        if not commit:
            self.db.flush()
        return self.add_boxes(detection_uuid, boxes, commit=commit)

    def update_detection(self, detection: Detection, commit: bool = False) -> None:
        if commit:
            self.db.commit()
            self.db.refresh(detection)
        else:
            self.db.flush()

    def update_box(self, box: DetectionBox, commit: bool = False) -> None:
        if commit:
            self.db.commit()
            self.db.refresh(box)
        else:
            self.db.flush()

    # ── read ───────────────────────────────────────────

    def get_by_id(self, detection_id: str | uuid.UUID) -> Detection | None:
        return self.db.query(Detection).filter(Detection.id == _as_uuid(detection_id)).first()

    def list(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        project_id: uuid.UUID | None = None,
        review_status: str | None = None,
        is_empty: bool | None = None,
    ) -> tuple[Sequence[Detection], int]:
        q = self.db.query(Detection)
        if project_id is not None:
            q = q.filter(Detection.project_id == project_id)
        if review_status:
            q = q.filter(Detection.review_status == review_status)
        if is_empty is not None:
            q = q.filter(Detection.is_empty == is_empty)
        total = q.count()
        items = (
            q.order_by(Detection.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
            .all()
        )
        return items, total

    # ── delete ─────────────────────────────────────────

    def delete(self, detection: Detection, commit: bool = False) -> None:
        self.db.delete(detection)
        if commit:
            self.db.commit()
        else:
            self.db.flush()

    def delete_many(
        self, detection_ids: Sequence[str | uuid.UUID]
    ) -> tuple[list[Detection], list[str]]:
        """Delete detections by ID, returning deleted rows and missing input IDs."""
        requested: dict[uuid.UUID, str] = {}
        missing: list[str] = []
        for raw_id in detection_ids:
            try:
                detection_id = _as_uuid(raw_id)
            except (TypeError, ValueError):
                missing.append(str(raw_id))
                continue
            requested.setdefault(detection_id, str(raw_id))

        if not requested:
            return [], missing

        detections = self.db.query(Detection).filter(Detection.id.in_(list(requested))).all()
        found_ids = {detection.id for detection in detections}
        missing.extend(
            raw_id for detection_id, raw_id in requested.items() if detection_id not in found_ids
        )
        for detection in detections:
            self.db.delete(detection)
        self.db.flush()
        return detections, missing

    def get_box(self, detection_id: str, box_id: str) -> DetectionBox | None:
        return (
            self.db.query(DetectionBox)
            .filter(
                DetectionBox.id == _as_uuid(box_id),
                DetectionBox.detection_id == _as_uuid(detection_id),
            )
            .first()
        )

    def count_boxes(self, detection_id: str | uuid.UUID) -> int:
        return (
            self.db.query(DetectionBox)
            .filter(DetectionBox.detection_id == _as_uuid(detection_id))
            .count()
        )

    def delete_box(self, box: DetectionBox, commit: bool = False) -> None:
        self.db.delete(box)
        if commit:
            self.db.commit()
        else:
            self.db.flush()
