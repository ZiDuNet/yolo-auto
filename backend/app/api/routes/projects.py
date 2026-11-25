from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.detection import Detection, DetectionBox
from ...models.project import Project
from ...models.train import TrainingDetection, TrainingJob
from ...models.video import KeyFrame, Video
from ...schemas.common import APIResponse
from ...schemas.project import (
    CategoryMergeIn,
    CategoryRenameIn,
    ProjectCreate,
    ProjectOut,
    ProjectUpdate,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


def _stats(db: Session, project: Project) -> dict:
    project_id = project.id
    image_count = (
        db.query(func.count(Detection.id)).filter(Detection.project_id == project_id).scalar() or 0
    )
    box_count = (
        db.query(func.count(DetectionBox.id))
        .join(Detection, Detection.id == DetectionBox.detection_id)
        .filter(Detection.project_id == project_id)
        .scalar()
        or 0
    )
    pending_review_count = (
        db.query(func.count(Detection.id))
        .filter(Detection.project_id == project_id, Detection.review_status == "pending")
        .scalar()
        or 0
    )
    video_count = (
        db.query(func.count(Video.id)).filter(Video.project_id == project_id).scalar() or 0
    )
    training_job_count = (
        db.query(func.count(TrainingJob.id)).filter(TrainingJob.project_id == project_id).scalar()
        or 0
    )
    model_count = (
        db.query(func.count(TrainingJob.id))
        .filter(
            TrainingJob.project_id == project_id,
            TrainingJob.status == "completed",
            TrainingJob.model_path.is_not(None),
        )
        .scalar()
        or 0
    )
    return {
        "imageCount": image_count,
        "boxCount": box_count,
        "videoCount": video_count,
        "trainingJobCount": training_job_count,
        "modelCount": model_count,
        "pendingReviewCount": pending_review_count,
    }


def _serialize(db: Session, project: Project) -> dict:
    data = ProjectOut.model_validate(project, from_attributes=True).model_dump(by_alias=True)
    data.update(_stats(db, project))
    return data


def _get_project(db: Session, project_id: str) -> Project:
    try:
        project_uuid = UUID(project_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid project id") from exc
    project = db.query(Project).filter(Project.id == project_uuid).first()
    if not project:
        raise HTTPException(404, "Project not found")
    return project


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _apply_category_mapping(db: Session, project: Project, mapping: dict[str, str]) -> None:
    """Rewrite project, detection, and box category names in one transaction."""
    project.categories = _unique([mapping.get(name, name) for name in (project.categories or [])])

    detections = db.query(Detection).filter(Detection.project_id == project.id).all()
    for detection in detections:
        detection.categories = _unique(
            [mapping.get(name, name) for name in (detection.categories or [])]
        )

    boxes = (
        db.query(DetectionBox)
        .join(Detection, Detection.id == DetectionBox.detection_id)
        .filter(Detection.project_id == project.id)
        .all()
    )
    for box in boxes:
        mapped = mapping.get(box.class_name)
        if mapped is not None:
            box.class_name = mapped

    db.commit()
    db.refresh(project)


@router.get("")
def list_projects(db: Session = Depends(get_db)) -> APIResponse:
    projects = db.query(Project).order_by(Project.created_at.desc()).all()
    return APIResponse(data=[_serialize(db, project) for project in projects], total=len(projects))


@router.post("", status_code=201)
def create_project(body: ProjectCreate, db: Session = Depends(get_db)) -> APIResponse:
    project = Project(
        name=body.name.strip(),
        description=body.description.strip(),
        categories=[item.strip() for item in body.categories if item.strip()],
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return APIResponse(data=_serialize(db, project))


@router.get("/{project_id}")
def get_project(project_id: str, db: Session = Depends(get_db)) -> APIResponse:
    try:
        project_uuid = UUID(project_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid project id") from exc
    project = db.query(Project).filter(Project.id == project_uuid).first()
    if not project:
        raise HTTPException(404, "Project not found")
    return APIResponse(data=_serialize(db, project))


@router.patch("/{project_id}")
def update_project(
    project_id: str,
    body: ProjectUpdate,
    db: Session = Depends(get_db),
) -> APIResponse:
    try:
        project_uuid = UUID(project_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid project id") from exc
    project = db.query(Project).filter(Project.id == project_uuid).first()
    if not project:
        raise HTTPException(404, "Project not found")
    if body.name is not None:
        project.name = body.name.strip()
    if body.description is not None:
        project.description = body.description.strip()
    if body.categories is not None:
        project.categories = [item.strip() for item in body.categories if item.strip()]
    db.commit()
    db.refresh(project)
    return APIResponse(data=_serialize(db, project))


@router.post("/{project_id}/delete", status_code=204)
def delete_project(project_id: str, db: Session = Depends(get_db)) -> None:
    try:
        project_uuid = UUID(project_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid project id") from exc
    project = db.query(Project).filter(Project.id == project_uuid).first()
    if not project:
        raise HTTPException(404, "Project not found")

    jobs = db.query(TrainingJob).filter(TrainingJob.project_id == project_uuid).all()
    for job in jobs:
        for path in (job.model_path, job.onnx_path):
            if path:
                with contextlib.suppress(OSError):
                    Path(path).unlink(missing_ok=True)
        db.delete(job)
    db.flush()

    detections = db.query(Detection).filter(Detection.project_id == project_uuid).all()
    for detection in detections:
        db.query(TrainingDetection).filter(TrainingDetection.detection_id == detection.id).delete()
        with contextlib.suppress(OSError):
            Path(detection.image_path).unlink(missing_ok=True)
        db.delete(detection)
    db.flush()

    videos = db.query(Video).filter(Video.project_id == project_uuid).all()
    for video in videos:
        db.query(KeyFrame).filter(KeyFrame.video_id == video.id).delete()
        with contextlib.suppress(OSError):
            Path(video.file_path).unlink(missing_ok=True)
        db.delete(video)

    db.delete(project)
    db.commit()
    logger.info("Deleted project %s", project_id)


@router.post("/{project_id}/categories/rename")
def rename_category(
    project_id: str,
    body: CategoryRenameIn,
    db: Session = Depends(get_db),
) -> APIResponse:
    from_name = body.from_name.strip()
    to_name = body.to_name.strip()
    if not from_name or not to_name:
        raise HTTPException(400, "Category names cannot be empty")
    if len(from_name) > 256 or len(to_name) > 256:
        raise HTTPException(400, "Category names cannot exceed 256 characters")
    if from_name == to_name:
        raise HTTPException(400, "New category name must differ from the old name")
    project = _get_project(db, project_id)
    _apply_category_mapping(db, project, {from_name: to_name})
    return APIResponse(data=_serialize(db, project))


@router.post("/{project_id}/categories/merge")
def merge_categories(
    project_id: str,
    body: CategoryMergeIn,
    db: Session = Depends(get_db),
) -> APIResponse:
    from_names = _unique([name.strip() for name in body.from_names if name.strip()])
    to_name = body.to_name.strip()
    if not from_names:
        raise HTTPException(400, "fromNames cannot be empty")
    if not to_name:
        raise HTTPException(400, "Category names cannot be empty")
    if len(to_name) > 256 or any(len(name) > 256 for name in from_names):
        raise HTTPException(400, "Category names cannot exceed 256 characters")
    project = _get_project(db, project_id)
    mapping = {name: to_name for name in from_names if name != to_name}
    _apply_category_mapping(db, project, mapping)
    return APIResponse(data=_serialize(db, project))
