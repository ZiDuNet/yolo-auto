"""Training job management routes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import tempfile
import zipfile
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from starlette.responses import StreamingResponse

from ...core.config import settings
from ...core.database import get_db
from ...models.train import TrainingDetection, TrainingJob
from ...schemas.common import APIResponse
from ...schemas.train import AugmentOptions, RetrainRequest, TrainRequest, training_job_out
from ...services import jobs as job_service
from ...services.projects import resolve_project_id
from ...services.trainer import YOLO_SERIES, find_last_checkpoint, validate_train_options
from ...services.trainers import list_frameworks
from ...services.training_queue import cancel_job, enqueue_job
from ..deps import get_request_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/train", tags=["train"])


def _ensure_training_enabled() -> None:
    if settings.annotation_only:
        raise HTTPException(403, "Training is disabled in annotation-only mode")


def _augment_payload(augment: AugmentOptions | dict | None) -> dict | None:
    if augment is None:
        return None
    if hasattr(augment, "model_dump"):
        return augment.model_dump(exclude_unset=True)
    return dict(augment)


def _validate_options_or_400(
    *,
    resume: bool,
    save_period: int,
    augment: AugmentOptions | dict | None,
    batch: int,
) -> dict:
    try:
        return validate_train_options(
            resume=resume,
            save_period=save_period,
            augment=_augment_payload(augment),
            batch=batch,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _resume_checkpoint_or_400(db: Session, source_job_id: str) -> tuple[str, dict]:
    try:
        source_uuid = UUID(str(source_job_id))
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, "resumeJobId is not a valid training job id") from exc

    source = db.query(TrainingJob).filter(TrainingJob.id == source_uuid).first()
    if not source:
        raise HTTPException(404, f"Training job {source_job_id} not found")

    work_dir = settings.project_root / "training_runs" / str(source.id)
    checkpoint = find_last_checkpoint(work_dir)
    if checkpoint is None:
        raise HTTPException(
            400,
            f"Training job {source_job_id} has no last.pt checkpoint to resume from",
        )
    return str(checkpoint), dict(source.class_map or {})


_TASK_TYPES = ("detect", "segment", "classify", "pose", "obb", "reid")
_FRAMEWORKS = ("ultralytics", "dfine")


def _normalise_framework(value: str | None, *, task_type: str, resume: bool) -> str:
    framework = (value or "ultralytics").strip().lower()
    if framework not in _FRAMEWORKS:
        raise HTTPException(400, "framework 必须是 ultralytics 或 dfine")
    if task_type not in _TASK_TYPES:
        raise HTTPException(400, f"task_type 必须是 {' / '.join(_TASK_TYPES)}")
    if framework == "dfine":
        if task_type != "detect":
            raise HTTPException(400, "D-FINE 仅支持 detect 任务")
        if resume:
            raise HTTPException(400, "D-FINE 暂不支持断点续训")
    return framework


def _create_unified_job(db: Session, training_job: TrainingJob, *, title: str) -> None:
    """Create the mirrored ``jobs`` row used by the front-end task dock."""
    unified = job_service.create_job(
        db,
        kind="train",
        params={
            "trainingJobId": str(training_job.id),
            "modelVariant": training_job.model_variant,
            "epochs": training_job.epochs,
            "batch": training_job.batch,
            "options": training_job.options or {},
        },
        project_id=training_job.project_id,
        title=title,
    )
    training_job.options = {**(training_job.options or {}), "jobId": str(unified.id)}
    db.commit()
    db.refresh(training_job)


@router.get("/variants")
def list_variants() -> APIResponse:
    """Return available YOLO model variants."""
    data = {key: {**item, "tasks": list(_TASK_TYPES)} for key, item in YOLO_SERIES.items()}
    return APIResponse(data=data)


@router.get("/frameworks")
def list_train_frameworks() -> APIResponse:
    """Return available training frameworks (plugins)."""
    return APIResponse(data=list_frameworks())


@router.post("/jobs", status_code=201)
def create_training_job(
    body: TrainRequest,
    db: Session = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> APIResponse:
    _ensure_training_enabled()
    try:
        project_uuid = resolve_project_id(db, body.project_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    options = _validate_options_or_400(
        resume=body.resume,
        save_period=body.save_period,
        augment=body.augment,
        batch=body.batch,
    )
    framework = _normalise_framework(body.framework, task_type=body.task_type, resume=body.resume)
    options["framework"] = framework
    options["modelVariant"] = body.model_variant
    resume_class_map: dict | None = None
    if body.resume:
        if not body.resume_job_id:
            raise HTTPException(
                400,
                "resume=true requires resumeJobId: a brand new job has no checkpoint. "
                "Use resumeJobId to continue an existing training job.",
            )
        options["resumeFrom"], source_class_map = _resume_checkpoint_or_400(db, body.resume_job_id)
        resume_class_map = source_class_map or None

    job = TrainingJob(
        project_id=project_uuid,
        model_variant=body.model_variant,
        epochs=body.epochs,
        imgsz=body.imgsz,
        batch=body.batch,
        train_ratio=body.train_ratio,
        val_ratio=body.val_ratio,
        task_type=body.task_type,
        options=options,
        class_map=resume_class_map,
        status="pending",
    )
    db.add(job)
    db.flush()

    for det_id in body.detection_ids:
        db.add(
            TrainingDetection(
                training_job_id=job.id,
                detection_id=UUID(det_id),
            )
        )
    db.commit()
    db.refresh(job)

    label = "D-FINE" if framework == "dfine" else "YOLO"
    _create_unified_job(db, job, title=f"{label} 训练 · {job.model_variant}")

    # Queue the job — worker picks it up when ready
    enqueue_job()

    return APIResponse(data=training_job_out(job).model_dump(by_alias=True))


@router.get("/jobs/{job_id}/progress")
def get_progress(job_id: str) -> APIResponse:
    """Read training progress from the work directory."""
    progress_file = settings.project_root / "training_runs" / job_id / "progress.json"
    if not progress_file.exists():
        return APIResponse(data={"epoch": 0, "totalEpochs": 0, "loss": 0})

    try:
        data = json.loads(progress_file.read_text())
    except (json.JSONDecodeError, OSError):
        data = {"epoch": 0, "total_epochs": 0, "loss": 0}
    return APIResponse(data=data)


@router.get("/jobs/{job_id}/progress/stream")
async def stream_progress(job_id: str):
    """SSE endpoint: pushes training progress in real time."""
    progress_file = settings.project_root / "training_runs" / job_id / "progress.json"

    async def event_stream():
        last = ""
        while True:
            await asyncio.sleep(1)
            if progress_file.exists():
                try:
                    current = progress_file.read_text()
                except OSError:
                    continue
                if current != last:
                    last = current
                    yield f"data: {current}\n\n"
                    data = json.loads(current)
                    if (
                        data.get("epoch", 0) >= data.get("totalEpochs", 0)
                        and data.get("totalEpochs", 0) > 0
                    ):
                        yield f"data: {current}\n\n"
                        break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/jobs")
def list_jobs(
    db: Session = Depends(get_db),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=1000, validation_alias="pageSize"),
    project_id: str = Query("", validation_alias="projectId"),
) -> APIResponse:
    q = db.query(TrainingJob)
    if project_id:
        try:
            project_uuid = resolve_project_id(db, project_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        q = q.filter(TrainingJob.project_id == project_uuid)
    total = q.count()
    items = (
        q.order_by(TrainingJob.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return APIResponse(
        data=[training_job_out(j).model_dump(by_alias=True) for j in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/jobs/{job_id}")
def get_job(
    job_id: UUID,
    db: Session = Depends(get_db),
) -> APIResponse:
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(404, f"Training job {job_id} not found")
    return APIResponse(data=training_job_out(job).model_dump(by_alias=True))


@router.post("/jobs/{job_id}/rename")
async def rename_job(
    job_id: UUID,
    request: Request,
    db: Session = Depends(get_db),
) -> APIResponse:
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(404, f"Training job {job_id} not found")
    body = {}
    with contextlib.suppress(json.JSONDecodeError):
        body = json.loads((await request.body() or b"{}").decode())
    job.name = body.get("name", "").strip()[:128] or None
    db.commit()
    db.refresh(job)
    return APIResponse(data=training_job_out(job).model_dump(by_alias=True))


@router.post("/jobs/{job_id}/cancel")
def cancel_training_job(
    job_id: UUID,
    db: Session = Depends(get_db),
) -> APIResponse:
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(404, f"Training job {job_id} not found")
    if job.status not in ("pending", "running"):
        raise HTTPException(400, "Only pending or running jobs can be cancelled")

    cancelled = cancel_job(str(job_id))
    if not cancelled:
        raise HTTPException(500, "Failed to cancel job")

    db.refresh(job)
    return APIResponse(data=training_job_out(job).model_dump(by_alias=True))


@router.post("/jobs/{job_id}/delete", status_code=204)
def delete_job(
    job_id: UUID,
    db: Session = Depends(get_db),
) -> None:
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(404, f"Training job {job_id} not found")
    if job.model_path:
        Path(job.model_path).unlink(missing_ok=True)
    db.delete(job)
    db.commit()


@router.get("/jobs/{job_id}/dataset")
def download_dataset(
    job_id: UUID,
    db: Session = Depends(get_db),
):
    """Download the training dataset (images + labels + data.yaml) as a zip."""
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(404, "Training job not found")

    work_dir = settings.project_root / "training_runs" / str(job_id)
    if not work_dir.exists():
        raise HTTPException(404, "Dataset not found")

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        # ``runs/`` holds ultralytics checkpoints once resume support is enabled;
        # keep the dataset archive limited to images/labels/data.yaml as before.
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in work_dir.rglob("*"):
                relative = path.relative_to(work_dir)
                if path.is_file() and "runs" not in relative.parts:
                    archive.write(path, relative)
        return FileResponse(
            tmp_path,
            media_type="application/zip",
            filename=f"dataset_{job.model_variant}.zip",
        )
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(500, "Failed to create dataset archive") from exc


@router.get("/jobs/{job_id}/charts/{chart_name}", response_class=FileResponse)
def get_chart(
    job_id: UUID,
    chart_name: str,
    db: Session = Depends(get_db),
):
    """Serve training chart images (results.png, confusion_matrix.png, etc.)."""
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(404, "Training job not found")

    work_dir = (settings.project_root / "training_runs" / str(job_id)).resolve()
    chart_path = (work_dir / chart_name).resolve()
    if not chart_path.is_relative_to(work_dir):
        raise HTTPException(400, "Invalid chart name")

    if not chart_path.exists():
        raise HTTPException(404, f"Chart not found: {chart_name}")

    return FileResponse(str(chart_path), media_type="image/png")


@router.get("/jobs/{job_id}/export-onnx")
@router.post("/jobs/{job_id}/export-onnx")
def export_onnx(
    job_id: UUID,
    db: Session = Depends(get_db),
):
    """Download pre-converted ONNX model, or convert on demand."""
    from ultralytics import YOLO

    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job or not job.model_path:
        raise HTTPException(404, "Model not found")
    if job.status != "completed":
        raise HTTPException(400, "Training not completed")

    # Use pre-converted file if available
    if job.onnx_path and Path(job.onnx_path).exists():
        return FileResponse(
            job.onnx_path,
            media_type="application/octet-stream",
            filename=f"{job.model_variant}_finetuned.onnx",
        )

    # Convert on demand
    pt_path = Path(job.model_path)
    if not pt_path.exists():
        raise HTTPException(404, "Model file not found on disk")

    try:
        model = YOLO(str(pt_path))
        export_path = model.export(format="onnx", imgsz=job.imgsz, half=False)
        onnx = (
            str(export_path) if isinstance(export_path, str) else str(pt_path.with_suffix(".onnx"))
        )
        # Cache path for future requests
        job.onnx_path = onnx
        db.commit()
        return FileResponse(
            onnx,
            media_type="application/octet-stream",
            filename=f"{job.model_variant}_finetuned.onnx",
        )
    except Exception as exc:
        raise HTTPException(500, f"ONNX export failed: {exc}") from exc


@router.get("/jobs/{job_id}/download")
def download_model(
    job_id: UUID,
    db: Session = Depends(get_db),
):
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job or not job.model_path:
        raise HTTPException(404, "Model not found or training not completed")
    suffix = Path(job.model_path).suffix or ".pt"
    return FileResponse(
        job.model_path,
        media_type="application/octet-stream",
        filename=f"{job.model_variant}_finetuned{suffix}",
    )


@router.post("/jobs/{job_id}/retrain")
def retrain_job(
    job_id: UUID,
    body: RetrainRequest | None = None,
    db: Session = Depends(get_db),
) -> APIResponse:
    """Re-run training with the same detection_ids and settings."""
    _ensure_training_enabled()
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(404, "Training job not found")

    old_options = dict(job.options or {})
    epochs = body.epochs if body and body.epochs is not None else job.epochs
    imgsz = body.imgsz if body and body.imgsz is not None else job.imgsz
    batch = body.batch if body and body.batch is not None else job.batch
    train_ratio = body.train_ratio if body and body.train_ratio is not None else job.train_ratio
    val_ratio = body.val_ratio if body and body.val_ratio is not None else job.val_ratio
    task_type = body.task_type if body and body.task_type is not None else job.task_type
    resume = bool(body.resume) if body and body.resume is not None else False
    framework = _normalise_framework(
        body.framework if body and body.framework is not None else old_options.get("framework"),
        task_type=task_type,
        resume=resume,
    )
    save_period = (
        body.save_period
        if body and body.save_period is not None
        else int(old_options.get("save_period", 5))
    )
    augment: dict | None = dict(old_options.get("augment") or {}) or None
    if body and body.augment is not None:
        augment = {**(augment or {}), **(_augment_payload(body.augment) or {})}

    options = _validate_options_or_400(
        resume=resume,
        save_period=save_period,
        augment=augment,
        batch=batch,
    )
    options["framework"] = framework
    options["modelVariant"] = job.model_variant
    resume_class_map = dict(job.class_map or {}) or None
    if resume:
        options["resumeFrom"], source_class_map = _resume_checkpoint_or_400(db, str(job.id))
        resume_class_map = source_class_map or resume_class_map

    new_job = TrainingJob(
        project_id=job.project_id,
        model_variant=job.model_variant,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        task_type=task_type,
        options=options,
        class_map=resume_class_map,
        status="pending",
    )
    db.add(new_job)
    db.flush()

    for link in job.detection_links:
        db.add(
            TrainingDetection(
                training_job_id=new_job.id,
                detection_id=link.detection_id,
            )
        )
    db.commit()
    db.refresh(new_job)

    label = "D-FINE" if framework == "dfine" else "YOLO"
    _create_unified_job(db, new_job, title=f"{label} 重训 · {new_job.model_variant}")

    enqueue_job()

    return APIResponse(data=training_job_out(new_job).model_dump(by_alias=True))
