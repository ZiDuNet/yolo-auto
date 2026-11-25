from __future__ import annotations

import json
import queue
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.job import Job
from ...schemas.common import APIResponse, BaseSchema
from ...schemas.job import JobOut
from ...services import jobs as job_service

router = APIRouter(prefix="/api/v1", tags=["jobs"])


@router.get("/jobs", response_model=APIResponse)
def list_jobs(
    kind: str | None = None,
    status: str | None = None,
    project_id: uuid.UUID | None = None,
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db),
) -> APIResponse:
    query = db.query(Job)
    if kind:
        query = query.filter(Job.kind == kind)
    if status:
        query = query.filter(Job.status == status)
    if project_id:
        query = query.filter(Job.project_id == project_id)
    total = query.count()
    items = query.order_by(Job.created_at.desc()).offset(offset).limit(limit).all()
    return APIResponse(data=[JobOut.model_validate(item) for item in items], total=total)


@router.get("/jobs/events")
def job_events() -> StreamingResponse:
    """SSE stream of every job state change."""

    def stream():
        subscriber = job_service.subscribe()
        try:
            yield ": connected\n\n"
            while True:
                try:
                    payload = subscriber.get(timeout=15)
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            job_service.unsubscribe(subscriber)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/{job_id}", response_model=APIResponse)
def get_job(job_id: uuid.UUID, db: Session = Depends(get_db)) -> APIResponse:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, detail="任务不存在")
    return APIResponse(data=JobOut.model_validate(job))


@router.post("/jobs/{job_id}/cancel", response_model=APIResponse)
def cancel_job(job_id: uuid.UUID, db: Session = Depends(get_db)) -> APIResponse:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, detail="任务不存在")
    if job.status in ("succeeded", "failed", "canceled"):
        return APIResponse(data=JobOut.model_validate(job))
    job = job_service.request_cancel(db, job)
    return APIResponse(data=JobOut.model_validate(job))


class RetryJobIn(BaseSchema):
    overrides: dict[str, Any] | None = None


@router.post("/jobs/{job_id}/retry", response_model=APIResponse)
def retry_job(
    job_id: uuid.UUID,
    body: RetryJobIn | None = None,
    db: Session = Depends(get_db),
) -> APIResponse:
    """Re-run a finished job with the same kind and parameters."""
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, detail="任务不存在")
    if job.status in ("pending", "running"):
        raise HTTPException(409, detail="任务仍在运行，无法重试")
    if job_service.get_handler(job.kind) is None:
        raise HTTPException(400, detail=f"任务类型不可重试: {job.kind}")

    params = dict(job.params or {})
    if body and body.overrides:
        params.update(body.overrides)
    retried = job_service.create_job(
        db,
        kind=job.kind,
        title=job.title,
        params=params,
        project_id=job.project_id,
    )
    job_service.run_async(retried.id)
    return APIResponse(data=JobOut.model_validate(retried))
