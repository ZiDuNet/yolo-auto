"""Unified background job service.

Jobs are persisted in the ``jobs`` table, executed in daemon threads with their
own DB session, and broadcast to SSE subscribers so the UI can show one
consistent progress dock for every long running operation.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from ..core.database import SessionLocal
from ..models.job import Job

logger = logging.getLogger(__name__)

JobHandler = Callable[[Session, Job, dict[str, Any]], dict[str, Any] | None]

_HANDLERS: dict[str, JobHandler] = {}
_SUBSCRIBERS: set[queue.Queue] = set()
_LOCK = threading.Lock()


class JobCanceledError(Exception):
    """Raised inside a handler when the user requested cancellation."""


JobCanceled = JobCanceledError


# ── handler registry ───────────────────────────────
def register_handler(kind: str, handler: JobHandler) -> None:
    _HANDLERS[kind] = handler


def get_handler(kind: str) -> JobHandler | None:
    return _HANDLERS.get(kind)


# ── SSE pub/sub ────────────────────────────────────
def subscribe() -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=200)
    with _LOCK:
        _SUBSCRIBERS.add(q)
    return q


def unsubscribe(q: queue.Queue) -> None:
    with _LOCK:
        _SUBSCRIBERS.discard(q)


def job_payload(job: Job) -> dict[str, Any]:
    def iso(value: datetime | None) -> str | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.isoformat()

    return {
        "id": str(job.id),
        "projectId": str(job.project_id) if job.project_id else None,
        "kind": job.kind,
        "title": job.title,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "current": job.current,
        "total": job.total,
        "message": job.message,
        "params": job.params,
        "result": job.result,
        "error": job.error,
        "cancelRequested": job.cancel_requested,
        "createdAt": iso(job.created_at),
        "startedAt": iso(job.started_at),
        "finishedAt": iso(job.finished_at),
    }


def publish(job: Job) -> None:
    payload = job_payload(job)
    with _LOCK:
        targets = list(_SUBSCRIBERS)
    for q in targets:
        with suppress(queue.Full):
            q.put_nowait(payload)


# ── lifecycle ──────────────────────────────────────
def create_job(
    db: Session,
    *,
    kind: str,
    params: dict[str, Any] | None = None,
    project_id: uuid.UUID | None = None,
    title: str = "",
) -> Job:
    job = Job(
        kind=kind,
        title=title or kind,
        params=params or {},
        project_id=project_id,
        status="pending",
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    publish(job)
    return job


def progress(
    db: Session,
    job: Job,
    *,
    percent: float | None = None,
    stage: str | None = None,
    message: str | None = None,
    current: int | None = None,
    total: int | None = None,
) -> None:
    if percent is not None:
        job.progress = max(0.0, min(100.0, float(percent)))
    if stage is not None:
        job.stage = stage
    if message is not None:
        job.message = message
    if current is not None:
        job.current = current
    if total is not None:
        job.total = total
    db.commit()
    db.refresh(job)
    publish(job)


def check_cancel(db: Session, job: Job) -> None:
    db.refresh(job)
    if job.cancel_requested:
        raise JobCanceled()


def request_cancel(db: Session, job: Job) -> Job:
    job.cancel_requested = True
    if job.status == "pending":
        job.status = "canceled"
        job.finished_at = datetime.now(UTC)
        job.message = "已取消"
    db.commit()
    db.refresh(job)
    publish(job)
    return job


def run_async(job_id: uuid.UUID) -> None:
    thread = threading.Thread(target=_run, args=(job_id,), name=f"job-{job_id}", daemon=True)
    thread.start()


def _run(job_id: uuid.UUID) -> None:
    db = SessionLocal()
    job = db.get(Job, job_id)
    if job is None:
        db.close()
        return
    try:
        if job.cancel_requested:
            job.status = "canceled"
            job.finished_at = datetime.now(UTC)
            job.message = "已取消"
            db.commit()
            publish(job)
            return

        handler = get_handler(job.kind)
        if handler is None:
            raise ValueError(f"未注册的任务类型: {job.kind}")

        job.status = "running"
        job.started_at = datetime.now(UTC)
        job.message = "开始执行"
        db.commit()
        publish(job)

        result = handler(db, job, job.params or {})
        db.refresh(job)
        if job.cancel_requested:
            job.status = "canceled"
            job.message = "已取消"
        else:
            job.status = "succeeded"
            job.progress = 100.0
            job.result = result or {}
            job.message = "完成"
        job.finished_at = datetime.now(UTC)
    except JobCanceledError:
        db.rollback()
        db.refresh(job)
        job.status = "canceled"
        job.message = "已取消"
        job.finished_at = datetime.now(UTC)
    except Exception as exc:  # noqa: BLE001 - surface every failure to the UI
        logger.exception("Job %s failed", job_id)
        db.rollback()
        db.refresh(job)
        job.status = "failed"
        job.error = str(exc) or exc.__class__.__name__
        job.message = "失败"
        job.finished_at = datetime.now(UTC)
    finally:
        try:
            db.commit()
            publish(job)
        finally:
            db.close()


def sweep_stale(db: Session) -> int:
    """Mark jobs left running by a previous process as failed."""
    stale = db.query(Job).filter(Job.status.in_(("pending", "running"))).all()
    for job in stale:
        job.status = "failed"
        job.error = "服务重启，任务中断"
        job.message = "中断"
        job.finished_at = datetime.now(UTC)
    if stale:
        db.commit()
        for job in stale:
            publish(job)
    return len(stale)
