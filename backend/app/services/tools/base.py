"""Shared helpers for tool handlers.

A tool handler has the signature ``handler(db, job, params) -> dict``. It runs
inside a job worker thread with its own DB session. Use :func:`progress` for
user-visible updates and :func:`check_cancel` between expensive steps.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ...models.job import Artifact, Job
from .. import artifacts as artifact_service
from ..jobs import JobCanceledError, check_cancel, progress

__all__ = [
    "JobCanceledError",
    "artifact_path",
    "check_cancel",
    "progress",
    "require_artifact",
    "save_file",
]


def require_artifact(db: Session, value: str | uuid.UUID | None) -> Artifact:
    if not value:
        raise ValueError("缺少输入文件，请先上传或选择一个产物")
    try:
        artifact_id = value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("无效的产物 ID") from exc
    artifact = db.get(Artifact, artifact_id)
    if artifact is None:
        raise ValueError("产物不存在或已被删除")
    return artifact


def artifact_path(artifact: Artifact) -> Path:
    path = artifact_service.artifact_path(artifact)
    if not path.exists():
        raise ValueError(f"产物文件缺失: {artifact.name}")
    return path


def save_file(
    db: Session,
    job: Job,
    *,
    kind: str,
    name: str,
    data: bytes,
    fmt: str = "",
    meta: dict[str, Any] | None = None,
) -> Artifact:
    return artifact_service.save_bytes(
        db,
        kind=kind,
        name=name,
        data=data,
        fmt=fmt,
        job_id=job.id,
        project_id=job.project_id,
        meta=meta,
    )
