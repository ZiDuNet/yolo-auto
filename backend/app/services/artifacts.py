"""Artifact storage: every produced or uploaded file is registered in the DB.

Files live under ``storage/artifacts/<kind>/<uuid><suffix>`` and are addressed by
``storage_key`` so the physical layout can later move to S3 without touching
business code.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from ..core.config import settings
from ..models.job import Artifact

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def artifact_root() -> Path:
    root = settings.artifact_dir
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_name(name: str, fallback: str = "file") -> str:
    cleaned = _SAFE.sub("_", Path(name).name).strip("._")
    return cleaned or fallback


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_path(artifact: Artifact) -> Path:
    return artifact_root() / artifact.storage_key


def create_artifact(
    db: Session,
    *,
    kind: str,
    name: str,
    storage_key: str,
    size_bytes: int,
    sha256: str,
    fmt: str = "",
    job_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    meta: dict | None = None,
) -> Artifact:
    artifact = Artifact(
        kind=kind,
        name=safe_name(name),
        format=fmt,
        storage_key=storage_key,
        size_bytes=size_bytes,
        sha256=sha256,
        job_id=job_id,
        project_id=project_id,
        meta=meta,
    )
    db.add(artifact)
    db.commit()
    db.refresh(artifact)
    return artifact


def save_bytes(
    db: Session,
    *,
    kind: str,
    name: str,
    data: bytes,
    fmt: str = "",
    job_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    meta: dict | None = None,
) -> Artifact:
    suffix = Path(name).suffix
    key = f"{kind}/{uuid.uuid4().hex}{suffix}"
    target = artifact_root() / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return create_artifact(
        db,
        kind=kind,
        name=name,
        storage_key=key,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        fmt=fmt,
        job_id=job_id,
        project_id=project_id,
        meta=meta,
    )


def adopt_path(
    db: Session,
    *,
    kind: str,
    name: str,
    path: Path,
    fmt: str = "",
    move: bool = False,
    job_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    meta: dict | None = None,
) -> Artifact:
    """Register an existing file, copying (default) or moving it into storage."""
    path = Path(path)
    suffix = path.suffix
    key = f"{kind}/{uuid.uuid4().hex}{suffix}"
    target = artifact_root() / key
    target.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(path), target)
    else:
        shutil.copy2(path, target)
    return create_artifact(
        db,
        kind=kind,
        name=name or path.name,
        storage_key=key,
        size_bytes=target.stat().st_size,
        sha256=sha256_file(target),
        fmt=fmt,
        job_id=job_id,
        project_id=project_id,
        meta=meta,
    )


def delete_artifact(db: Session, artifact: Artifact) -> None:
    path = artifact_path(artifact)
    if path.exists():
        path.unlink()
    db.delete(artifact)
    db.commit()


def list_artifacts(
    db: Session,
    *,
    kind: str | None = None,
    project_id: uuid.UUID | None = None,
    job_id: uuid.UUID | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Artifact], int]:
    query = db.query(Artifact)
    if kind:
        query = query.filter(Artifact.kind == kind)
    if project_id:
        query = query.filter(Artifact.project_id == project_id)
    if job_id:
        query = query.filter(Artifact.job_id == job_id)
    total = query.count()
    items = query.order_by(Artifact.created_at.desc()).offset(offset).limit(limit).all()
    return items, total
