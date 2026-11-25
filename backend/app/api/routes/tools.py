from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ...core.config import settings
from ...core.database import get_db
from ...models.job import Artifact
from ...schemas.common import APIResponse
from ...schemas.job import ArtifactOut, JobOut, ToolRunIn
from ...services import artifacts as artifact_service
from ...services import jobs as job_service
from ...services.projects import resolve_project_id
from ...services.tools import get_tool, list_tools

router = APIRouter(prefix="/api/v1", tags=["tools"])


def artifact_out(artifact: Artifact) -> ArtifactOut:
    payload = ArtifactOut.model_validate(artifact)
    payload.download_url = f"/api/v1/artifacts/{artifact.id}/download"
    return payload


@router.get("/tools", response_model=APIResponse)
def tools_index() -> APIResponse:
    return APIResponse(data=[spec.to_dict() for spec in list_tools()])


@router.post("/tools/upload", response_model=APIResponse)
async def upload_tool_file(
    file: UploadFile = File(...),
    kind: str = Form("upload"),
    db: Session = Depends(get_db),
) -> APIResponse:
    limit = settings.max_tool_upload_size_mb * 1024 * 1024
    name = artifact_service.safe_name(file.filename or "upload.bin")
    suffix = Path(name).suffix
    key = f"{kind}/{uuid.uuid4().hex}{suffix}"
    target = artifact_service.artifact_root() / key
    target.parent.mkdir(parents=True, exist_ok=True)

    size = 0
    with target.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                handle.close()
                target.unlink(missing_ok=True)
                raise HTTPException(
                    413,
                    detail=f"文件超过上限 {settings.max_tool_upload_size_mb} MB",
                )
            handle.write(chunk)

    artifact = artifact_service.create_artifact(
        db,
        kind=kind,
        name=name,
        storage_key=key,
        size_bytes=size,
        sha256=artifact_service.sha256_file(target),
        fmt=suffix.lstrip(".").lower(),
    )
    return APIResponse(data=artifact_out(artifact))


@router.post("/tools/{tool_name}/run", response_model=APIResponse)
def run_tool(
    tool_name: str,
    body: ToolRunIn,
    db: Session = Depends(get_db),
) -> APIResponse:
    spec = get_tool(tool_name)
    if spec is None:
        raise HTTPException(404, detail=f"未知工具: {tool_name}")

    project_id = None
    if body.project_id:
        try:
            project_id = resolve_project_id(db, body.project_id)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc

    job = job_service.create_job(
        db,
        kind=spec.name,
        params=body.params,
        project_id=project_id,
        title=body.title or spec.title,
    )
    job_service.run_async(job.id)
    return APIResponse(data=JobOut.model_validate(job))


@router.get("/artifacts", response_model=APIResponse)
def list_artifacts(
    kind: str | None = None,
    job_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db),
) -> APIResponse:
    items, total = artifact_service.list_artifacts(
        db,
        kind=kind,
        job_id=job_id,
        project_id=project_id,
        limit=limit,
        offset=offset,
    )
    return APIResponse(data=[artifact_out(item) for item in items], total=total)


@router.get("/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: uuid.UUID, db: Session = Depends(get_db)) -> FileResponse:
    artifact = db.get(Artifact, artifact_id)
    if artifact is None:
        raise HTTPException(404, detail="产物不存在")
    path = artifact_service.artifact_path(artifact)
    if not path.exists():
        raise HTTPException(404, detail="产物文件缺失")
    return FileResponse(path, filename=artifact.name)


@router.delete("/artifacts/{artifact_id}", response_model=APIResponse)
def delete_artifact(artifact_id: uuid.UUID, db: Session = Depends(get_db)) -> APIResponse:
    artifact = db.get(Artifact, artifact_id)
    if artifact is None:
        raise HTTPException(404, detail="产物不存在")
    artifact_service.delete_artifact(db, artifact)
    return APIResponse(data={"deleted": True})
