from __future__ import annotations

import contextlib
import logging
import shutil
import uuid
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import Field, field_validator
from sqlalchemy.orm import Session

from ...core.config import settings
from ...core.database import get_db
from ...core.exceptions import NotFoundError
from ...repositories.video import VideoRepository
from ...schemas.common import APIResponse, BaseSchema
from ...schemas.job import JobOut
from ...schemas.video import ExtractKeyframesIn, VideoOut
from ...services import jobs as job_service
from ...services import video_service
from ...services.projects import resolve_project_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["video"])


def _get_video_repo(db: Session = Depends(get_db)) -> VideoRepository:
    return VideoRepository(db)


def _save_video_file(file: UploadFile) -> tuple[str, str, str]:
    """Save uploaded video and return (filepath, safe_name, extension)."""
    ext = Path(file.filename).suffix.lower()  # type: ignore[arg-type]
    safe_name = f"{uuid.uuid4().hex}_{Path(file.filename).name}"  # type: ignore[arg-type]
    filepath = settings.upload_dir / safe_name
    with open(filepath, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return str(filepath), safe_name, ext


ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


class AutoLabelIn(BaseSchema):
    project_id: str | None = None
    categories: list[str] = Field(..., min_length=1)
    strategy: Literal["interval", "scene", "motion"] = "interval"
    interval_seconds: float = Field(2.0, gt=0, le=3600)
    max_frames: int = Field(200, ge=1, le=1000)
    provider: str = ""
    prompt_template: str = ""
    sam3_text: str = ""
    use_sam2: bool = False
    use_sam3: bool = False
    use_vlm: bool = False
    threshold: float | None = Field(None, ge=0)

    @field_validator("categories")
    @classmethod
    def _clean_categories(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("请至少提供一个类别")
        return cleaned


class RtspProbeIn(BaseSchema):
    url: str = Field(..., min_length=1)


class RtspCaptureIn(BaseSchema):
    url: str = Field(..., min_length=1)
    count: int = Field(10, ge=1, le=video_service.MAX_RTSP_FRAMES)
    interval_seconds: float = Field(1.0, ge=0, le=3600)
    project_id: str | None = None


@router.post("/videos/upload", status_code=201)
async def upload_video(
    file: UploadFile = File(...),
    project_id: str = Form(""),
    repo: VideoRepository = Depends(_get_video_repo),
) -> APIResponse:
    ext = Path(file.filename).suffix.lower()  # type: ignore[arg-type]
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            400, detail=f"Unsupported format: {ext}. Supported: {', '.join(ALLOWED_VIDEO_EXTS)}"
        )

    file.file.seek(0, 2)
    size_mb = file.file.tell() / (1024 * 1024)
    file.file.seek(0)
    if size_mb > settings.max_video_upload_size_mb:
        raise HTTPException(400, detail=f"File exceeds {settings.max_video_upload_size_mb}MB limit")

    try:
        project_uuid = resolve_project_id(repo.db, project_id)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc

    filepath, safe_name, _ = _save_video_file(file)

    meta = video_service.get_video_metadata(filepath)
    video = repo.create_video(
        file_path=filepath,
        file_name=file.filename,  # type: ignore[arg-type]
        duration=meta.get("duration"),
        fps=meta.get("fps"),
        total_frames=meta.get("total_frames"),
        width=meta.get("width"),
        height=meta.get("height"),
        project_id=project_uuid,
    )
    repo.db.commit()

    return APIResponse(data=VideoOut.model_validate(video).model_dump(by_alias=True))


@router.get("/videos")
def list_videos(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=1000, validation_alias="pageSize"),
    project_id: str = Query("", validation_alias="projectId"),
    repo: VideoRepository = Depends(_get_video_repo),
) -> APIResponse:
    try:
        project_uuid = resolve_project_id(repo.db, project_id) if project_id else None
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    items, total = repo.list_videos(page=page, page_size=page_size, project_id=project_uuid)
    return APIResponse(
        data=[VideoOut.model_validate(v).model_dump(by_alias=True) for v in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/videos/{video_id}")
def get_video(
    video_id: UUID,
    repo: VideoRepository = Depends(_get_video_repo),
) -> APIResponse:
    video = repo.get_video(video_id)
    if not video:
        raise NotFoundError("Video", video_id)
    return APIResponse(data=VideoOut.model_validate(video).model_dump(by_alias=True))


@router.post("/videos/{video_id}/extract-keyframes")
def extract_keyframes(
    video_id: UUID,
    body: ExtractKeyframesIn,
    repo: VideoRepository = Depends(_get_video_repo),
) -> APIResponse:
    video = repo.get_video(video_id)
    if not video:
        raise NotFoundError("Video", video_id)

    repo.update_video_status(video_id, "extracting")
    repo.db.commit()

    try:
        frames = video_service.extract_keyframes(
            video.file_path,
            method=body.method,
            threshold=body.threshold,
            interval_seconds=body.interval_seconds,
            max_frames=body.max_frames,
            ssim_threshold=body.ssim_threshold,
        )
    except Exception as exc:
        repo.update_video_status(video_id, "error")
        repo.db.commit()
        logger.exception("Keyframe extraction failed")
        raise HTTPException(500, detail=f"Extraction failed: {exc}") from exc

    repo.delete_all_keyframes(video_id)
    repo.add_keyframes(video_id, frames)
    repo.update_video_status(video_id, "completed")
    repo.db.commit()

    # Refresh to include keyframes
    video = repo.get_video(video_id)
    return APIResponse(data=VideoOut.model_validate(video).model_dump(by_alias=True))


@router.get("/videos/{video_id}/file")
def get_video_file(
    video_id: UUID,
    repo: VideoRepository = Depends(_get_video_repo),
):
    """Serve the original uploaded video file."""
    from fastapi.responses import FileResponse

    video = repo.get_video(video_id)
    if not video:
        raise NotFoundError("Video", video_id)
    path = Path(video.file_path)
    if not path.exists():
        raise HTTPException(404, "Video file not found on disk")
    return FileResponse(str(path), media_type="video/mp4")


@router.get("/videos/{video_id}/keyframes/{keyframe_id}/image")
def get_keyframe_image(
    video_id: UUID,
    keyframe_id: UUID,
    repo: VideoRepository = Depends(_get_video_repo),
):
    from fastapi.responses import FileResponse

    video = repo.get_video(video_id)
    if not video:
        raise NotFoundError("Video", video_id)

    for kf in video.keyframes:
        if kf.id == keyframe_id:
            path = Path(kf.image_path)
            if not path.exists():
                raise HTTPException(404, "Keyframe image file not found")
            return FileResponse(str(path))

    raise NotFoundError("KeyFrame", keyframe_id)


@router.post("/videos/{video_id}/auto-label", response_model=APIResponse)
def auto_label_video(
    video_id: UUID,
    body: AutoLabelIn,
    repo: VideoRepository = Depends(_get_video_repo),
) -> APIResponse:
    """Run whole-video auto-labelling as a cancellable background job."""
    video = repo.get_video(video_id)
    if not video:
        raise NotFoundError("Video", video_id)

    try:
        project_uuid = (
            resolve_project_id(repo.db, body.project_id) if body.project_id else video.project_id
        )
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc

    params = {
        "videoId": str(video.id),
        "projectId": str(project_uuid) if project_uuid else None,
        "categories": body.categories,
        "strategy": body.strategy,
        "intervalSeconds": body.interval_seconds,
        "maxFrames": body.max_frames,
        "provider": body.provider,
        "promptTemplate": body.prompt_template,
        "sam3Text": body.sam3_text,
        "useSam2": body.use_sam2,
        "useSam3": body.use_sam3,
        "useVlm": body.use_vlm,
        "threshold": body.threshold,
    }
    job = job_service.create_job(
        repo.db,
        kind="video_autolabel",
        title=f"视频自动标注: {video.file_name}",
        params=params,
        project_id=project_uuid,
    )
    job_service.run_async(job.id)
    return APIResponse(data=JobOut.model_validate(job))


@router.post("/videos/rtsp/probe", response_model=APIResponse)
def probe_rtsp_stream(body: RtspProbeIn) -> APIResponse:
    """Probe an RTSP/RTMP/HTTP(S) stream without persisting anything."""
    try:
        data = video_service.probe_stream(body.url)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface backend/codec errors to the caller
        logger.exception("RTSP probe failed")
        raise HTTPException(400, detail=f"视频流探测失败: {exc}") from exc
    return APIResponse(data=data)


@router.post("/videos/rtsp/capture", response_model=APIResponse)
def capture_rtsp_stream(
    body: RtspCaptureIn,
    repo: VideoRepository = Depends(_get_video_repo),
) -> APIResponse:
    """Capture a bounded number of still frames into image artifacts.

    This is scheduled snapshot capture, not a persistent 24x7 stream consumer.
    Frames are stored as artifacts rather than adding rows to the video library.
    """
    try:
        video_service.validate_stream_url(body.url)
        project_uuid = resolve_project_id(repo.db, body.project_id) if body.project_id else None
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc

    params = {
        "url": body.url,
        "count": body.count,
        "intervalSeconds": body.interval_seconds,
        "projectId": str(project_uuid) if project_uuid else None,
    }
    job = job_service.create_job(
        repo.db,
        kind="rtsp_capture",
        title="RTSP 定时抓帧",
        params=params,
        project_id=project_uuid,
    )
    job_service.run_async(job.id)
    return APIResponse(data=JobOut.model_validate(job))


@router.post("/videos/{video_id}/delete", status_code=204)
def delete_video(
    video_id: UUID,
    repo: VideoRepository = Depends(_get_video_repo),
) -> None:
    video = repo.get_video(video_id)
    if not video:
        raise NotFoundError("Video", video_id)

    # Clean up video file
    try:
        Path(video.file_path).unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not delete video file: %s", video.file_path)

    # Clean up keyframe images
    for kf in video.keyframes:
        with contextlib.suppress(OSError):
            Path(kf.image_path).unlink(missing_ok=True)

    repo.delete_video(video)
    repo.db.commit()


@router.post("/videos/delete-bulk", status_code=204)
def delete_videos_bulk(
    project_id: str = Query("", validation_alias="projectId"),
    repo: VideoRepository = Depends(_get_video_repo),
) -> None:
    """Delete all videos in the active project."""
    try:
        project_uuid = resolve_project_id(repo.db, project_id) if project_id else None
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    while True:
        videos, _ = repo.list_videos(page=1, page_size=100, project_id=project_uuid)
        if not videos:
            break
        for video in videos:
            with contextlib.suppress(OSError):
                Path(video.file_path).unlink(missing_ok=True)
            for kf in video.keyframes:
                with contextlib.suppress(OSError):
                    Path(kf.image_path).unlink(missing_ok=True)
            repo.delete_video(video)
        repo.db.commit()
    return None
