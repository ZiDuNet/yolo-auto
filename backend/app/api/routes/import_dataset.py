"""Dataset import routes — supports direct upload and chunked upload with resume."""

from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from contextlib import suppress
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from ...core.config import settings
from ...core.database import SessionLocal
from ...repositories.detection import DetectionRepository
from ...schemas.common import APIResponse
from ..deps import get_repo

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["import"])

ACTIVE_IMPORTS: dict[str, threading.Event] = {}
CHUNK_DIR = Path(settings.project_root) / "import_chunks"
MAX_CHUNK_SIZE = 50 * 1024 * 1024  # 50MB per chunk


# ── Chunked upload ──────────────────────────────────


@router.post("/datasets/import/chunk/init")
async def chunk_init(request: Request) -> APIResponse:
    """Create a new chunked upload session.

    The client sends JSON: {fileName, totalSize, chunkSize, format}.
    Upload ID is server-generated (random UUID) — previous sessions
    are not resumed. To resume after a page refresh, the client must
    persist the uploadId and use /chunk/{id} status endpoint.
    """
    body: dict = {}
    with suppress(json.JSONDecodeError):
        body = json.loads((await request.body() or b"{}").decode())

    file_name = body.get("fileName", "dataset.zip")
    total_size = body.get("totalSize", 0)
    fmt = body.get("format", "auto")
    project_id = body.get("projectId", "")
    new_project_name = str(body.get("newProjectName", "")).strip()
    mark_reviewed = body.get("markReviewed") is True

    from ...services.dataset_import import IMPORT_FORMATS

    if fmt not in IMPORT_FORMATS and fmt != "auto":
        raise HTTPException(
            400,
            f"Unsupported format: {fmt}. Must be 'auto' or one of {sorted(IMPORT_FORMATS)}",
        )

    if not total_size or not file_name:
        raise HTTPException(400, "fileName and totalSize are required")

    max_bytes = settings.max_import_size_mb * 1024 * 1024
    if total_size > max_bytes:
        raise HTTPException(400, f"File exceeds {settings.max_import_size_mb // 1024}GB limit")

    # Validate chunk size: must be int, between 1MB and MAX_CHUNK_SIZE
    try:
        chunk_size = int(body.get("chunkSize", 20 * 1024 * 1024))
    except (TypeError, ValueError):
        raise HTTPException(400, "chunkSize must be an integer") from None
    if not (1024 * 1024 <= chunk_size <= MAX_CHUNK_SIZE):
        raise HTTPException(
            400,
            f"chunkSize must be between 1MB and {MAX_CHUNK_SIZE // (1024 * 1024)}MB",
        )

    total_chunks = max(1, (total_size + chunk_size - 1) // chunk_size)
    upload_id = uuid.uuid4().hex

    chunk_dir = CHUNK_DIR / upload_id
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Check which chunks are already uploaded
    uploaded = sorted(
        int(p.name.replace("chunk_", "")) for p in chunk_dir.glob("chunk_*") if p.stat().st_size > 0
    )

    # Write/update meta
    meta = {
        "fileName": file_name,
        "totalSize": total_size,
        "chunkSize": chunk_size,
        "totalChunks": total_chunks,
        "format": fmt,
        "projectId": project_id,
        "newProjectName": new_project_name,
        "markReviewed": mark_reviewed,
    }
    (chunk_dir / "meta.json").write_text(json.dumps(meta))

    return APIResponse(
        data={
            "uploadId": upload_id,
            "totalChunks": total_chunks,
            "uploadedChunks": uploaded,
        }
    )


@router.post("/datasets/import/chunk/{upload_id}/{chunk_index:int}")
async def chunk_upload(
    upload_id: str,
    chunk_index: int,
    request: Request,
) -> APIResponse:
    """Upload a single chunk."""
    chunk_dir = CHUNK_DIR / upload_id
    if not chunk_dir.exists():
        raise HTTPException(404, "Upload session not found. Call /chunk/init first.")

    meta_path = chunk_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(400, "Upload session metadata missing")

    meta = json.loads(meta_path.read_text())
    if chunk_index < 0 or chunk_index >= meta["totalChunks"]:
        raise HTTPException(400, f"Invalid chunk index: {chunk_index}")

    # Reject oversize before reading body (Content-Length header)
    max_expected = meta["chunkSize"]
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_expected:
                raise HTTPException(
                    400,
                    f"Chunk too large: {content_length} bytes (max {max_expected})",
                )
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length header") from None

    chunk_data = await request.body()
    if len(chunk_data) > max_expected:
        raise HTTPException(400, f"Chunk too large: {len(chunk_data)} bytes (max {max_expected})")

    chunk_path = chunk_dir / f"chunk_{chunk_index}"
    chunk_path.write_bytes(chunk_data)

    return APIResponse(data={"ok": True, "chunk": chunk_index})


@router.get("/datasets/import/chunk/{upload_id}")
def chunk_status(upload_id: str) -> APIResponse:
    """Check chunk upload status (for resume)."""
    chunk_dir = CHUNK_DIR / upload_id
    if not chunk_dir.exists():
        raise HTTPException(404, "Upload session not found")

    meta = {}
    meta_path = chunk_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())

    uploaded = sorted(
        int(p.name.replace("chunk_", "")) for p in chunk_dir.glob("chunk_*") if p.stat().st_size > 0
    )

    return APIResponse(
        data={
            "uploadId": upload_id,
            "totalChunks": meta.get("totalChunks", 0),
            "uploadedChunks": uploaded,
        }
    )


@router.post("/datasets/import/chunk/{upload_id}/complete")
def chunk_complete(
    upload_id: str,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    """Assemble chunks and start dataset import."""
    from ...services.dataset_import import import_dataset as do_import

    chunk_dir = CHUNK_DIR / upload_id
    if not chunk_dir.exists():
        raise HTTPException(404, "Upload session not found")

    meta_path = chunk_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(400, "Upload session metadata missing")

    meta = json.loads(meta_path.read_text())

    # Verify all chunks present
    missing = []
    for i in range(meta["totalChunks"]):
        p = chunk_dir / f"chunk_{i}"
        if not p.exists() or p.stat().st_size == 0:
            missing.append(i)

    if missing:
        raise HTTPException(
            400,
            f"Missing chunks: {missing[:10]}{'...' if len(missing) > 10 else ''}",
        )

    # Assemble — verify total size matches declared
    progress_dir = Path(settings.project_root) / "import_progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    zip_path = progress_dir / f"{upload_id}.zip"
    assembled_size = 0

    with open(zip_path, "wb") as out:
        for i in range(meta["totalChunks"]):
            chunk_path = chunk_dir / f"chunk_{i}"
            data = chunk_path.read_bytes()
            assembled_size += len(data)
            out.write(data)

    if assembled_size != meta["totalSize"]:
        zip_path.unlink(missing_ok=True)
        raise HTTPException(
            400,
            f"Size mismatch: expected {meta['totalSize']} bytes, got {assembled_size}",
        )

    import_id = upload_id
    cancel_event = threading.Event()
    ACTIVE_IMPORTS[import_id] = cancel_event

    _write_progress(import_id, {"total": 0, "completed": 0, "status": "processing"})

    def _run():
        db = SessionLocal()
        local_repo = DetectionRepository(db)
        new_project = None
        project_uuid = None
        last_stats = {"detectedFormat": meta.get("format", "auto"), "boxCount": 0, "emptyCount": 0}
        try:
            if meta.get("newProjectName"):
                from ...models.project import Project

                name = str(meta["newProjectName"]).strip()
                if not name:
                    raise ValueError("Project name is required")
                if len(name) > 128:
                    raise ValueError("Project name must be at most 128 characters")
                new_project = Project(
                    name=name,
                    description=f"Imported from {meta.get('fileName', 'dataset.zip')}",
                    categories=[],
                )
                db.add(new_project)
                db.commit()
                db.refresh(new_project)
                project_uuid = new_project.id

            from ...services.projects import resolve_project_id

            if project_uuid is None:
                project_uuid = resolve_project_id(db, meta.get("projectId", ""))

            def _progress(done: int, total: int, stats: dict) -> None:
                last_stats.update(stats)
                _write_progress(
                    import_id,
                    {
                        "total": total,
                        "completed": done,
                        "status": "processing",
                        "projectId": str(project_uuid),
                        **last_stats,
                    },
                )

            detection_ids = do_import(
                db,
                local_repo,
                str(zip_path),
                meta["format"],
                cancel_event,
                project_id=project_uuid,
                review_status="accepted" if meta.get("markReviewed") else "pending",
                on_progress=_progress,
            )
            cancelled = cancel_event.is_set()
            if cancelled and new_project is not None and not detection_ids:
                db.delete(new_project)
                db.commit()
                new_project = None
                project_uuid = None
            _write_progress(
                import_id,
                {
                    "total": len(detection_ids),
                    "completed": len(detection_ids),
                    "status": "cancelled" if cancelled else "completed",
                    "detectionIds": detection_ids,
                    "projectId": str(project_uuid) if project_uuid else "",
                    **last_stats,
                },
            )
        except Exception as exc:
            logger.exception("Dataset import failed")
            _write_progress(
                import_id,
                {
                    "total": 0,
                    "completed": 0,
                    "status": "failed",
                    "error": str(exc),
                    "projectId": str(project_uuid) if project_uuid else "",
                },
            )
            if new_project is not None:
                with suppress(Exception):
                    db.rollback()
                    from ...models.detection import Detection

                    has_rows = (
                        db.query(Detection.id)
                        .filter(Detection.project_id == new_project.id)
                        .first()
                    )
                    if has_rows is None:
                        db.delete(new_project)
                        db.commit()
        finally:
            db.close()
            zip_path.unlink(missing_ok=True)
            # Clean up chunks
            shutil.rmtree(chunk_dir, ignore_errors=True)
            ACTIVE_IMPORTS.pop(import_id, None)

    t = threading.Thread(target=_run, name=f"import-{import_id[:8]}", daemon=True)
    t.start()

    return APIResponse(data={"importId": import_id, "status": "processing"})


@router.post("/datasets/import/chunk/{upload_id}/cancel")
def chunk_cancel(upload_id: str) -> APIResponse:
    """Cancel a chunked upload and clean up."""
    chunk_dir = CHUNK_DIR / upload_id
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir, ignore_errors=True)
    # Also cancel any running import
    cancel_event = ACTIVE_IMPORTS.pop(upload_id, None)
    if cancel_event:
        cancel_event.set()
    return APIResponse(data={"ok": True})


# ── Direct upload (small files) ─────────────────────


@router.post("/datasets/import", status_code=201, deprecated=True)
def import_dataset(
    file: UploadFile = File(...),
    fmt: str = Form("auto", alias="format"),
    project_id: str = Form(""),
    mark_reviewed: bool = Form(False),
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    """[DEPRECATED] Use chunked upload instead.

    Upload a ZIP dataset and import annotations (direct, for smaller files).
    This endpoint is deprecated and will be removed in a future version.
    """
    from ...services.dataset_import import IMPORT_FORMATS
    from ...services.dataset_import import import_dataset as do_import

    if not file.filename or not file.filename.endswith(".zip"):
        raise HTTPException(400, "Only .zip files are supported")
    if fmt not in IMPORT_FORMATS and fmt != "auto":
        raise HTTPException(
            400,
            f"Unsupported format: {fmt}. Must be 'auto' or one of {sorted(IMPORT_FORMATS)}",
        )

    max_size = 200 * 1024 * 1024  # 200MB for direct upload
    file.file.seek(0, 2)
    size = file.file.tell()
    file.file.seek(0)
    if size > max_size:
        raise HTTPException(
            400,
            f"File exceeds 200MB limit. "
            f"Use chunked upload for files up to {settings.max_import_size_mb // 1024}GB.",
        )

    import_id = uuid.uuid4().hex
    progress_dir = Path(settings.project_root) / "import_progress"
    progress_dir.mkdir(parents=True, exist_ok=True)

    zip_path = progress_dir / f"{import_id}.zip"
    with open(zip_path, "wb") as f:
        f.write(file.file.read())

    cancel_event = threading.Event()
    ACTIVE_IMPORTS[import_id] = cancel_event

    _write_progress(import_id, {"total": 0, "completed": 0, "status": "processing"})

    try:
        from ...services.projects import resolve_project_id

        project_uuid = resolve_project_id(repo.db, project_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    def _run():
        db = SessionLocal()
        local_repo = DetectionRepository(db)
        last_stats = {"detectedFormat": fmt, "boxCount": 0, "emptyCount": 0}
        try:

            def _progress(done: int, total: int, stats: dict) -> None:
                last_stats.update(stats)
                _write_progress(
                    import_id,
                    {
                        "total": total,
                        "completed": done,
                        "status": "processing",
                        "projectId": str(project_uuid),
                        **last_stats,
                    },
                )

            detection_ids = do_import(
                db,
                local_repo,
                str(zip_path),
                fmt,
                cancel_event,
                project_id=project_uuid,
                review_status="accepted" if mark_reviewed else "pending",
                on_progress=_progress,
            )
            cancelled = cancel_event.is_set()
            _write_progress(
                import_id,
                {
                    "total": len(detection_ids),
                    "completed": len(detection_ids),
                    "status": "cancelled" if cancelled else "completed",
                    "detectionIds": detection_ids,
                    "projectId": str(project_uuid),
                    **last_stats,
                },
            )
        except Exception as exc:
            logger.exception("Dataset import failed")
            _write_progress(
                import_id,
                {"total": 0, "completed": 0, "status": "failed", "error": str(exc)},
            )
        finally:
            db.close()
            zip_path.unlink(missing_ok=True)
            ACTIVE_IMPORTS.pop(import_id, None)

    t = threading.Thread(target=_run, name=f"import-{import_id[:8]}", daemon=True)
    t.start()

    return APIResponse(data={"importId": import_id, "status": "processing"})


# ── Progress & cancel (shared) ──────────────────────


@router.get("/datasets/import/{import_id}/progress")
def import_progress(import_id: str) -> APIResponse:
    """Get import progress."""
    data = _read_progress(import_id)
    if data is None:
        raise HTTPException(404, "Import not found")
    return APIResponse(data=data)


@router.post("/datasets/import/{import_id}/cancel")
def cancel_import(import_id: str) -> APIResponse:
    """Cancel a running import."""
    cancel_event = ACTIVE_IMPORTS.get(import_id)
    if cancel_event is None:
        raise HTTPException(404, "Import not found or already completed")
    cancel_event.set()
    return APIResponse(data={"ok": True})


# ── Helpers ─────────────────────────────────────────


def _progress_path(import_id: str) -> Path:
    return Path(settings.project_root) / "import_progress" / f"{import_id}.json"


def _write_progress(import_id: str, data: dict) -> None:
    _progress_path(import_id).write_text(json.dumps(data))


def _read_progress(import_id: str) -> dict | None:
    p = _progress_path(import_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
