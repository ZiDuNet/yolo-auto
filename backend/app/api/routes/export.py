from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session
from starlette.responses import Response

from ...core.database import get_db
from ...schemas.detection import ExportAllIn, ExportBatchIn
from ...services.export import FORMAT_LABELS, export_all, export_batch, export_single
from ...services.projects import resolve_project_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["export"])


@router.get("/detections/{detection_id}/export")
def download_single_yolo(
    detection_id: str,
    db: Session = Depends(get_db),
) -> PlainTextResponse:
    try:
        content, image_name = export_single(db, detection_id)
    except Exception as exc:
        raise HTTPException(404, detail=str(exc)) from exc

    base = Path(image_name).stem
    return PlainTextResponse(
        content=content,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{base}.txt"'},
    )


@router.post("/detections/export-batch")
def download_batch_yolo(
    body: ExportBatchIn,
    db: Session = Depends(get_db),
) -> Response:
    fmt = body.format or "yolo"
    try:
        export_kwargs = {"exclude_empty": True} if body.exclude_empty else {}
        data = export_batch(db, body.detection_ids, format=fmt, **export_kwargs)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    label = FORMAT_LABELS.get(fmt, fmt)
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{label}_dataset.zip"'},
    )


@router.post("/detections/export-all")
def download_all_detections(
    body: ExportAllIn | None = None,
    db: Session = Depends(get_db),
) -> Response:
    fmt = body.format if body else "yolo"
    try:
        project_uuid = resolve_project_id(db, body.project_id) if body and body.project_id else None
        export_kwargs = {"exclude_empty": True} if body and body.exclude_empty else {}
        if project_uuid is None:
            data = export_all(db, format=fmt, **export_kwargs)
        else:
            data = export_all(db, format=fmt, project_id=project_uuid, **export_kwargs)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc

    label = FORMAT_LABELS.get(fmt, fmt)
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{label}_dataset.zip"'},
    )
