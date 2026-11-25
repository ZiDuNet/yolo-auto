from __future__ import annotations

import asyncio
import json
import logging
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from ...core.config import settings
from ...core.exceptions import AppError, NotFoundError
from ...models.detection import FilterMode, ReviewStatus
from ...repositories.detection import DetectionRepository
from ...schemas.common import APIResponse, BaseSchema
from ...schemas.detection import (
    AddBoxBody,
    DeleteBulkIn,
    DetectionBoxOut,
    DetectionListItem,
    DetectionOut,
    DetectionParams,
    MarkEmptyIn,
    RedetectIn,
    ReplaceBoxesBody,
    ReviewStatusIn,
    UpdateBoxBody,
)
from ...services import model_manager
from ...services.detection_service import process_detection, process_yolo_detection
from ...services.jev_service import get_status as get_jev_status
from ...services.locate_anything import (
    get_model_status as get_local_model_status,
)
from ...services.locate_anything import (
    is_model_loaded,
    unload_model,
)
from ...services.projects import resolve_project_id
from ...services.sam2_service import get_sam2_status, is_sam_loaded, unload_sam
from ...services.sam3_client import is_sam3_running, stop_sam3_server
from ..deps import get_repo

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["detection"])


def _save_upload(file: UploadFile) -> tuple[str, str]:
    safe_name = f"{uuid.uuid4().hex}_{Path(file.filename).name}"  # type: ignore[arg-type]
    filepath = str(settings.upload_dir / safe_name)
    with open(filepath, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return filepath, safe_name


_UNSET: object = object()


def _validate_polygon(polygon: list[list[int]] | None) -> list[list[int]] | None:
    """Normalize a manual polygon, rejecting degenerate/oversized points."""
    if polygon is None:
        return None
    if len(polygon) < 3:
        raise HTTPException(400, detail="maskPolygon requires at least 3 points")
    normalized: list[list[int]] = []
    for point in polygon:
        if len(point) != 2:
            raise HTTPException(400, detail="maskPolygon points must be [x, y] pairs")
        normalized.append([int(point[0]), int(point[1])])
    return normalized


def _polygon_bbox(polygon: list[list[int]]) -> tuple[int, int, int, int]:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _validate_angle(angle: float | None) -> float | None:
    """Normalize an OBB rotation to (-180, 180] degrees."""
    if angle is None:
        return None
    try:
        value = float(angle)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, detail="angle must be a number") from exc
    if value != value or value in (float("inf"), float("-inf")):
        raise HTTPException(400, detail="angle must be finite")
    value = (value + 180.0) % 360.0 - 180.0
    return round(value, 3)


def _validate_keypoints(keypoints: list | None) -> list | None:
    """Normalize pose keypoints to ``[[x, y, v], ...]``."""
    if keypoints is None:
        return None
    if not isinstance(keypoints, list) or not keypoints:
        raise HTTPException(400, detail="keypoints must be a non-empty array")
    if len(keypoints) > 133:
        raise HTTPException(400, detail="keypoints exceeds 133 points")
    normalized: list[list[float]] = []
    for point in keypoints:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            raise HTTPException(400, detail="each keypoint must be [x, y] or [x, y, v]")
        try:
            x, y = float(point[0]), float(point[1])
            visibility = float(point[2]) if len(point) > 2 else 2.0
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, detail="keypoint coordinates must be numbers") from exc
        if not all(value == value and abs(value) != float("inf") for value in (x, y, visibility)):
            raise HTTPException(400, detail="keypoint coordinates must be finite")
        normalized.append([round(x, 2), round(y, 2), int(round(visibility))])
    return normalized


def _resolve_bbox(
    *,
    x1: int | None,
    y1: int | None,
    x2: int | None,
    y2: int | None,
    polygon: list[list[int]] | None,
) -> tuple[int, int, int, int]:
    coords = (x1, y1, x2, y2)
    if any(value is None for value in coords):
        if polygon is None:
            raise HTTPException(
                400,
                detail="x1, y1, x2, y2 are required when no maskPolygon is provided",
            )
        return _polygon_bbox(polygon)
    return int(x1), int(y1), int(x2), int(y2)  # type: ignore[arg-type]


@router.post("/detect", status_code=201)
async def create_detection(
    file: UploadFile = File(...),
    categories: str = Form(...),
    project_id: str = Form(""),
    extra_state: str = Form(""),
    extra_instructions: str = Form(""),
    category_instructions: str = Form(""),
    prompt_template: str = Form(""),
    use_vlm: bool = Form(False),
    model_provider: str = Form(""),
    disable_thinking: bool = Form(True),
    use_sam2: bool = Form(False),
    use_sam3: bool = Form(False),
    sam2_score_threshold: float = Form(0.0, ge=0.0, le=1.0),
    sam3_text: str = Form(""),
    use_sam3_seg: bool = Form(True),
    sam3_threshold: float = Form(0.5, ge=0.0, le=1.0),
    sam3_mask_threshold: float = Form(0.5, ge=0.0, le=1.0),
    yolo_job_id: str = Form(""),
    yolo_token: str = Form(""),
    yolo_conf: float = Form(0.25, ge=0.0, le=1.0),
    yolo_iou: float = Form(0.45, ge=0.0, le=1.0),
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, detail="File must be an image")

    try:
        project_uuid = resolve_project_id(repo.db, project_id)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc

    file.file.seek(0, 2)
    size_mb = file.file.tell() / (1024 * 1024)
    file.file.seek(0)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(400, detail=f"File exceeds {settings.max_upload_size_mb}MB limit")

    try:
        cat_list: list[str] = json.loads(categories)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, detail="categories must be a JSON array") from exc
    provider = model_provider.strip().lower()
    if not cat_list and provider != "yolo":
        raise HTTPException(400, detail="categories cannot be empty")

    yolo_model: tuple[str, str] | None = None
    if provider == "yolo":
        from ...services.yolo_prelabel import resolve_yolo_model

        try:
            yolo_model = resolve_yolo_model(
                repo.db,
                job_id=yolo_job_id,
                token=yolo_token,
            )
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc

    parsed_extra_state = None
    if extra_state.strip():
        if len(extra_state) > 16_384:
            raise HTTPException(400, detail="extra_state exceeds 16KB")
        try:
            parsed_extra_state = json.loads(extra_state)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, detail="extra_state must be valid JSON") from exc
        if not isinstance(parsed_extra_state, (dict, list, str)):
            raise HTTPException(400, detail="extra_state must be a JSON object, array, or string")
    if len(extra_instructions) > 4_000:
        raise HTTPException(400, detail="extra_instructions exceeds 4000 characters")
    if len(prompt_template) > 2_000:
        raise HTTPException(400, detail="prompt_template exceeds 2000 characters")

    parsed_category_instructions = None
    if category_instructions.strip():
        if len(category_instructions) > 8_192:
            raise HTTPException(400, detail="category_instructions exceeds 8KB")
        try:
            parsed_category_instructions = json.loads(category_instructions)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, detail="category_instructions must be valid JSON") from exc
        if not isinstance(parsed_category_instructions, dict):
            raise HTTPException(400, detail="category_instructions must be a JSON object")
        if not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in parsed_category_instructions.items()
        ):
            raise HTTPException(400, detail="category_instructions values must be strings")
        if any(len(value) > 1_000 for value in parsed_category_instructions.values()):
            raise HTTPException(400, detail="each category instruction exceeds 1000 characters")

    filepath, safe_name = _save_upload(file)
    original_name = Path(file.filename).name  # type: ignore[arg-type]

    try:
        if provider == "yolo" and yolo_model is not None:
            detection = await process_yolo_detection(
                filepath=filepath,
                original_name=original_name,
                categories=cat_list,
                model_path=yolo_model[0],
                model_name=yolo_model[1],
                conf=yolo_conf,
                iou=yolo_iou,
                repo=repo,
                project_id=project_uuid,
            )
        else:
            detection = await process_detection(
                filepath=filepath,
                original_name=original_name,
                categories=cat_list,
                params=DetectionParams(
                    use_vlm=use_vlm,
                    model_provider=model_provider,
                    disable_thinking=disable_thinking,
                    extra_state=parsed_extra_state,
                    extra_instructions=extra_instructions,
                    category_instructions=parsed_category_instructions,
                    prompt_template=prompt_template,
                    use_sam2=use_sam2,
                    use_sam3=use_sam3,
                    sam2_score_threshold=sam2_score_threshold,
                    sam3_text=sam3_text,
                    use_sam3_seg=use_sam3_seg,
                    sam3_threshold=sam3_threshold,
                    sam3_mask_threshold=sam3_mask_threshold,
                ),
                repo=repo,
                project_id=project_uuid,
            )
    except AppError as exc:
        Path(filepath).unlink(missing_ok=True)
        raise HTTPException(exc.status_code, detail=exc.detail) from exc
    except Exception:
        Path(filepath).unlink(missing_ok=True)
        raise

    return APIResponse(
        data=DetectionOut.model_validate(detection).model_dump(by_alias=True),
    )


@router.get("/detections")
def list_detections(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100000, validation_alias="pageSize"),
    project_id: str = Query("", validation_alias="projectId"),
    review_status: str = Query("", validation_alias="reviewStatus"),
    empty: str = Query("", alias="empty"),
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    try:
        project_uuid = resolve_project_id(repo.db, project_id) if project_id else None
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    empty_value = empty.strip().lower()
    if empty_value not in ("", "true", "false"):
        raise HTTPException(400, detail="empty must be 'true' or 'false'")
    items, total = repo.list(
        page=page,
        page_size=page_size,
        project_id=project_uuid,
        review_status=review_status or None,
        is_empty=(empty_value == "true") if empty_value else None,
    )
    return APIResponse(
        data=[DetectionListItem.model_validate(d).model_dump(by_alias=True) for d in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post("/detections/delete-bulk")
def delete_detections_bulk(
    body: DeleteBulkIn,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    if not body.detection_ids:
        raise HTTPException(400, detail="detectionIds cannot be empty")
    detections, missing = repo.delete_many(body.detection_ids)
    for det in detections:
        try:
            Path(det.image_path).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not delete image file: %s", det.image_path)
    repo.db.commit()
    return APIResponse(data={"deleted": len(detections), "missing": missing})


@router.get("/detections/{detection_id}")
def get_detection(
    detection_id: str,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    return APIResponse(
        data=DetectionOut.model_validate(det).model_dump(by_alias=True),
    )


@router.post("/detections/{detection_id}/review")
def review_detection(
    detection_id: str,
    body: ReviewStatusIn,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    det.review_status = body.status
    repo.update_detection(det, commit=True)
    return APIResponse(data=DetectionOut.model_validate(det).model_dump(by_alias=True))


@router.post("/detections/{detection_id}/empty")
def mark_detection_empty(
    detection_id: str,
    body: MarkEmptyIn,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    if body.is_empty:
        repo.replace_boxes(str(det.id), [])
        det.is_empty = True
        det.empty_reason = "manual"
        det.review_status = ReviewStatus.accepted
    else:
        det.is_empty = False
        det.empty_reason = None
        det.review_status = ReviewStatus.pending
    repo.update_detection(det, commit=True)
    return APIResponse(data=DetectionOut.model_validate(det).model_dump(by_alias=True))


@router.post("/detections/{detection_id}/redetect")
async def redetect_detection(
    detection_id: str,
    body: RedetectIn,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    if not Path(det.image_path).exists():
        raise HTTPException(404, "Image file not found")

    categories = [item.strip() for item in (body.categories or det.categories) if item.strip()]
    if not categories:
        raise HTTPException(400, "categories cannot be empty")

    new_detection = await process_detection(
        filepath=det.image_path,
        original_name=det.image_name,
        categories=categories,
        params=DetectionParams(
            use_vlm=body.use_vlm,
            model_provider=body.model_provider,
            extra_state=body.extra_state,
            extra_instructions=body.extra_instructions,
            category_instructions=body.category_instructions,
            prompt_template=body.prompt_template,
            use_sam2=body.use_sam2,
            use_sam3=body.use_sam3,
            sam2_score_threshold=body.sam2_score_threshold,
            sam3_text=body.sam3_text,
            use_sam3_seg=body.use_sam3_seg,
            sam3_threshold=body.sam3_threshold,
            sam3_mask_threshold=body.sam3_mask_threshold,
        ),
        repo=repo,
        project_id=det.project_id,
    )

    box_dicts = [
        {
            "class_name": box.class_name,
            "x1": box.x1,
            "y1": box.y1,
            "x2": box.x2,
            "y2": box.y2,
            "confidence": box.confidence,
            "mask_polygon": box.mask_polygon,
        }
        for box in new_detection.boxes
    ]
    repo.replace_boxes(str(det.id), box_dicts)
    det.model_name = new_detection.model_name
    det.model_type = new_detection.model_type
    det.elapsed_ms = new_detection.elapsed_ms
    det.categories = categories
    det.is_empty = len(box_dicts) == 0
    det.empty_reason = new_detection.empty_reason if det.is_empty else None
    det.review_status = ReviewStatus.pending
    repo.delete(new_detection)
    repo.db.commit()
    repo.db.refresh(det)
    return APIResponse(data=DetectionOut.model_validate(det).model_dump(by_alias=True))


@router.post("/detections/{detection_id}/delete", status_code=204)
def delete_detection(
    detection_id: str,
    repo: DetectionRepository = Depends(get_repo),
) -> None:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    try:
        Path(det.image_path).unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not delete image file: %s", det.image_path)
    repo.delete(det, commit=True)


@router.post("/detections/{detection_id}/boxes/{box_id}/delete", status_code=204)
def delete_box(
    detection_id: str,
    box_id: str,
    repo: DetectionRepository = Depends(get_repo),
) -> None:
    box = repo.get_box(detection_id, box_id)
    if not box:
        raise NotFoundError("DetectionBox", box_id)
    repo.delete_box(box)
    det = repo.get_by_id(detection_id)
    if det is not None and repo.count_boxes(detection_id) == 0:
        det.is_empty = True
        det.empty_reason = "no_objects"
        repo.update_detection(det, commit=True)
    else:
        repo.db.commit()


@router.post("/detections/{detection_id}/boxes", status_code=201)
def add_box(
    detection_id: str,
    body: AddBoxBody,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    polygon = _validate_polygon(body.mask_polygon)
    angle = _validate_angle(body.angle)
    keypoints = _validate_keypoints(body.keypoints)
    x1, y1, x2, y2 = _resolve_bbox(
        x1=body.x1,
        y1=body.y1,
        x2=body.x2,
        y2=body.y2,
        polygon=polygon,
    )
    boxes = repo.add_boxes(
        detection_id,
        [
            {
                "class_name": body.class_name,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "mask_polygon": polygon,
                "angle": angle,
                "keypoints": keypoints,
            }
        ],
    )
    det.is_empty = False
    det.empty_reason = None
    repo.update_detection(det, commit=True)
    return APIResponse(data=DetectionBoxOut.model_validate(boxes[0]).model_dump(by_alias=True))


@router.put("/detections/{detection_id}/boxes")
def replace_boxes(
    detection_id: str,
    body: ReplaceBoxesBody,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    payload = []
    for item in body.boxes:
        polygon = _validate_polygon(item.mask_polygon)
        x1, y1, x2, y2 = _resolve_bbox(
            x1=item.x1,
            y1=item.y1,
            x2=item.x2,
            y2=item.y2,
            polygon=polygon,
        )
        payload.append(
            {
                "class_name": item.class_name,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "mask_polygon": polygon,
                "angle": _validate_angle(item.angle),
                "keypoints": _validate_keypoints(item.keypoints),
            }
        )
    repo.replace_boxes(detection_id, payload)
    det.is_empty = not body.boxes
    det.empty_reason = "no_objects" if det.is_empty else None
    repo.update_detection(det, commit=True)
    return APIResponse(data={"ok": True, "count": len(body.boxes)})


class FilterSettingsBody(BaseSchema):
    filter_mode: FilterMode
    filter_nms_iou: float | None = None


@router.put("/detections/{detection_id}/filter-settings")
def save_filter_settings(
    detection_id: str,
    body: FilterSettingsBody,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    det.filter_mode = body.filter_mode
    det.filter_nms_iou = body.filter_nms_iou
    repo.update_detection(det, commit=True)
    return APIResponse(data={"ok": True})


@router.put("/detections/{detection_id}/boxes/{box_id}")
def update_box(
    detection_id: str,
    box_id: str,
    body: UpdateBoxBody,
    repo: DetectionRepository = Depends(get_repo),
) -> APIResponse:
    box = repo.get_box(detection_id, box_id)
    if not box:
        raise NotFoundError("DetectionBox", box_id)

    provided = body.model_fields_set
    if not provided:
        raise HTTPException(400, detail="No fields to update")

    if "class_name" in provided:
        class_name = (body.class_name or "").strip()
        if not class_name:
            raise HTTPException(400, detail="className cannot be empty")
        if len(class_name) > 256:
            raise HTTPException(400, detail="className exceeds 256 characters")
        box.class_name = class_name

    polygon: list[list[int]] | None | object = _UNSET
    if "mask_polygon" in provided:
        polygon = _validate_polygon(body.mask_polygon)

    coord_names = ("x1", "y1", "x2", "y2")
    provided_coords = [name for name in coord_names if name in provided]
    if (
        provided_coords
        and len(provided_coords) != len(coord_names)
        and (polygon is _UNSET or polygon is None)
    ):
        raise HTTPException(400, detail="All coordinates are required for a bbox update")

    if len(provided_coords) == len(coord_names):
        x1, y1, x2, y2 = _resolve_bbox(
            x1=body.x1,
            y1=body.y1,
            x2=body.x2,
            y2=body.y2,
            polygon=None,
        )
        box.x1, box.y1, box.x2, box.y2 = x1, y1, x2, y2
    elif isinstance(polygon, list):
        box.x1, box.y1, box.x2, box.y2 = _polygon_bbox(polygon)

    if polygon is not _UNSET:
        box.mask_polygon = polygon

    if "angle" in provided:
        box.angle = _validate_angle(body.angle)
    if "keypoints" in provided:
        box.keypoints = _validate_keypoints(body.keypoints)

    repo.update_box(box, commit=True)
    return APIResponse(data={"ok": True})


@router.get("/detections/{detection_id}/image")
def get_detection_image(
    detection_id: str,
    repo: DetectionRepository = Depends(get_repo),
):
    det = repo.get_by_id(detection_id)
    if not det:
        raise NotFoundError("Detection", detection_id)
    path = Path(det.image_path)
    if not path.exists():
        raise HTTPException(404, "Image file not found")
    return FileResponse(str(path))


def _status_payload(status: dict) -> dict:
    return {
        "loaded": status["state"] == "loaded",
        "state": status["state"],
        "mode": status.get("mode", "remote"),
        "model": status.get("model", ""),
        "stage": status.get("stage", ""),
        "progress": status.get("progress", 0),
        "error": status.get("error", ""),
    }


@router.get("/model/status")
def model_status() -> APIResponse:
    status = get_jev_status()
    local = model_manager.merge_status("vlm", get_local_model_status())
    return APIResponse(
        data={
            **_status_payload(status),
            "fallback": {
                "state": local["state"],
                "stage": local["stage"],
                "progress": local["progress"],
                "error": local["error"],
            },
        }
    )


@router.post("/model/unload", status_code=204)
def model_unload() -> None:
    # Jev is a remote API and has no local state to unload. This endpoint only
    # releases the local LocateAnything fallback when it has been loaded.
    if is_model_loaded():
        unload_model()
    model_manager.reset("vlm")


@router.get("/model/download/status")
def download_status() -> APIResponse:
    return APIResponse(data=model_manager.get_all_status())


@router.post("/model/{kind}/download", status_code=202)
def download_model(kind: str) -> APIResponse:
    try:
        status = model_manager.start_download(kind)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    return APIResponse(data=status)


@router.get("/model/sam2/status")
def sam2_status() -> APIResponse:
    status = get_sam2_status()
    return APIResponse(
        data={
            "loaded": status["state"] == "loaded",
            "state": status["state"],
            "stage": status["stage"],
            "progress": status["progress"],
            "error": status["error"],
        }
    )


@router.post("/model/sam2/unload", status_code=204)
def sam2_unload() -> None:
    if is_sam_loaded():
        unload_sam()
    model_manager.reset("sam2")


@router.get("/model/sam3/status")
def sam3_status() -> APIResponse:
    import urllib.request

    try:
        resp = urllib.request.urlopen("http://127.0.0.1:8002/health", timeout=2)
        import json as _json

        data = _json.loads(resp.read())
        status = data.get("status", "unloaded")
        return APIResponse(data={"loaded": status == "loaded", "status": status})
    except Exception:
        return APIResponse(data={"loaded": False, "status": "unloaded"})


@router.get("/model/events")
async def model_events():
    """SSE endpoint that pushes Jev, local fallback, SAM2, and SAM3 status."""

    async def event_stream():
        import urllib.request

        prev = ""
        # Fast poll during startup, slow down once all models are stable
        fast_interval = 1.5
        slow_interval = 10.0
        stable_count = 0
        prev_sam3: dict = {"loaded": False, "status": "unloaded"}

        while True:
            # Jev is the primary provider; vlm is the local fallback state.
            jev = get_jev_status()
            vlm = model_manager.merge_status("vlm", get_local_model_status())
            sam2 = model_manager.merge_status("sam2", get_sam2_status())

            # SAM3 status — keep previous value on transient health check failure
            # (SAM3's WSGI server is single-threaded; /health times out during inference)
            sam3_data = prev_sam3
            try:
                resp = urllib.request.urlopen("http://127.0.0.1:8002/health", timeout=1)
                import json as _json

                data = _json.loads(resp.read())
                sam3_data = {
                    "loaded": data.get("status") == "loaded",
                    "status": data.get("status", "unloaded"),
                }
                prev_sam3 = sam3_data
            except Exception:
                pass

            sam3_data = model_manager.merge_sam3(sam3_data)
            payload = json.dumps({"jev": jev, "vlm": vlm, "sam2": sam2, "sam3": sam3_data})
            if payload != prev:
                prev = payload
                yield f"data: {payload}\n\n"

            # Use fast interval while any model is in transition, slow otherwise
            all_stable = all(
                s in ("loaded", "unloaded", "error")
                for s in (
                    jev.get("state", ""),
                    vlm.get("state", ""),
                    sam2.get("state", ""),
                    sam3_data.get("status", ""),
                )
            )
            if all_stable:
                stable_count += 1
            else:
                stable_count = 0

            interval = slow_interval if stable_count > 3 else fast_interval
            await asyncio.sleep(interval)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/model/sam3/unload", status_code=204)
def sam3_unload() -> None:
    if is_sam3_running():
        stop_sam3_server()
    model_manager.reset("sam3")
