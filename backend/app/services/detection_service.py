import asyncio
import logging
import time
import uuid

from ..core.exceptions import AppError
from ..models.detection import Detection, ModelType
from ..repositories.detection import DetectionRepository
from ..schemas.detection import DetectionParams
from .detection_strategy import DetectionResult, create_strategy
from .locate_anything import is_model_loaded, unload_model
from .sam2_service import is_sam_loaded, unload_sam
from .sam3_client import is_sam3_running, stop_sam3_server

logger = logging.getLogger(__name__)


def _persist_detection(
    *,
    result: DetectionResult,
    filepath: str,
    original_name: str,
    categories: list[str],
    model_type: ModelType,
    repo: DetectionRepository,
    project_id: uuid.UUID | None,
    t0: float,
) -> Detection:
    detection = repo.create(
        image_path=filepath,
        image_name=original_name,
        image_width=result.img_w,
        image_height=result.img_h,
        categories=categories,
        model_name=result.model_name or "Jev",
        project_id=project_id,
    )
    detection.model_type = model_type
    detection.elapsed_ms = int((time.perf_counter() - t0) * 1000)
    detection.is_empty = not result.boxes
    detection.empty_reason = (
        (getattr(result, "empty_reason", None) or "no_objects") if detection.is_empty else None
    )

    polys = result.polygons
    box_dicts: list[dict] = [
        {
            "class_name": b.get("class_name") or categories[0] or "object",
            "x1": b["x1"],
            "y1": b["y1"],
            "x2": b["x2"],
            "y2": b["y2"],
            "confidence": b.get("confidence"),
            "mask_polygon": polys[i] if i < len(polys) else None,
            "angle": b.get("angle"),
            "keypoints": b.get("keypoints"),
        }
        for i, b in enumerate(result.boxes)
    ]

    repo.add_boxes(str(detection.id), box_dicts)
    repo.db.commit()
    repo.db.refresh(detection)
    return detection


async def process_detection(
    filepath: str,
    original_name: str,
    categories: list[str],
    params: DetectionParams,
    repo: DetectionRepository,
    project_id: uuid.UUID | None = None,
) -> Detection:
    """Orchestrates model offloading, inference strategy, and database persistence."""

    # 1. Unload the competing model to free GPU memory
    if params.use_sam3:
        if is_model_loaded():
            unload_model()
        if is_sam_loaded():
            unload_sam()
    else:
        if is_sam3_running():
            stop_sam3_server()

    # 2. Setup strategy
    strategy = create_strategy(
        use_sam2=params.use_sam2,
        use_sam3=params.use_sam3,
        use_vlm=params.use_vlm,
        model_provider=params.model_provider,
    )
    strategy_kwargs = {
        "disable_thinking": params.disable_thinking,
        "sam2_score_threshold": params.sam2_score_threshold,
        "use_sam3_seg": params.use_sam3_seg,
        "sam3_threshold": params.sam3_threshold,
        "sam3_mask_threshold": params.sam3_mask_threshold,
        "extra_state": params.extra_state,
        "extra_instructions": params.extra_instructions,
        "category_instructions": params.category_instructions,
        "prompt_template": params.prompt_template,
        "sam3_text": params.sam3_text,
    }

    t0 = time.perf_counter()

    # 3. Execute inference
    try:
        result = await asyncio.to_thread(strategy.detect, filepath, categories, **strategy_kwargs)
    except AppError:
        raise
    except Exception as exc:
        logger.exception("Inference failed")
        raise AppError("Inference failed", 500) from exc

    # 4. Transactional persistence
    if params.use_sam3:
        model_type = ModelType.sam3
    elif params.use_sam2:
        model_type = ModelType.jev_sam2 if result.provider.startswith("jev") else ModelType.vlm_sam2
    elif result.used_sam3:
        model_type = ModelType.jev_sam3
    elif result.provider == "jev":
        model_type = ModelType.jev
    else:
        model_type = ModelType.vlm

    return _persist_detection(
        result=result,
        filepath=filepath,
        original_name=original_name,
        categories=categories,
        model_type=model_type,
        repo=repo,
        project_id=project_id,
        t0=t0,
    )


async def process_yolo_detection(
    filepath: str,
    original_name: str,
    categories: list[str],
    model_path: str,
    model_name: str,
    conf: float,
    iou: float,
    repo: DetectionRepository,
    project_id: uuid.UUID | None = None,
) -> Detection:
    """Run YOLO pre-annotation and persist the resulting boxes."""
    from .yolo_prelabel import predict_boxes

    t0 = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            predict_boxes,
            filepath,
            model_path=model_path,
            categories=categories,
            conf=conf,
            iou=iou,
        )
    except AppError:
        raise
    except Exception as exc:
        logger.exception("YOLO pre-annotation failed")
        raise AppError("YOLO pre-annotation failed", 500) from exc

    boxes = result["boxes"]
    effective_categories = categories or sorted(
        {str(box.get("class_name", "")).strip() for box in boxes if box.get("class_name")}
    )
    detection_result = DetectionResult(
        boxes=boxes,
        img_w=result["img_w"],
        img_h=result["img_h"],
        model_name=model_name,
        provider="yolo",
    )
    return _persist_detection(
        result=detection_result,
        filepath=filepath,
        original_name=original_name,
        categories=effective_categories,
        model_type=ModelType.yolo,
        repo=repo,
        project_id=project_id,
        t0=t0,
    )
