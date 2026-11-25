"""Media tools: extract frames from an uploaded video or video ZIP.

The handler runs in a temporary directory and only persists the final ZIP,
preview image, and a JSON report entry, so large uploads do not accumulate in
storage.
"""

from __future__ import annotations

import json
import logging
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..video_service import (
    extract_frames_to,
    extraction_backend,
    get_video_metadata,
)
from .base import artifact_path, check_cancel, progress, require_artifact, save_file
from .registry import tool

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_FRAMES = 1000
PREVIEW_COLUMNS = 4
PREVIEW_SIZE = (240, 135)


def _resolve_source(db, params: dict[str, Any], work_dir: Path) -> tuple[Path, str]:
    value = (
        params.get("input")
        or params.get("artifact")
        or params.get("artifactId")
        or params.get("file")
    )
    artifact = require_artifact(db, value)
    path = artifact_path(artifact)

    if path.suffix.lower() != ".zip":
        if path.suffix.lower() not in VIDEO_EXTS:
            raise ValueError(f"不支持的视频格式: {path.suffix or '(无扩展名)'}")
        return path, artifact.name

    extract_dir = work_dir / "input"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as archive:
        for member in archive.infolist():
            target = (extract_dir / member.filename).resolve()
            if not target.is_relative_to(extract_dir.resolve()):
                logger.warning("Skipping suspicious path in ZIP: %s", member.filename)
                continue
            archive.extract(member, extract_dir)

    candidates = [
        item
        for item in extract_dir.rglob("*")
        if item.is_file() and item.suffix.lower() in VIDEO_EXTS
    ]
    if not candidates:
        raise ValueError("压缩包中没有找到视频文件")
    video = max(candidates, key=lambda item: item.stat().st_size)
    return video, f"{artifact.name}/{video.relative_to(extract_dir).as_posix()}"


def _contact_sheet(frames: list[dict], destination: Path) -> bytes:
    thumbs: list[np.ndarray] = []
    for frame in frames[: PREVIEW_COLUMNS * 3]:
        image = cv2.imread(frame["image_path"])
        if image is None:
            continue
        thumbs.append(cv2.resize(image, PREVIEW_SIZE))
    if not thumbs:
        raise ValueError("无法生成预览图：没有可读取的帧")

    rows = (len(thumbs) + PREVIEW_COLUMNS - 1) // PREVIEW_COLUMNS
    cell_w, cell_h = PREVIEW_SIZE
    canvas = np.zeros((rows * cell_h, PREVIEW_COLUMNS * cell_w, 3), dtype=np.uint8)
    for index, thumb in enumerate(thumbs):
        row, column = divmod(index, PREVIEW_COLUMNS)
        canvas[row * cell_h : (row + 1) * cell_h, column * cell_w : (column + 1) * cell_w] = thumb

    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("预览图编码失败")
    destination.write_bytes(encoded.tobytes())
    return encoded.tobytes()


def _write_zip(
    destination: Path,
    frames: list[dict],
    report: dict[str, Any],
) -> None:
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for frame in frames:
            path = Path(frame["image_path"])
            archive.write(path, arcname=f"frames/{path.name}")
        archive.writestr(
            "report.json",
            json.dumps(report, ensure_ascii=False, indent=2),
        )


@tool(
    "video_extract",
    title="视频抽帧",
    description=(
        "上传视频或视频 ZIP，按 interval/scene/motion 抽帧，输出 frames/*.jpg、"
        "report.json 和预览拼图。适合不建项目的临时素材处理。"
    ),
    category="media",
    icon="film",
    params=[
        {
            "name": "input",
            "label": "视频文件",
            "type": "artifact",
            "required": True,
            "accept": ".zip,.mp4,.mov,.avi,.mkv,.webm,.m4v",
        },
        {
            "name": "strategy",
            "label": "抽帧策略",
            "type": "select",
            "default": "interval",
            "options": ["interval", "scene", "motion"],
        },
        {
            "name": "interval",
            "label": "间隔秒数",
            "type": "number",
            "default": 2.0,
            "help": "interval 策略使用，最小 0.1 秒",
        },
        {
            "name": "max_frames",
            "label": "最大帧数",
            "type": "number",
            "default": 200,
            "help": f"1-{MAX_FRAMES}",
        },
        {
            "name": "scene_threshold",
            "label": "scene/motion 阈值",
            "type": "number",
            "default": 30.0,
            "help": "scene 为帧差均值，motion 为累计位移阈值",
        },
        {
            "name": "ssim_threshold",
            "label": "SSIM 去重阈值",
            "type": "number",
            "default": 0.95,
            "help": "1.0 表示不去重",
        },
    ],
)
def video_extract(db, job, params: dict[str, Any]) -> dict[str, Any]:
    strategy = str(params.get("strategy") or "interval")
    if strategy not in {"interval", "scene", "motion"}:
        raise ValueError(f"不支持的抽帧策略: {strategy}")

    interval = max(0.1, float(params.get("interval", params.get("intervalSeconds", 2.0)) or 2.0))
    max_frames = int(params.get("max_frames", params.get("maxFrames", 200)) or 200)
    max_frames = max(1, min(max_frames, MAX_FRAMES))
    scene_threshold = max(
        0.0,
        float(params.get("scene_threshold", params.get("sceneThreshold", 30.0)) or 30.0),
    )
    ssim_threshold = min(
        1.0,
        max(
            0.0,
            float(params.get("ssim_threshold", params.get("ssimThreshold", 0.95)) or 0.95),
        ),
    )

    progress(db, job, percent=3, stage="prepare", message="准备视频")
    with tempfile.TemporaryDirectory(prefix="video-extract-") as temp:
        work_dir = Path(temp)
        source, display_name = _resolve_source(db, params, work_dir)
        check_cancel(db, job)

        metadata = get_video_metadata(str(source))
        frames_dir = work_dir / "frames"
        progress(db, job, percent=8, stage="extract", message="抽取视频帧")
        frames = extract_frames_to(
            frames_dir,
            str(source),
            method=strategy,
            threshold=scene_threshold,
            interval_seconds=interval,
            max_frames=max_frames,
            ssim_threshold=ssim_threshold,
            cancel_check=lambda: check_cancel(db, job),
        )
        if not frames:
            raise ValueError("未抽取到任何帧")
        check_cancel(db, job)

        report = {
            "source": {
                "artifact": display_name,
                "videoFile": source.name,
                "width": metadata.get("width"),
                "height": metadata.get("height"),
                "fps": metadata.get("fps"),
                "durationSeconds": metadata.get("duration"),
                "totalFrames": metadata.get("total_frames"),
            },
            "strategy": strategy,
            "intervalSeconds": interval,
            "sceneThreshold": scene_threshold,
            "ssimThreshold": ssim_threshold,
            "maxFrames": max_frames,
            "backend": extraction_backend(),
            "frameCount": len(frames),
            "frames": [
                {
                    "file": f"frames/{Path(frame['image_path']).name}",
                    "frameNumber": frame["frame_number"],
                    "timestampSeconds": frame["timestamp_seconds"],
                    "score": frame.get("score"),
                }
                for frame in frames
            ],
        }

        progress(db, job, percent=65, stage="package", message="打包帧与报告")
        zip_path = work_dir / "frames.zip"
        _write_zip(zip_path, frames, report)

        progress(db, job, percent=82, stage="preview", message="生成预览图")
        preview_path = work_dir / "preview.jpg"
        preview = _contact_sheet(frames, preview_path)

        check_cancel(db, job)
        progress(db, job, percent=92, stage="save", message="保存产物")
        stem = Path(source.name).stem
        zip_artifact = save_file(
            db,
            job,
            kind="dataset",
            name=f"{stem}_frames.zip",
            data=zip_path.read_bytes(),
            fmt="zip",
            meta={
                "tool": "video_extract",
                "frameCount": len(frames),
                "strategy": strategy,
                "backend": report["backend"],
            },
        )
        preview_artifact = save_file(
            db,
            job,
            kind="preview",
            name=f"{stem}_preview.jpg",
            data=preview,
            fmt="jpg",
            meta={"tool": "video_extract", "frameCount": min(len(frames), PREVIEW_COLUMNS * 3)},
        )

    return {
        "artifacts": [str(zip_artifact.id), str(preview_artifact.id)],
        "zipArtifactId": str(zip_artifact.id),
        "previewArtifactId": str(preview_artifact.id),
        "frameCount": len(frames),
        "strategy": strategy,
        "backend": report["backend"],
    }
