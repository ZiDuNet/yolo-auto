"""Tests for video auto-labelling, frame extraction tool, and RTSP validation."""

from __future__ import annotations

import json
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401 - register all tables
from app.api.routes.video import RtspProbeIn, probe_rtsp_stream
from app.core.config import settings
from app.core.database import Base
from app.models.detection import Detection, ModelType
from app.models.job import Artifact
from app.models.video import KeyFrame
from app.repositories.video import VideoRepository
from app.services import artifacts as artifact_service
from app.services import jobs as job_service
from app.services import video_service
from app.services.tools import media_tools


@pytest.fixture()
def db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'video-tools.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def artifact_root(tmp_path: Path, monkeypatch):
    root = tmp_path / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(artifact_service, "artifact_root", lambda: root)
    return root


def _write_test_video(path: Path, *, frames: int = 10, fps: int = 10) -> Path:
    width, height = 64, 48
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        pytest.skip("cv2.VideoWriter with MJPG is not available")

    rng = np.random.default_rng(7)
    try:
        for index in range(frames):
            frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                str(index),
                (5, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("test video was not written")
    return path


def test_interval_extraction_and_video_extract_zip(db, artifact_root, tmp_path: Path, monkeypatch):
    video_path = _write_test_video(tmp_path / "clip.avi")

    frames_dir = tmp_path / "frames"
    frames = video_service.extract_frames_to(
        frames_dir,
        str(video_path),
        method="interval",
        interval_seconds=0.5,
        max_frames=10,
        ssim_threshold=0,
    )
    assert [frame["frame_number"] for frame in frames] == [0, 5]
    assert all(Path(frame["image_path"]).exists() for frame in frames)

    artifact = artifact_service.adopt_path(
        db,
        kind="upload",
        name="clip.avi",
        path=video_path,
        fmt="avi",
    )
    params = {
        "input": str(artifact.id),
        "strategy": "interval",
        "interval": 0.5,
        "max_frames": 10,
        "ssim_threshold": 1.0,
    }
    job = job_service.create_job(db, kind="video_extract", params=params)

    monkeypatch.setattr(
        type(settings),
        "upload_dir",
        property(lambda _self: tmp_path / "uploads"),
    )

    result = media_tools.video_extract(db, job, params)
    assert result["frameCount"] == 2
    assert result["strategy"] == "interval"
    assert len(result["artifacts"]) == 2

    zip_artifact = db.get(Artifact, uuid.UUID(result["zipArtifactId"]))
    assert zip_artifact is not None
    zip_path = artifact_service.artifact_path(zip_artifact)
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        assert "report.json" in names
        assert len([name for name in names if name.startswith("frames/")]) == 2
        report = json.loads(archive.read("report.json"))
    assert report["frameCount"] == 2
    assert len(report["frames"]) == 2
    assert report["frames"][0]["file"].startswith("frames/")

    preview = db.get(Artifact, uuid.UUID(result["previewArtifactId"]))
    assert preview is not None
    assert artifact_service.artifact_path(preview).stat().st_size > 0


def test_stream_url_validation_rejects_local_and_bad_schemes():
    for url in ("file:///tmp/clip.mp4", "ftp://example.com/video", "/tmp/clip.mp4", ""):
        with pytest.raises(ValueError):
            video_service.validate_stream_url(url)

    assert video_service.validate_stream_url("rtsp://example.com/live")
    assert video_service.validate_stream_url("https://example.com/live.m3u8")


def test_rtsp_probe_route_returns_400_for_invalid_scheme():
    with pytest.raises(HTTPException) as exc:
        probe_rtsp_stream(RtspProbeIn(url="file:///tmp/clip.mp4"))
    assert exc.value.status_code == 400


def test_auto_label_frame_loop_persists_detections(db, tmp_path: Path, monkeypatch):
    video_repo = VideoRepository(db)
    video = video_repo.create_video(
        file_path=str(tmp_path / "source.mp4"),
        file_name="source.mp4",
        duration=1.0,
        fps=10.0,
        total_frames=4,
        width=64,
        height=48,
    )
    db.commit()

    frames: list[dict] = []
    for index in range(4):
        path = tmp_path / f"frame_{index}.jpg"
        cv2.imwrite(str(path), np.full((48, 64, 3), index * 40, dtype=np.uint8))
        frames.append(
            {
                "frame_number": index,
                "timestamp_seconds": index * 0.25,
                "image_path": str(path),
                "score": None,
            }
        )

    def fake_extract(*_args, **_kwargs):
        return frames

    seen: list[str] = []

    def fake_detect(*, filepath, image_name, categories, params, repo, project_id):
        seen.append(image_name)
        if len(seen) == 2:
            raise RuntimeError("simulated frame failure")
        detection = repo.create(
            image_path=filepath,
            image_name=image_name,
            image_width=64,
            image_height=48,
            categories=categories,
            project_id=project_id,
        )
        detection.model_type = ModelType.jev
        repo.add_boxes(
            detection.id,
            [
                {
                    "class_name": categories[0],
                    "x1": 1,
                    "y1": 2,
                    "x2": 10,
                    "y2": 12,
                    "confidence": 0.9,
                    "mask_polygon": None,
                }
            ],
        )
        repo.db.commit()
        repo.db.refresh(detection)
        return detection

    monkeypatch.setattr(video_service, "extract_frames_to", fake_extract)
    monkeypatch.setattr(video_service, "_detect_frame", fake_detect)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(type(settings), "upload_dir", property(lambda _self: upload_dir))

    params = {
        "videoId": str(video.id),
        "categories": ["person"],
        "strategy": "interval",
        "intervalSeconds": 0.25,
        "maxFrames": 4,
    }
    job = job_service.create_job(db, kind="video_autolabel", params=params)

    result = video_service.handle_video_autolabel_job(db, job, params)

    assert result["frames"] == 4
    assert result["labeledFrames"] == 3
    assert result["failedCount"] == 1
    assert len(result["detectionIds"]) == 3
    assert result["failedFrames"][0]["frameNumber"] == 1

    db.refresh(job)
    assert job.stage == "save"
    assert job.current == 4
    assert job.total == 4
    assert job.progress == 100

    detections = db.query(Detection).order_by(Detection.created_at).all()
    assert len(detections) == 3
    assert all("person" in detection.categories for detection in detections)
    assert all("@t" in detection.image_name for detection in detections)

    keyframes = db.query(KeyFrame).filter(KeyFrame.video_id == video.id).all()
    assert len(keyframes) == 4
    db.refresh(video)
    assert video.status == "completed"
