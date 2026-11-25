"""End-to-end dataset import: split layouts, auto detection, and DB metadata."""

from __future__ import annotations

import io
import shutil
import time
import uuid
import zipfile
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.models  # noqa: F401
from app.api.deps import get_repo
from app.api.routes import import_dataset as import_routes
from app.api.routes.import_dataset import router as import_router
from app.core.database import Base
from app.models.detection import Detection
from app.models.project import Project
from app.repositories.detection import DetectionRepository
from app.services.dataset_import import detect_format, import_dataset
from app.services.dataset_import.helpers import upload_dir_override
from app.services.dataset_import.yolo import parse_yolo_zip
from app.services.dataset_import.yolo_obb import parse_yolo_obb_zip
from app.services.dataset_import.yolo_pose import parse_yolo_pose_zip
from app.services.dataset_import.yolo_seg import parse_yolo_seg_zip


def _image_bytes(size: tuple[int, int] = (32, 24)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "JPEG")
    return buffer.getvalue()


def _zip_dataset(root: Path, files: dict[str, bytes | str]) -> Path:
    path = root / "dataset.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


@pytest.fixture
def split_zip(tmp_path: Path) -> Path:
    return _zip_dataset(
        tmp_path,
        {
            "data.yaml": "path: .\ntrain: train/images\nval: valid/images\n"
            "nc: 2\nnames: ['reflection','clothes']\n",
            "train/images/a.jpg": _image_bytes(),
            "train/labels/a.txt": "1 0.5 0.5 0.4 0.6\n",
            "valid/images/b.jpg": _image_bytes(),
            "valid/labels/b.txt": "",
        },
    )


def test_detect_format_handles_split_directories(split_zip: Path, tmp_path: Path) -> None:
    extract = tmp_path / "extract"
    with zipfile.ZipFile(split_zip) as archive:
        archive.extractall(extract)
    assert detect_format(str(extract)) == "yolo"


def test_parse_yolo_split_layout_and_names_list(split_zip: Path, tmp_path: Path) -> None:
    extract = tmp_path / "extract"
    with zipfile.ZipFile(split_zip) as archive:
        archive.extractall(extract)

    with upload_dir_override(tmp_path / "uploads"):
        items = parse_yolo_zip(str(extract))

    assert len(items) == 2
    by_name = {item["image_name"]: item for item in items}
    assert by_name["a.jpg"]["boxes"][0]["class_name"] == "clothes"
    assert by_name["b.jpg"]["boxes"] == []


def test_duplicate_stems_across_splits_use_their_own_labels(tmp_path: Path) -> None:
    archive = _zip_dataset(
        tmp_path,
        {
            "data.yaml": "names: ['cat','dog']\nnc: 2\n",
            "train/images/same.jpg": _image_bytes(),
            "train/labels/same.txt": "0 0.5 0.5 0.2 0.2\n",
            "valid/images/same.jpg": _image_bytes(),
            "valid/labels/same.txt": "1 0.5 0.5 0.2 0.2\n",
        },
    )
    extract = tmp_path / "duplicate-extract"
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(extract)

    with upload_dir_override(tmp_path / "duplicate-uploads"):
        items = parse_yolo_zip(str(extract))

    assert sorted(item["boxes"][0]["class_name"] for item in items) == ["cat", "dog"]


def test_import_dataset_sets_empty_review_and_project_categories(
    split_zip: Path, tmp_path: Path
) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'flow.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        project = Project(name="clothes", categories=["existing"])
        db.add(project)
        db.commit()
        db.refresh(project)

        progress: list[tuple[int, int, dict]] = []
        with upload_dir_override(tmp_path / "uploads"):
            ids = import_dataset(
                db,
                DetectionRepository(db),
                str(split_zip),
                "auto",
                project_id=project.id,
                review_status="accepted",
                on_progress=lambda done, total, stats: progress.append((done, total, stats)),
            )

        db.refresh(project)
        detections = db.query(Detection).filter(Detection.project_id == project.id).all()

    engine.dispose()

    assert len(ids) == 2
    assert progress[0][0] == 0 and progress[-1][0] == 2
    assert progress[-1][2]["detectedFormat"] == "yolo"
    assert progress[-1][2]["boxCount"] == 1
    assert progress[-1][2]["emptyCount"] == 1
    assert project.categories == ["existing", "clothes"]
    assert sum(1 for det in detections if det.is_empty) == 1
    assert all(det.review_status == "accepted" for det in detections)
    assert sorted(cat for det in detections for cat in det.categories) == ["clothes"]


@pytest.mark.parametrize(
    ("file_name", "label", "parser"),
    [
        ("seg.zip", "0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n", parse_yolo_seg_zip),
        ("obb.zip", "0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n", parse_yolo_obb_zip),
        (
            "pose.zip",
            "0 0.5 0.5 0.4 0.6 0.4 0.3 2 0.6 0.3 2 0.6 0.5 2\n",
            parse_yolo_pose_zip,
        ),
    ],
)
def test_split_layout_parsers_support_pose_obb_and_seg(
    tmp_path: Path,
    file_name: str,
    label: str,
    parser,
) -> None:
    archive = _zip_dataset(
        tmp_path,
        {
            "data.yaml": "names: ['person']\nkpt_shape: [3, 3]\n",
            "train/images/a.jpg": _image_bytes(),
            "train/labels/a.txt": label,
            "valid/images/b.jpg": _image_bytes(),
        },
    )
    extract = tmp_path / file_name.replace(".zip", "")
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(extract)

    with upload_dir_override(tmp_path / f"uploads-{file_name}"):
        items = parser(str(extract))

    assert len(items) == 2
    by_name = {item["image_name"]: item for item in items}
    assert by_name["b.jpg"]["boxes"] == []
    box = by_name["a.jpg"]["boxes"][0]
    assert box["class_name"] == "person"
    if parser is parse_yolo_pose_zip:
        assert len(box["keypoints"]) == 3
    elif parser is parse_yolo_obb_zip:
        assert box["angle"] is not None
    else:
        assert box["mask_polygon"]


def test_chunked_import_creates_project_and_reports_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = create_engine(
        f"sqlite:///{tmp_path / 'api.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    uploads = tmp_path / "uploads"

    def _fake_save(src: str, original_name: str) -> str:
        uploads.mkdir(parents=True, exist_ok=True)
        destination = uploads / f"{uuid.uuid4().hex}_{original_name}"
        shutil.copy2(src, destination)
        return str(destination)

    def _progress_path(import_id: str) -> Path:
        directory = tmp_path / "progress"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{import_id}.json"

    monkeypatch.setattr("app.services.dataset_import.yolo.save_image", _fake_save)
    monkeypatch.setattr(import_routes, "CHUNK_DIR", tmp_path / "chunks")
    monkeypatch.setattr(import_routes, "SessionLocal", session_factory)
    monkeypatch.setattr(import_routes, "_progress_path", _progress_path)
    monkeypatch.setattr(import_routes, "ACTIVE_IMPORTS", {})

    payload = _zip_bytes(
        {
            "data.yaml": "names: ['reflection','clothes']\nnc: 2\n",
            "train/images/a.jpg": _image_bytes(),
            "train/labels/a.txt": "1 0.5 0.5 0.4 0.6\n",
            "valid/images/b.jpg": _image_bytes(),
        }
    )

    app = FastAPI()
    app.include_router(import_router)
    app.dependency_overrides[get_repo] = lambda: DetectionRepository(session_factory())
    with TestClient(app) as client:
        init = client.post(
            "/api/v1/datasets/import/chunk/init",
            json={
                "fileName": "clothes.zip",
                "totalSize": len(payload),
                "chunkSize": 1024 * 1024,
                "format": "auto",
                "newProjectName": "Imported clothes",
                "markReviewed": True,
            },
        )
        assert init.status_code == 200, init.text
        upload_id = init.json()["data"]["uploadId"]

        chunk = client.post(
            f"/api/v1/datasets/import/chunk/{upload_id}/0",
            content=payload,
        )
        assert chunk.status_code == 200, chunk.text
        complete = client.post(f"/api/v1/datasets/import/chunk/{upload_id}/complete")
        assert complete.status_code == 200, complete.text

        progress = {}
        for _ in range(100):
            progress = client.get(f"/api/v1/datasets/import/{upload_id}/progress").json()["data"]
            if progress["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

    with Session(engine) as db:
        project = db.query(Project).filter(Project.name == "Imported clothes").one()
        detections = db.query(Detection).filter(Detection.project_id == project.id).all()
        project_id = str(project.id)
        project_categories = project.categories
        detection_categories = sorted(cat for det in detections for cat in det.categories)
        empty_count = sum(1 for det in detections if det.is_empty)
        reviewed = all(det.review_status == "accepted" for det in detections)

    engine.dispose()

    assert progress["status"] == "completed", progress
    assert progress["detectedFormat"] == "yolo"
    assert progress["boxCount"] == 1
    assert progress["emptyCount"] == 1
    assert progress["projectId"] == project_id
    assert len(detections) == 2
    assert empty_count == 1
    assert reviewed is True
    assert project_categories == ["clothes"]
    assert detection_categories == ["clothes"]


def _zip_bytes(files: dict[str, bytes | str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()
