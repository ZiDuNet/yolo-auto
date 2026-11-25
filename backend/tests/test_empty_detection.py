"""Empty-image support: marking, filtering, bulk delete, and export exclusion."""

from __future__ import annotations

import io
import time
import uuid
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import app.models  # noqa: F401
from app.api.deps import get_repo
from app.api.routes.detection import router as detection_router
from app.api.routes.export import router as export_router
from app.core.database import Base, get_db
from app.models.detection import Detection, DetectionBox, ModelType
from app.repositories.detection import DetectionRepository
from app.services.detection_service import _persist_detection
from app.services.detection_strategy import DetectionResult
from app.services.export import export_all


@pytest.fixture
def session(tmp_path: Path) -> Iterator[Session]:
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        yield db
    engine.dispose()


@pytest.fixture
def client(session: Session) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(detection_router)
    app.include_router(export_router)
    repo = DetectionRepository(session)
    app.dependency_overrides[get_repo] = lambda: repo
    app.dependency_overrides[get_db] = lambda: session
    with TestClient(app) as test_client:
        yield test_client


def _create_detection(
    session: Session,
    tmp_path: Path,
    *,
    name: str,
    boxes: list[dict] | None = None,
) -> Detection:
    image_path = tmp_path / name
    image_path.write_bytes(b"fake image")
    repo = DetectionRepository(session)
    detection = repo.create(
        image_path=str(image_path),
        image_name=name,
        image_width=100,
        image_height=100,
        categories=["cat"],
    )
    if boxes:
        repo.add_boxes(str(detection.id), boxes)
    session.commit()
    session.refresh(detection)
    return detection


def _box() -> dict:
    return {
        "class_name": "cat",
        "x1": 10,
        "y1": 10,
        "x2": 50,
        "y2": 50,
    }


def test_mark_empty_clears_boxes_and_sets_flags(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    detection = _create_detection(session, tmp_path, name="cat.jpg", boxes=[_box()])

    response = client.post(
        f"/api/v1/detections/{detection.id}/empty",
        json={"isEmpty": True},
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["isEmpty"] is True
    assert data["emptyReason"] == "manual"
    assert data["reviewStatus"] == "accepted"
    assert data["boxes"] == []

    session.expire_all()
    stored = session.get(Detection, detection.id)
    assert stored is not None
    assert stored.is_empty is True
    assert stored.empty_reason == "manual"
    assert session.query(DetectionBox).filter_by(detection_id=detection.id).count() == 0

    restored = client.post(
        f"/api/v1/detections/{detection.id}/empty",
        json={"isEmpty": False},
    )
    assert restored.status_code == 200
    restored_data = restored.json()["data"]
    assert restored_data["isEmpty"] is False
    assert restored_data["emptyReason"] is None
    assert restored_data["reviewStatus"] == "pending"


def test_bulk_delete_removes_rows_and_images(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    first = _create_detection(session, tmp_path, name="first.jpg", boxes=[_box()])
    second = _create_detection(session, tmp_path, name="second.jpg")
    first_path = Path(first.image_path)
    second_path = Path(second.image_path)
    missing_id = str(uuid.uuid4())

    response = client.post(
        "/api/v1/detections/delete-bulk",
        json={"detectionIds": [str(first.id), str(second.id), missing_id]},
    )

    assert response.status_code == 200
    assert response.json()["data"] == {"deleted": 2, "missing": [missing_id]}
    session.expire_all()
    assert session.get(Detection, first.id) is None
    assert session.get(Detection, second.id) is None
    assert not first_path.exists()
    assert not second_path.exists()


def test_bulk_delete_rejects_empty_list(client: TestClient) -> None:
    response = client.post("/api/v1/detections/delete-bulk", json={"detectionIds": []})
    assert response.status_code == 400


def test_list_filters_empty_detections(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    normal = _create_detection(session, tmp_path, name="normal.jpg", boxes=[_box()])
    empty = _create_detection(session, tmp_path, name="empty.jpg")
    empty.is_empty = True
    empty.empty_reason = "no_objects"
    session.commit()

    empty_response = client.get("/api/v1/detections", params={"empty": "true"})
    assert empty_response.status_code == 200
    empty_payload = empty_response.json()
    assert empty_payload["total"] == 1
    assert empty_payload["data"][0]["id"] == str(empty.id)
    assert empty_payload["data"][0]["isEmpty"] is True
    assert empty_payload["data"][0]["emptyReason"] == "no_objects"

    normal_response = client.get("/api/v1/detections", params={"empty": "false"})
    assert normal_response.status_code == 200
    normal_payload = normal_response.json()
    assert normal_payload["total"] == 1
    assert normal_payload["data"][0]["id"] == str(normal.id)
    assert normal_payload["data"][0]["isEmpty"] is False


def test_list_rejects_invalid_empty_filter(client: TestClient) -> None:
    response = client.get("/api/v1/detections", params={"empty": "maybe"})
    assert response.status_code == 400


def test_export_batch_excludes_empty_detections(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    normal = _create_detection(session, tmp_path, name="normal.jpg", boxes=[_box()])
    empty = _create_detection(session, tmp_path, name="empty.jpg")
    empty.is_empty = True
    empty.empty_reason = "manual"
    session.commit()

    response = client.post(
        "/api/v1/detections/export-batch",
        json={
            "detectionIds": [str(normal.id), str(empty.id)],
            "format": "yolo",
            "excludeEmpty": True,
        },
    )

    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = archive.namelist()
        assert "images/normal.jpg" in names
        assert "images/empty.jpg" not in names
        assert "labels/normal.txt" in names
        assert "labels/empty.txt" not in names


def test_export_all_excludes_empty_detections(session: Session, tmp_path: Path) -> None:
    _create_detection(session, tmp_path, name="normal.jpg", boxes=[_box()])
    empty = _create_detection(session, tmp_path, name="empty.jpg")
    empty.is_empty = True
    session.commit()

    payload = export_all(session, format="yolo", exclude_empty=True)

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        assert "images/normal.jpg" in names
        assert "images/empty.jpg" not in names


def test_export_all_raises_when_all_detections_are_empty(session: Session, tmp_path: Path) -> None:
    empty = _create_detection(session, tmp_path, name="empty.jpg")
    empty.is_empty = True
    session.commit()

    with pytest.raises(ValueError, match="No detections available for export"):
        export_all(session, format="yolo", exclude_empty=True)


@pytest.mark.parametrize(
    ("empty_reason", "expected_reason"),
    [(None, "no_objects"), ("no_target", "no_target")],
)
def test_persist_detection_marks_empty_result(
    session: Session,
    tmp_path: Path,
    empty_reason: str | None,
    expected_reason: str,
) -> None:
    image_path = tmp_path / "nothing.jpg"
    image_path.write_bytes(b"fake image")
    result = DetectionResult(
        boxes=[],
        img_w=100,
        img_h=100,
        model_name="Jev",
        provider="jev",
        empty_reason=empty_reason,
    )

    detection = _persist_detection(
        result=result,
        filepath=str(image_path),
        original_name="nothing.jpg",
        categories=["cat"],
        model_type=ModelType.jev,
        repo=DetectionRepository(session),
        project_id=None,
        t0=time.perf_counter(),
    )

    assert detection.is_empty is True
    assert detection.empty_reason == expected_reason
    assert detection.boxes == []
