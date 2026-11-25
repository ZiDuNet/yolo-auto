"""Manual polygon boxes and project category rename/merge."""

from __future__ import annotations

import io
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
from app.api.routes.projects import router as projects_router
from app.core.database import Base, get_db
from app.models.detection import Detection, DetectionBox
from app.models.project import Project
from app.repositories.detection import DetectionRepository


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
    app.include_router(projects_router)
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
    project_id=None,
    categories: list[str] | None = None,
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
        categories=categories or ["cat"],
        project_id=project_id,
    )
    if boxes:
        repo.add_boxes(str(detection.id), boxes)
    session.commit()
    session.refresh(detection)
    return detection


def _create_project(session: Session, categories: list[str]) -> Project:
    project = Project(name="Test project", categories=categories)
    session.add(project)
    session.commit()
    session.refresh(project)
    return project


def _plain_box(class_name: str, coords: tuple[int, int, int, int] = (10, 10, 50, 50)) -> dict:
    x1, y1, x2, y2 = coords
    return {"class_name": class_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def test_add_polygon_derives_bbox_and_exports_segmentation(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    detection = _create_detection(session, tmp_path, name="poly.jpg")
    polygon = [[10, 20], [60, 20], [60, 80], [10, 80]]

    response = client.post(
        f"/api/v1/detections/{detection.id}/boxes",
        json={"className": "cat", "maskPolygon": polygon},
    )

    assert response.status_code == 201, response.text
    data = response.json()["data"]
    assert (data["x1"], data["y1"], data["x2"], data["y2"]) == (10, 20, 60, 80)
    assert data["maskPolygon"] == polygon

    export = client.post(
        "/api/v1/detections/export-batch",
        json={"detectionIds": [str(detection.id)], "format": "yolo-seg"},
    )
    assert export.status_code == 200
    with zipfile.ZipFile(io.BytesIO(export.content)) as archive:
        label = archive.read("labels/poly.txt").decode().strip()
    # class id + 4 polygon points (8 normalized coordinates)
    assert len(label.split()) == 9


def test_add_polygon_requires_three_points(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    detection = _create_detection(session, tmp_path, name="bad.jpg")

    response = client.post(
        f"/api/v1/detections/{detection.id}/boxes",
        json={"className": "cat", "maskPolygon": [[10, 10], [20, 20]]},
    )

    assert response.status_code == 400
    assert "3 points" in response.json()["detail"]


def test_add_box_without_coords_or_polygon_is_rejected(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    detection = _create_detection(session, tmp_path, name="missing.jpg")

    response = client.post(
        f"/api/v1/detections/{detection.id}/boxes",
        json={"className": "cat"},
    )

    assert response.status_code == 400


def test_partial_update_class_name_keeps_geometry(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    polygon = [[10, 20], [60, 20], [60, 80]]
    detection = _create_detection(
        session,
        tmp_path,
        name="rename-box.jpg",
        boxes=[{**_plain_box("cat"), "mask_polygon": polygon}],
    )
    box = detection.boxes[0]

    response = client.put(
        f"/api/v1/detections/{detection.id}/boxes/{box.id}",
        json={"className": "dog"},
    )

    assert response.status_code == 200, response.text
    session.expire_all()
    stored = session.get(DetectionBox, box.id)
    assert stored is not None
    assert stored.class_name == "dog"
    assert (stored.x1, stored.y1, stored.x2, stored.y2) == (10, 10, 50, 50)
    assert stored.mask_polygon == polygon


def test_update_polygon_recomputes_bbox(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    detection = _create_detection(
        session,
        tmp_path,
        name="update-poly.jpg",
        boxes=[{**_plain_box("cat"), "mask_polygon": [[10, 10], [50, 10], [50, 50]]}],
    )
    box = detection.boxes[0]
    polygon = [[5, 8], [25, 8], [25, 40]]

    response = client.put(
        f"/api/v1/detections/{detection.id}/boxes/{box.id}",
        json={"maskPolygon": polygon},
    )

    assert response.status_code == 200, response.text
    session.expire_all()
    stored = session.get(DetectionBox, box.id)
    assert stored is not None
    assert stored.mask_polygon == polygon
    assert (stored.x1, stored.y1, stored.x2, stored.y2) == (5, 8, 25, 40)

    cleared = client.put(
        f"/api/v1/detections/{detection.id}/boxes/{box.id}",
        json={"maskPolygon": None},
    )
    assert cleared.status_code == 200, cleared.text
    session.expire_all()
    stored = session.get(DetectionBox, box.id)
    assert stored is not None
    assert stored.mask_polygon is None
    assert (stored.x1, stored.y1, stored.x2, stored.y2) == (5, 8, 25, 40)


def test_update_box_rejects_empty_body(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    detection = _create_detection(
        session, tmp_path, name="empty-body.jpg", boxes=[_plain_box("cat")]
    )
    box = detection.boxes[0]

    response = client.put(
        f"/api/v1/detections/{detection.id}/boxes/{box.id}",
        json={},
    )

    assert response.status_code == 400


def test_rename_category_updates_project_detections_and_boxes(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    project = _create_project(session, ["cat", "dog"])
    detection = _create_detection(
        session,
        tmp_path,
        name="rename.jpg",
        project_id=project.id,
        categories=["cat", "dog"],
        boxes=[_plain_box("cat"), _plain_box("dog", (60, 60, 90, 90))],
    )

    response = client.post(
        f"/api/v1/projects/{project.id}/categories/rename",
        json={"fromName": "cat", "toName": "feline"},
    )

    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["categories"] == ["feline", "dog"]
    assert data["boxCount"] == 2

    session.expire_all()
    stored_project = session.get(Project, project.id)
    stored_detection = session.get(Detection, detection.id)
    assert stored_project is not None and stored_project.categories == ["feline", "dog"]
    assert stored_detection is not None and stored_detection.categories == ["feline", "dog"]
    names = {box.class_name for box in session.query(DetectionBox).all()}
    assert names == {"feline", "dog"}


def test_rename_category_rejects_same_name(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    project = _create_project(session, ["cat"])

    response = client.post(
        f"/api/v1/projects/{project.id}/categories/rename",
        json={"fromName": "cat", "toName": "cat"},
    )

    assert response.status_code == 400


def test_merge_categories_dedupes_everywhere(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    project = _create_project(session, ["cat", "cat2", "dog"])
    detection = _create_detection(
        session,
        tmp_path,
        name="merge.jpg",
        project_id=project.id,
        categories=["cat", "cat2"],
        boxes=[_plain_box("cat"), _plain_box("cat2", (20, 20, 40, 40))],
    )

    response = client.post(
        f"/api/v1/projects/{project.id}/categories/merge",
        json={"fromNames": ["cat", "cat2"], "toName": "pet"},
    )

    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["categories"] == ["pet", "dog"]

    session.expire_all()
    stored_detection = session.get(Detection, detection.id)
    assert stored_detection is not None
    assert stored_detection.categories == ["pet"]
    names = [box.class_name for box in session.query(DetectionBox).all()]
    assert names == ["pet", "pet"]


def test_merge_categories_requires_sources(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    project = _create_project(session, ["cat"])

    response = client.post(
        f"/api/v1/projects/{project.id}/categories/merge",
        json={"fromNames": [], "toName": "pet"},
    )

    assert response.status_code == 400
