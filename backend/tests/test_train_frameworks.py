"""Tests for classification datasets, D-FINE bundles and RKNN validation."""

from __future__ import annotations

import json
import uuid
import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401 - register all tables
from app.core.database import Base
from app.services import artifacts as artifact_service
from app.services import jobs as job_service
from app.services.trainer import (
    _build_dataset,
    _training_metrics,
    _write_classify_yaml,
)
from app.services.trainers import dfine_trainer


class FakeBox:
    def __init__(self, x1, y1, x2, y2, class_name):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.class_name = class_name
        self.mask_polygon = None


class FakeDetection:
    def __init__(self, image_path, boxes, det_id=None, categories=None, is_empty=False):
        self.id = det_id or uuid.uuid4()
        self.image_path = str(image_path)
        self.image_width = 100
        self.image_height = 100
        self.boxes = boxes
        self.categories = categories or []
        self.is_empty = is_empty
        self.status = "completed"
        self.filter_mode = None
        self.filter_nms_iou = None


@pytest.fixture()
def db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'train-frameworks.db'}",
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


def _detection(tmp_path: Path, index: int, boxes: list[FakeBox], **kwargs) -> FakeDetection:
    path = tmp_path / f"img_{index}.jpg"
    Image.new("RGB", (100, 100), (index * 20 % 256, 40, 80)).save(path)
    return FakeDetection(path, boxes, **kwargs)


class _DetectionQuery:
    def __init__(self, detections: list[FakeDetection]):
        self._detections = list(detections)

    def filter(self, *_args, **_kwargs):
        return self

    def first(self):
        return self._detections.pop(0) if self._detections else None


class _DetectionDB:
    """Return fake detections in call order for ``_build_dataset``."""

    def __init__(self, detections: list[FakeDetection]):
        self._query = _DetectionQuery(detections)

    def query(self, *_args, **_kwargs):
        return self._query


def test_classify_dataset_builds_imagefolder(tmp_path: Path):
    detections = [
        _detection(tmp_path, i, [FakeBox(10, 10, 60, 60, "cat" if i % 2 else "dog")])
        for i in range(6)
    ]
    detections.append(_detection(tmp_path, 99, [], categories=["dog"], is_empty=True))
    work_dir = tmp_path / "classify"

    total, class_map, train_n, val_n, test_n = _build_dataset(
        [str(det.id) for det in detections],
        _DetectionDB(detections),
        work_dir,
        0.7,
        0.2,
        "classify",
    )

    assert total == train_n + val_n + test_n == 7
    assert set(class_map) == {"cat", "dog"}
    for split in ("train", "val"):
        split_dir = work_dir / split
        assert split_dir.is_dir()
        for class_dir in split_dir.iterdir():
            assert class_dir.is_dir()
            assert list(class_dir.glob("*.jpg"))
    sample = next((work_dir / "train").rglob("*.jpg"))
    with Image.open(sample) as image:
        assert image.width <= 50 and image.height <= 50
    assert (work_dir / "class_map.json").is_file()

    _write_classify_yaml(work_dir, class_map)
    yaml_text = (work_dir / "data.yaml").read_text()
    assert "train: train" in yaml_text
    assert "nc: 2" in yaml_text


def test_classify_metrics_top1_top5():
    metrics = _training_metrics(
        {"metrics/accuracy_top1": 0.91, "metrics/accuracy_top5": 0.99},
        12,
        {"cat": 0, "dog": 1},
        "classify",
    )
    assert metrics["top1"] == pytest.approx(0.91)
    assert metrics["top5"] == pytest.approx(0.99)
    assert metrics["num_samples"] == 12
    assert metrics["class_map"] == {0: "cat", 1: "dog"}
    assert "mAP50" not in metrics


def test_dfine_coco_bundle(tmp_path: Path):
    detections = [
        _detection(
            tmp_path,
            i,
            [FakeBox(5, 5, 55, 55, "cat"), FakeBox(60, 60, 90, 90, "dog")],
        )
        for i in range(4)
    ]
    bundle = tmp_path / "bundle"
    summary = dfine_trainer.build_coco_dataset(detections, bundle, 0.75, 0.25)

    assert summary["total"] == 4
    assert summary["boxes"] == 8
    assert summary["classNames"] == ["cat", "dog"]
    assert (bundle / "dataset" / "classes.txt").read_text().split() == ["cat", "dog"]
    train_json = json.loads((bundle / "dataset" / "annotations" / "train.json").read_text())
    assert train_json["categories"][0]["name"] == "cat"
    assert len(train_json["images"]) == summary["counts"]["train"]
    first = train_json["annotations"][0]
    assert first["category_id"] in (1, 2)
    assert len(first["bbox"]) == 4


def test_dfine_bundle_mode_without_dependency(tmp_path: Path, db, monkeypatch):
    from app.models.train import TrainingJob

    monkeypatch.delenv("DFINE_TRAIN_COMMAND", raising=False)
    monkeypatch.setattr(
        type(artifact_service.settings),
        "project_root",
        property(lambda _self: tmp_path),
    )
    detections = [_detection(tmp_path, i, [FakeBox(10, 10, 70, 70, "cat")]) for i in range(3)]
    monkeypatch.setattr(dfine_trainer, "_load_detections", lambda *_args, **_kw: detections)

    job = TrainingJob(
        model_variant="dfine_s",
        task_type="detect",
        options={"framework": "dfine"},
        status="running",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    path = dfine_trainer.run_dfine_training(
        job_id=str(job.id),
        detection_ids=[str(det.id) for det in detections],
        db=db,
        epochs=10,
        imgsz=640,
        batch=2,
        train_ratio=0.8,
        val_ratio=0.2,
        options={"framework": "dfine", "modelVariant": "dfine_s"},
    )

    result = Path(path)
    assert result.is_file() and result.suffix == ".zip"
    with zipfile.ZipFile(result) as archive:
        names = archive.namelist()
        config = yaml.safe_load(archive.read("configs/dfine_config.yml"))
        train_script = archive.read("scripts/train.sh").decode()
    assert any(name.endswith("configs/dfine_config.yml") for name in names)
    assert any(name.endswith("scripts/train.sh") for name in names)
    assert any(name.endswith("export_static_onnx.py") for name in names)
    assert config["num_classes"] == 1
    assert config["epoches"] == 10
    assert config["train_dataloader"]["total_batch_size"] == 2
    assert "dfine_config.yml" in train_script
    db.refresh(job)
    assert job.status == "completed"
    assert job.metrics["framework"] == "dfine"
    assert job.metrics["mode"] == "bundle"


def test_rknn_validate_generates_board_bundle(db, artifact_root):
    from app.services.tools import rknn_tools

    job = job_service.create_job(db, kind="rknn_validate", title="rknn test")
    result = rknn_tools.rknn_validate(db, job, {"platform": "rk3588", "imgsz": 320})

    assert result["report"]["status"] == "script_only"
    assert result["report"]["expectedInput"]["shape"] == [1, 320, 320, 3]
    assert result["artifacts"][0]["name"].endswith(".zip")

    stored = next(artifact_root.rglob("*.zip"))
    with zipfile.ZipFile(stored) as archive:
        names = archive.namelist()
        script = archive.read("validate_rknn.py").decode()
        report = json.loads(archive.read("rknn_validation.json"))
    assert "validate_rknn.py" in names
    assert "default=320" in script
    assert "__IMGSZ__" not in script
    assert report["packages"]["rknnToolkit2"]["module"] in (True, False)
    assert report["platform"] == "rk3588"


def test_rknn_validate_rejects_unknown_platform(db, artifact_root):
    from app.services.tools import rknn_tools

    job = job_service.create_job(db, kind="rknn_validate", title="rknn test")
    with pytest.raises(ValueError):
        rknn_tools.rknn_validate(db, job, {"platform": "rk9999"})
