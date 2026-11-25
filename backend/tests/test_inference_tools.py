"""Tests for calibration, benchmark, model comparison and environment tools."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401 - register all tables
from app.core.database import Base
from app.models.job import Artifact
from app.services import artifacts as artifact_service
from app.services import jobs as job_service
from app.services.inference_support import (
    InputSpec,
    decode_yolo_tensor,
    preprocess_pil,
)
from app.services.tools import inference_tools


@pytest.fixture()
def db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'inference-tools.db'}",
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


def _job(db, kind: str):
    return job_service.create_job(db, kind=kind, title=f"{kind} test")


def _artifact(db, name: str, data: bytes, kind: str = "upload") -> Artifact:
    return artifact_service.save_bytes(
        db,
        kind=kind,
        name=name,
        data=data,
        fmt=Path(name).suffix.lstrip("."),
    )


def _random_image(path: Path, size: tuple[int, int] = (64, 48)) -> None:
    rng = np.random.default_rng(7)
    array = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path)


def _zip_directory(directory: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())
    return buffer.getvalue()


def _yolo_dataset_zip(tmp_path: Path, count: int = 8) -> bytes:
    root = tmp_path / "calibration-source"
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (root / "data.yaml").write_text(
        'names: {"0": "cat", "1": "dog"}\n',
        encoding="utf-8",
    )
    for index in range(count):
        _random_image(images / f"image_{index}.jpg")
        (labels / f"image_{index}.txt").write_text(
            f"{index % 2} 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )
    return _zip_directory(root)


def _image_zip(tmp_path: Path, count: int = 2) -> bytes:
    root = tmp_path / "benchmark-images"
    root.mkdir()
    for index in range(count):
        _random_image(root / f"sample_{index}.jpg")
    return _zip_directory(root)


def _tiny_identity_onnx() -> bytes:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    images = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])
    output = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 16, 16])
    node = helper.make_node("Identity", ["images"], ["output0"])
    graph = helper.make_graph([node], "tiny_identity", [images], [output])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _tiny_detection_onnx() -> bytes:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    images = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])
    output = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 2, 6])
    values = [
        4.0,
        4.0,
        20.0,
        20.0,
        0.9,
        0.0,
        12.0,
        12.0,
        28.0,
        28.0,
        0.8,
        1.0,
    ]
    constant = helper.make_tensor("boxes", TensorProto.FLOAT, [1, 2, 6], values)
    node = helper.make_node("Constant", [], ["output0"], value=constant)
    graph = helper.make_graph([node], "tiny_detection", [images], [output])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _read_json_artifact(db, artifact_id: str) -> dict:
    artifact = db.get(Artifact, uuid.UUID(artifact_id))
    assert artifact is not None
    return json.loads(artifact_service.artifact_path(artifact).read_text(encoding="utf-8"))


def test_int8_calibration_writes_zip_and_report(db, artifact_root, tmp_path: Path):
    source = _artifact(db, "calibration.zip", _yolo_dataset_zip(tmp_path))
    job = _job(db, "int8_calibration")
    result = inference_tools.int8_calibration(
        db,
        job,
        {
            "input": str(source.id),
            "count": 10,
            "imgsz": 32,
            "format": "yolo",
            "seed": 42,
        },
    )

    assert result["selected"] == 8
    assert result["requested"] == 10
    assert result["skipped"] == 0
    assert set(result["classHistogram"]) == {"cat", "dog"}
    assert len(result["artifacts"]) == 1

    artifact = db.get(Artifact, uuid.UUID(result["artifacts"][0]))
    assert artifact is not None
    assert artifact.name == "calibration_8.zip"
    with zipfile.ZipFile(artifact_service.artifact_path(artifact)) as archive:
        names = set(archive.namelist())
        assert {
            "dataset.txt",
            "dataset_absolute.txt",
            "calibration_report.json",
            "README.md",
        } <= names
        selected_files = sorted(name for name in names if name.startswith("images/"))
        assert len(selected_files) == 8
        relative_lines = archive.read("dataset.txt").decode("utf-8").splitlines()
        absolute_lines = archive.read("dataset_absolute.txt").decode("utf-8").splitlines()
        assert relative_lines == selected_files
        assert len(absolute_lines) == 8
        assert all(Path(line).name.startswith("0000") for line in absolute_lines)
        report = json.loads(archive.read("calibration_report.json"))
        assert report["selected"] == 8
        assert report["imgsz"] == 32
        assert report["seed"] == 42
        assert report["format"] == "yolo"
        assert report["letterbox"]["padValue"] == 114
        with archive.open(selected_files[0]) as handle:
            image = Image.open(io.BytesIO(handle.read()))
            assert image.size == (32, 32)


def test_preprocess_and_decode_helpers():
    spec = InputSpec(name="images", layout="nchw", channels=3, height=32, width=32)
    image = Image.new("RGB", (64, 48), color=(10, 20, 30))
    tensor, info = preprocess_pil(image, spec)
    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == np.float32
    assert info["padY"] == 4
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0

    output = np.array(
        [
            [
                [4.0, 4.0, 20.0, 20.0, 0.9, 0.0],
                [10.0, 10.0, 28.0, 28.0, 0.8, 1.0],
            ]
        ],
        dtype=np.float32,
    )
    detections, decodable, reason = decode_yolo_tensor(
        output,
        input_width=32,
        input_height=32,
        original_width=64,
        original_height=48,
        scale=info["scale"],
        pad_x=info["padX"],
        pad_y=info["padY"],
        conf=0.25,
        iou=0.45,
    )
    assert decodable, reason
    assert len(detections) == 2
    assert {item["classId"] for item in detections} == {0, 1}
    assert detections[0]["x1"] >= 0 and detections[0]["x2"] <= 64
    assert detections[0]["y1"] >= 0 and detections[0]["y2"] <= 48

    transposed = np.zeros((1, 6, 10), dtype=np.float32)
    for index in range(10):
        transposed[0, 0, index] = 4 + (index % 5) * 5
        transposed[0, 1, index] = 4 + (index // 5) * 8
        transposed[0, 2, index] = 4
        transposed[0, 3, index] = 4
        transposed[0, 4, index] = 0.1
        transposed[0, 5, index] = 0.9
    detections, decodable, reason = decode_yolo_tensor(
        transposed,
        input_width=32,
        input_height=32,
        original_width=32,
        original_height=32,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        conf=0.25,
        iou=0.45,
    )
    assert decodable, reason
    assert len(detections) == 10

    detections, decodable, _ = decode_yolo_tensor(
        np.zeros((1, 3, 2), dtype=np.float32),
        input_width=32,
        input_height=32,
        original_width=32,
        original_height=32,
        scale=1.0,
        pad_x=0,
        pad_y=0,
    )
    assert detections == []
    assert decodable is False

    detections, decodable, _ = decode_yolo_tensor(
        np.zeros((1, 3, 16, 16), dtype=np.float32),
        input_width=16,
        input_height=16,
        original_width=16,
        original_height=16,
        scale=1.0,
        pad_x=0,
        pad_y=0,
    )
    assert detections == []
    assert decodable is False


def test_model_benchmark_report(db, artifact_root, tmp_path: Path):
    pytest.importorskip("onnxruntime")
    source = _artifact(db, "tiny.onnx", _tiny_identity_onnx(), kind="model")
    images = _artifact(db, "images.zip", _image_zip(tmp_path), kind="upload")
    job = _job(db, "model_benchmark")
    result = inference_tools.model_benchmark(
        db,
        job,
        {
            "source": str(source.id),
            "images": str(images.id),
            "runs": 3,
            "warmup": 1,
            "providers": "CPUExecutionProvider",
            "imgsz": 0,
        },
    )

    assert len(result["artifacts"]) == 2
    report = _read_json_artifact(db, result["reportArtifactId"])
    assert report["runs"] == 3
    assert report["warmup"] == 1
    assert report["inputMode"] == "images"
    assert report["providerUsed"]
    assert report["inputs"][0]["name"] == "images"
    assert report["outputs"][0]["name"] == "output0"
    assert report["inputShapeUsed"] == [1, 3, 16, 16]
    assert report["outputShapes"] == [[1, 3, 16, 16]]
    assert {"mean", "p50", "p95", "min", "max"} <= set(report["latencyMs"])
    assert report["fps"] >= 0
    assert report["firstRunMs"] >= 0
    assert report["source"]["sizeBytes"] > 0

    csv_artifact = db.get(Artifact, uuid.UUID(result["csvArtifactId"]))
    assert csv_artifact is not None
    lines = artifact_service.artifact_path(csv_artifact).read_text(encoding="utf-8").splitlines()
    assert lines[0] == "run,latency_ms"
    assert len(lines) == 4


def test_model_benchmark_missing_ort_raises_install_hint(db, artifact_root, monkeypatch):
    source = _artifact(db, "source.onnx", b"fake-onnx", kind="model")
    job = _job(db, "model_benchmark")

    def missing() -> None:
        raise ValueError("未安装 onnxruntime，请 pip install onnxruntime")

    monkeypatch.setattr(inference_tools, "require_onnxruntime", missing)
    with pytest.raises(ValueError, match="pip install onnxruntime"):
        inference_tools.model_benchmark(db, job, {"source": str(source.id)})


def test_model_compare_decodes_and_matches(db, artifact_root):
    pytest.importorskip("onnxruntime")
    data = _tiny_detection_onnx()
    source_a = _artifact(db, "a.onnx", data, kind="model")
    source_b = _artifact(db, "b.onnx", data, kind="model")
    job = _job(db, "model_compare")
    result = inference_tools.model_compare(
        db,
        job,
        {
            "source_a": str(source_a.id),
            "source_b": str(source_b.id),
            "conf": 0.25,
            "iou": 0.45,
            "imgsz": 0,
            "match_iou": 0.5,
        },
    )

    assert result["decodable"] is True
    report = _read_json_artifact(db, result["reportArtifactId"])
    assert report["decodable"] is True
    assert report["perImage"][0]["matched"] == 2
    assert report["perImage"][0]["onlyA"] == 0
    assert report["perImage"][0]["onlyB"] == 0
    assert report["agreementRate"] == 1.0
    assert report["meanMatchedIou"] == 1.0
    assert len(result["artifacts"]) == 2
    csv_artifact = db.get(Artifact, uuid.UUID(result["csvArtifactId"]))
    assert csv_artifact is not None
    header = (
        artifact_service.artifact_path(csv_artifact).read_text(encoding="utf-8").splitlines()[0]
    )
    assert header.startswith("image,matched,onlyA,onlyB")


def test_model_compare_undecodable_outputs_still_report(db, artifact_root):
    pytest.importorskip("onnxruntime")
    data = _tiny_identity_onnx()
    source_a = _artifact(db, "a.onnx", data, kind="model")
    source_b = _artifact(db, "b.onnx", data, kind="model")
    job = _job(db, "model_compare")
    result = inference_tools.model_compare(
        db,
        job,
        {"source_a": str(source_a.id), "source_b": str(source_b.id)},
    )

    assert result["decodable"] is False
    report = _read_json_artifact(db, result["reportArtifactId"])
    assert report["decodable"] is False
    assert report["perImage"][0]["decodableA"] is False
    assert report["perImage"][0]["decodableB"] is False
    assert report["tensorStats"]["a"][0]["mean"] is not None
    assert report["latencyAMs"] >= 0
    assert report["latencyBMs"] >= 0


def test_env_check_writes_json_and_markdown(db, artifact_root):
    job = _job(db, "env_check")
    result = inference_tools.env_check(db, job, {"deep": False})

    assert len(result["artifacts"]) == 2
    assert {"python", "platform", "torch", "onnxruntime", "database", "disk", "modelDirs"} <= set(
        result["report"]
    )
    assert result["report"]["python"]["version"]
    assert result["report"]["database"]["status"] == "ok"
    assert result["report"]["deep"]["status"] == "ok"

    json_artifact = db.get(Artifact, uuid.UUID(result["reportArtifactId"]))
    markdown_artifact = db.get(Artifact, uuid.UUID(result["markdownArtifactId"]))
    assert json_artifact is not None and json_artifact.name == "env_report.json"
    assert markdown_artifact is not None and markdown_artifact.name == "env_report.md"
    markdown = artifact_service.artifact_path(markdown_artifact).read_text(encoding="utf-8")
    assert markdown.startswith("# 环境自检报告")


def test_env_check_deep_runs_tiny_ort_inference(db, artifact_root):
    pytest.importorskip("onnxruntime")
    job = _job(db, "env_check")
    result = inference_tools.env_check(db, job, {"deep": True})

    deep = result["report"]["deep"]
    assert deep["status"] == "ok"
    assert deep["providerUsed"]
    assert deep["latencyMs"] >= 0
