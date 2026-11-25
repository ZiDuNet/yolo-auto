"""Tests for model exporters and the model tool handlers.

These tests do not need a GPU. ONNX-specific cases skip when ``onnx`` is not
installed, while conversion/registration paths use small fake files.
"""

from __future__ import annotations

import json
import uuid
import zipfile
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401 - register all tables
from app.core.database import Base
from app.models.job import Artifact
from app.services import artifacts as artifact_service
from app.services import jobs as job_service
from app.services.exporters import get as get_exporter
from app.services.exporters import list_exporters
from app.services.exporters.base import ExportError
from app.services.exporters.onnx_exporter import describe_onnx, load_onnx
from app.services.tools import model_tools


@pytest.fixture()
def db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'model_tools.db'}",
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
    monkeypatch.setattr(artifact_service, "artifact_root", lambda: root)
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture()
def job(db):
    return job_service.create_job(db, kind="model_convert", title="模型工具测试")


def _artifact(db, name: str, data: bytes) -> Artifact:
    return artifact_service.save_bytes(
        db,
        kind="model",
        name=name,
        data=data,
        fmt=Path(name).suffix.lstrip("."),
    )


def _tiny_onnx(dynamic_batch: bool = False) -> bytes:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    batch: int | str = "batch" if dynamic_batch else 1
    images = helper.make_tensor_value_info("images", TensorProto.FLOAT, [batch, 3, 8, 8])
    output = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [batch, 4, 8, 8])
    weight = helper.make_tensor("weight", TensorProto.FLOAT, [4, 3, 1, 1], [0.0] * 12)
    node = helper.make_node(
        "Conv",
        ["images", "weight"],
        ["output0"],
        kernel_shape=[1, 1],
        pads=[0, 0, 0, 0],
    )
    graph = helper.make_graph([node], "tiny", [images], [output], [weight])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def test_exporter_registry_has_all_formats():
    formats = {exporter.format for exporter in list_exporters()}
    assert {"onnx", "openvino", "tensorrt", "rknn"} <= formats
    assert get_exporter("trt") is get_exporter("tensorrt")
    assert get_exporter("unknown") is None


def test_model_convert_copies_existing_onnx(db, artifact_root, job):
    source = _artifact(db, "source.onnx", b"fake-onnx-bytes")
    source_path = artifact_service.artifact_path(source)

    result = model_tools.model_convert(
        db,
        job,
        {"source": str(source.id), "target_format": "onnx", "simplify": False},
    )

    assert len(result["artifacts"]) == 1
    payload = result["artifacts"][0]
    assert payload["name"] == "source.onnx"
    assert payload["sizeBytes"] == len(b"fake-onnx-bytes")
    assert payload["downloadUrl"] == f"/api/v1/artifacts/{payload['id']}/download"
    assert source_path.exists(), "导出的产物不能删除原始 artifact"

    exported = db.get(Artifact, uuid.UUID(payload["id"]))
    assert exported is not None
    assert artifact_service.artifact_path(exported).read_bytes() == b"fake-onnx-bytes"
    assert any("产物:" in line for line in result["log"])


def test_model_convert_reports_missing_tensorrt(db, artifact_root, job, monkeypatch):
    source = _artifact(db, "source.onnx", b"fake-onnx-bytes")
    from app.services.exporters import tensorrt_exporter

    monkeypatch.setattr(tensorrt_exporter, "_find_trtexec", lambda: None)

    with pytest.raises(ExportError, match="未安装 TensorRT"):
        model_tools.model_convert(
            db,
            job,
            {"source": str(source.id), "target_format": "tensorrt"},
        )


def test_model_convert_reports_missing_openvino_mo(db, artifact_root, job, monkeypatch):
    source = _artifact(db, "source.onnx", b"fake-onnx-bytes")
    from app.services.exporters import openvino_exporter

    monkeypatch.setattr(openvino_exporter, "_find_mo", lambda: None)

    with pytest.raises(ExportError, match="未安装 OpenVINO"):
        model_tools.model_convert(
            db,
            job,
            {"source": str(source.id), "target_format": "openvino"},
        )


def test_model_convert_rknn_emits_board_package(db, artifact_root, job):
    pytest.importorskip("onnx")
    source = _artifact(db, "tiny.onnx", _tiny_onnx())

    result = model_tools.model_convert(
        db,
        job,
        {
            "source": str(source.id),
            "target_format": "rknn",
            "opset": 17,
            "simplify": False,
        },
    )

    payload = result["artifacts"][0]
    assert payload["name"] == "tiny_rknn.zip"
    artifact = db.get(Artifact, uuid.UUID(payload["id"]))
    with zipfile.ZipFile(artifact_service.artifact_path(artifact)) as archive:
        names = set(archive.namelist())
        assert {"model.onnx", "README.md", "convert_rknn.py", "rknn_params.json"} <= names
        params = json.loads(archive.read("rknn_params.json"))
    assert params["stage"] == "x86-onnx"
    assert params["boardConversion"] == "rknn-toolkit2"
    assert params["end2end"] is False
    assert params["inputShape"] == [1, 3, 8, 8]
    assert artifact.meta["boardReady"] is False
    assert any("板端转换未执行" in line for line in result["log"])


def test_onnx_inspect_reads_structure(db, artifact_root, job):
    pytest.importorskip("onnx")
    source = _artifact(db, "tiny.onnx", _tiny_onnx())

    result = model_tools.onnx_inspect(db, job, {"source": str(source.id)})

    assert result["ir_version"] == 8
    assert result["opset"] == [{"domain": "ai.onnx", "version": 17}]
    assert result["inputs"] == [{"name": "images", "shape": [1, 3, 8, 8], "dtype": "float"}]
    assert result["outputs"][0]["name"] == "output0"
    assert result["operators"]["total"] == 1
    assert result["operators"]["top"] == [{"name": "Conv", "count": 1}]
    assert result["fileSize"] == source.size_bytes > 0


def test_onnx_optimize_fixes_batch_and_opset(db, artifact_root, job):
    pytest.importorskip("onnx")
    source = _artifact(db, "dynamic.onnx", _tiny_onnx(dynamic_batch=True))

    result = model_tools.onnx_optimize(
        db,
        job,
        {
            "source": str(source.id),
            "opset": 19,
            "simplify": False,
            "static_batch": True,
            "batch": 2,
        },
    )

    assert len(result["artifacts"]) == 1
    assert result["artifacts"][0]["id"] != str(source.id)
    optimized = db.get(Artifact, uuid.UUID(result["artifacts"][0]["id"]))
    assert optimized is not None
    onnx, model = load_onnx(artifact_service.artifact_path(optimized))
    info = describe_onnx(model, onnx)
    assert info["inputs"][0]["shape"] == [2, 3, 8, 8]
    assert info["opset"][0]["version"] == 19
    assert result["simplified"] is False


def test_onnx_optimize_without_simplifier_still_fixes_shape(db, artifact_root, job, monkeypatch):
    pytest.importorskip("onnx")
    from app.services.exporters import onnx_exporter

    monkeypatch.setattr(onnx_exporter, "_simplify", lambda model: (None, ""))
    source = _artifact(db, "dynamic2.onnx", _tiny_onnx(dynamic_batch=True))

    result = model_tools.onnx_optimize(
        db,
        job,
        {
            "source": str(source.id),
            "opset": 17,
            "simplify": True,
            "static_batch": True,
            "batch": 1,
        },
    )

    assert result["simplified"] is False
    assert any("跳过简化" in note for note in result["notes"])
    optimized = db.get(Artifact, uuid.UUID(result["artifacts"][0]["id"]))
    onnx, model = load_onnx(artifact_service.artifact_path(optimized))
    assert describe_onnx(model, onnx)["inputs"][0]["shape"][0] == 1


def test_model_info_json_from_form(db, artifact_root, job):
    result = model_tools.model_info(
        db,
        job,
        {
            "classes": "cat, dog",
            "input_size": "320x640",
            "mean": "0,0,0",
            "std": "255,255,255",
            "layout": "nchw",
            "output_layout": "1x6x8400",
            "preprocess": "letterbox",
            "metrics": '{"mAP50": 0.9}',
        },
    )

    document = result["modelInfo"]
    assert document["classes"] == ["cat", "dog"]
    assert document["classCount"] == 2
    assert document["input_size"] == [320, 640]
    assert document["inputSize"] == "320x640"
    assert document["mean"] == [0.0, 0.0, 0.0]
    assert document["std"] == [255.0, 255.0, 255.0]
    assert document["layout"] == "NCHW"
    assert document["output_layout"] == "1x6x8400"
    assert document["preprocess"] == "letterbox"
    assert document["metrics"] == {"mAP50": 0.9}

    artifact = db.get(Artifact, uuid.UUID(result["artifacts"][0]["id"]))
    assert artifact is not None
    assert artifact.name.endswith("_model_info.json")
    stored = json.loads(artifact_service.artifact_path(artifact).read_text(encoding="utf-8"))
    assert stored == document


def test_model_info_infers_from_onnx(db, artifact_root, job):
    pytest.importorskip("onnx")
    source = _artifact(db, "tiny.onnx", _tiny_onnx())

    result = model_tools.model_info(
        db,
        job,
        {"source": str(source.id), "mean": "0,0,0", "std": "255,255,255"},
    )

    document = result["modelInfo"]
    assert document["input_shape"] == [1, 3, 8, 8]
    assert document["input_size"] == [8, 8]
    assert document["opset"] == 17
    assert document["output_layout"] == "1x4x8x8"
    assert document["source"]["artifactId"] == str(source.id)
