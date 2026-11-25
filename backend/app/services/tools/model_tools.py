"""Model conversion, ONNX inspection/optimisation and model_info tools."""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ...models.job import Artifact, Job
from .. import artifacts as artifact_service
from ..exporters import ExportError, ExportResult, list_exporters
from ..exporters import get as get_exporter
from ..exporters.base import zip_directory
from ..exporters.onnx_exporter import describe_onnx, load_onnx, optimize_onnx
from .base import (
    artifact_path,
    check_cancel,
    progress,
    require_artifact,
    save_file,
)
from .registry import tool

_DOWNLOAD_URL = "/api/v1/artifacts/{artifact_id}/download"


def _param(
    name: str,
    label: str,
    kind: str,
    *,
    default: Any = None,
    required: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    item: dict[str, Any] = {"name": name, "label": label, "type": kind, "required": required}
    if default is not None:
        item["default"] = default
    item.update(extra)
    return item


def _source_param(accept: list[str], required: bool = True) -> dict[str, Any]:
    return _param(
        "source",
        "输入模型",
        "artifact",
        required=required,
        accept=",".join(accept),
        description="可使用平台训练产物，也可上传外部模型文件",
    )


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _int(
    value: Any,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    label: str = "参数",
) -> int:
    if value is None or value == "":
        result = default
    else:
        try:
            result = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} 必须是整数") from exc
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} 不能小于 {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{label} 不能大于 {maximum}")
    return result


def _float_list(value: Any, default: list[float], label: str) -> list[float]:
    if value is None or value == "":
        return list(default)
    if isinstance(value, (list, tuple)):
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} 必须是数字列表") from exc
    parts = str(value).replace("x", ",").replace(";", ",").split(",")
    try:
        return [float(item.strip()) for item in parts if item.strip()]
    except ValueError as exc:
        raise ValueError(f"{label} 必须是逗号分隔的数字") from exc


def _size_pair(value: Any, default: tuple[int, int]) -> tuple[int, int]:
    if value is None or value == "":
        return default
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return int(value[0]), int(value[1])
        except (TypeError, ValueError) as exc:
            raise ValueError("input_size 必须是两个整数") from exc
    parts = str(value).lower().replace("x", ",").split(",")
    if len(parts) < 2:
        raise ValueError("input_size 格式应为 640x640")
    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except ValueError as exc:
        raise ValueError("input_size 格式应为 640x640") from exc


def _classes(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    parts = str(value).replace("\n", ",").replace(";", ",").split(",")
    return [item.strip() for item in parts if item.strip()]


def _metrics(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError("metrics 需要是合法的 JSON 对象") from exc
    if not isinstance(parsed, dict):
        raise ValueError("metrics 需要是 JSON 对象")
    return parsed


def _payload(artifact: Artifact) -> dict[str, Any]:
    return {
        "id": str(artifact.id),
        "name": artifact.name,
        "format": artifact.format,
        "sizeBytes": artifact.size_bytes,
        "downloadUrl": _DOWNLOAD_URL.format(artifact_id=artifact.id),
    }


def _export_meta(
    source: Artifact,
    target_format: str,
    options: dict[str, Any],
    result: ExportResult,
    log: list[str],
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "sourceArtifactId": str(source.id),
        "sourceName": source.name,
        "targetFormat": target_format,
        "options": options,
    }
    for key in (
        "imgsz",
        "batch",
        "opset",
        "simplify",
        "dynamic",
        "nms",
        "fp16",
        "int8",
        "half",
        "shapes",
        "params",
        "notes",
        "files",
        "stage",
        "boardReady",
        "rknnGenerated",
    ):
        if key in result.meta:
            meta[key] = result.meta[key]
    meta["log"] = log[-50:]
    return meta


def _execute_export(
    db: Session,
    job: Job,
    source_artifact: Artifact,
    target_format: str,
    options: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    exporter = get_exporter(target_format)
    if exporter is None:
        formats = ", ".join(sorted(item.format for item in list_exporters()))
        raise ValueError(f"不支持的导出格式: {target_format}（可用: {formats}）")

    source_path = artifact_path(source_artifact)
    if not exporter.supports(source_path):
        accepted = ", ".join(exporter.extensions)
        raise ValueError(
            f"{exporter.title} 导出不接受 {source_path.suffix} 输入（支持 {accepted}）"
        )

    log: list[str] = [
        f"输入: {source_artifact.name} ({source_artifact.size_bytes} bytes)",
        f"目标格式: {exporter.title}",
    ]
    progress(
        db,
        job,
        percent=5,
        stage="prepare",
        message=f"准备 {exporter.title} 导出",
    )
    check_cancel(db, job)

    with tempfile.TemporaryDirectory(prefix="jev_export_") as raw:
        out_dir = Path(raw) / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        result = exporter.export(
            source_path,
            out_dir,
            options,
            progress=lambda percent, message: progress(
                db, job, percent=percent, stage="export", message=message
            ),
            cancel=lambda: check_cancel(db, job),
        )
        check_cancel(db, job)
        log.extend(str(line) for line in result.meta.get("log", []))

        output = Path(result.path)
        if output.is_dir():
            archive = out_dir / f"{output.name}.zip"
            zip_directory(output, archive)
            output = archive
        if output.resolve() == source_path.resolve():
            # Never let a misbehaving exporter move the source artifact away.
            clone = out_dir / f"converted_{output.name}"
            shutil.copy2(output, clone)
            output = clone
        if not output.exists() or output.stat().st_size == 0:
            raise ExportError("导出器没有生成有效产物")

        progress(db, job, percent=90, stage="artifact", message="登记导出产物")
        artifact = artifact_service.adopt_path(
            db,
            kind="model",
            name=output.name,
            path=output,
            fmt=output.suffix.lstrip(".").lower(),
            move=True,
            job_id=job.id,
            project_id=job.project_id,
            meta=_export_meta(source_artifact, target_format, options, result, log),
        )

    log.append(f"产物: {artifact.name} ({artifact.size_bytes} bytes)")
    progress(db, job, percent=100, stage="done", message="导出完成")
    return _payload(artifact), log


@tool(
    "model_convert",
    title="模型转换",
    description="将 PyTorch 或 ONNX 模型转换为 ONNX / OpenVINO / TensorRT / RKNN 交付包",
    category="model",
    icon="repeat",
    params=[
        _source_param([".pt", ".pth", ".onnx"]),
        _param(
            "target_format",
            "目标格式",
            "select",
            required=True,
            default="onnx",
            options=[
                {"value": "onnx", "label": "ONNX"},
                {"value": "openvino", "label": "OpenVINO"},
                {"value": "tensorrt", "label": "TensorRT"},
                {"value": "rknn", "label": "RKNN（板端交付包）"},
            ],
        ),
        _param("opset", "ONNX opset", "number", default=19, min=11, max=21),
        _param("simplify", "启用简化", "boolean", default=True),
        _param("imgsz", "输入尺寸", "number", default=640, min=32, max=4096, step=32),
        _param("batch", "Batch", "number", default=1, min=1, max=64),
        _param("nms", "ONNX 内置 NMS", "boolean", default=False),
        _param("fp16", "FP16", "boolean", default=True),
        _param("int8", "INT8", "boolean", default=False),
    ],
)
def model_convert(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    source = require_artifact(db, params.get("source") or params.get("artifact_id"))
    target_format = str(params.get("target_format") or "onnx").strip().lower()
    fp16 = _bool(params.get("fp16"), True)
    options: dict[str, Any] = {
        "opset": params.get("opset"),
        "simplify": _bool(params.get("simplify"), True),
        "imgsz": _int(params.get("imgsz"), 640, minimum=32, maximum=4096, label="输入尺寸"),
        "batch": _int(params.get("batch"), 1, minimum=1, maximum=64, label="Batch"),
        "nms": _bool(params.get("nms"), False),
        "fp16": fp16,
        # FP16 ONNX needs onnxruntime and is not portable; keep ONNX FP32.
        "half": False,
        "int8": _bool(params.get("int8"), False),
        "output_stem": Path(source.name).stem,
    }
    if options["opset"] is not None:
        options["opset"] = _int(options["opset"], 19, minimum=11, maximum=21, label="ONNX opset")

    payload, log = _execute_export(db, job, source, target_format, options)
    return {"artifacts": [payload], "log": log}


@tool(
    "onnx_inspect",
    title="ONNX 检查",
    description="读取 ONNX 结构：opset、输入输出、算子统计与文件体积",
    category="model",
    icon="search",
    params=[_source_param([".onnx"])],
)
def onnx_inspect(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    source = require_artifact(db, params.get("source") or params.get("artifact_id"))
    path = artifact_path(source)
    if path.suffix.lower() != ".onnx":
        raise ValueError("ONNX 检查仅支持 .onnx 文件")

    progress(db, job, percent=10, stage="load", message="读取 ONNX 模型")
    check_cancel(db, job)
    onnx_module, model = load_onnx(path, load_external_data=False)
    info = describe_onnx(model, onnx_module)
    check_cancel(db, job)
    progress(db, job, percent=90, stage="inspect", message="统计算子")

    size = path.stat().st_size
    opset_version = next(
        (item["version"] for item in info["opset"] if item["domain"] == "ai.onnx"), None
    )
    result = {
        "artifact": _payload(source),
        "ir_version": info["irVersion"],
        "irVersion": info["irVersion"],
        "opset": info["opset"],
        "opsetVersion": opset_version,
        "opset_version": opset_version,
        "producer": info["producer"],
        "inputs": info["inputs"],
        "outputs": info["outputs"],
        "nodeCount": info["nodeCount"],
        "initializerCount": info["initializerCount"],
        "operators": info["operators"],
        "fileSize": size,
        "file_size": size,
        "sizeBytes": size,
    }
    progress(db, job, percent=100, stage="done", message="检查完成")
    return result


@tool(
    "onnx_optimize",
    title="ONNX 优化",
    description="固定动态 batch、转换 opset，并用 onnxslim/onnxsim 简化 ONNX",
    category="model",
    icon="sparkles",
    params=[
        _source_param([".onnx"]),
        _param("opset", "目标 opset", "number", default=19, min=11, max=21),
        _param("simplify", "启用简化", "boolean", default=True),
        _param("static_batch", "固定 batch", "boolean", default=False),
        _param("batch", "固定后的 batch", "number", default=1, min=1, max=64),
    ],
)
def onnx_optimize(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    source = require_artifact(db, params.get("source") or params.get("artifact_id"))
    path = artifact_path(source)
    if path.suffix.lower() != ".onnx":
        raise ValueError("ONNX 优化仅支持 .onnx 文件")

    opset = _int(params.get("opset"), 19, minimum=11, maximum=21, label="目标 opset")
    simplify = _bool(params.get("simplify"), True)
    static_batch = _bool(params.get("static_batch"), False)
    batch = _int(params.get("batch"), 1, minimum=1, maximum=64, label="固定后的 batch")

    progress(db, job, percent=10, stage="optimize", message="优化 ONNX")
    check_cancel(db, job)
    log: list[str] = [f"输入: {source.name}", f"opset={opset}, simplify={simplify}"]

    with tempfile.TemporaryDirectory(prefix="jev_onnx_opt_") as raw:
        out_dir = Path(raw)
        target = out_dir / f"{path.stem}_opt.onnx"
        meta = optimize_onnx(
            path,
            target,
            opset=opset,
            simplify=simplify,
            static_batch=batch if static_batch else None,
            strict_simplify=False,
        )
        check_cancel(db, job)
        log.extend(str(note) for note in meta.get("notes", []))
        progress(db, job, percent=85, stage="artifact", message="登记优化后的 ONNX")
        artifact = artifact_service.adopt_path(
            db,
            kind="model",
            name=target.name,
            path=target,
            fmt="onnx",
            move=True,
            job_id=job.id,
            project_id=job.project_id,
            meta={
                "sourceArtifactId": str(source.id),
                "sourceName": source.name,
                "opset": meta.get("opset"),
                "simplified": bool(meta.get("simplified")),
                "simpleBackend": meta.get("backend", ""),
                "staticBatch": batch if static_batch else None,
                "notes": meta.get("notes", []),
                "log": log,
            },
        )
        onnx_module, model = load_onnx(artifact_path(artifact), load_external_data=False)
        summary = describe_onnx(model, onnx_module)

    log.append(f"产物: {artifact.name} ({artifact.size_bytes} bytes)")
    progress(db, job, percent=100, stage="done", message="优化完成")
    return {
        "artifacts": [_payload(artifact)],
        "irVersion": summary["irVersion"],
        "opset": summary["opset"],
        "inputs": summary["inputs"],
        "outputs": summary["outputs"],
        "simplified": bool(meta.get("simplified")),
        "notes": meta.get("notes", []),
        "log": log,
    }


@tool(
    "model_info",
    title="模型说明书",
    description="生成 model_info.json：类别、输入尺寸、归一化、输出布局与指标",
    category="model",
    icon="file-text",
    params=[
        _source_param([".onnx", ".pt", ".pth"], required=False),
        _param("classes", "类别列表", "textarea", description="逗号或换行分隔；留空则从 ONNX 推断"),
        _param(
            "input_size",
            "输入尺寸",
            "text",
            default="640x640",
            options=["320x320", "416x416", "512x512", "640x640", "768x768", "1024x1024"],
        ),
        _param(
            "mean",
            "均值 (mean)",
            "text",
            default="0,0,0",
            options=["0,0,0", "123.675,116.28,103.53"],
        ),
        _param(
            "std",
            "标准差 (std)",
            "text",
            default="255,255,255",
            options=["255,255,255", "58.395,57.12,57.375"],
        ),
        _param(
            "layout",
            "输入布局",
            "select",
            default="nchw",
            options=[
                {"value": "nchw", "label": "NCHW"},
                {"value": "nhwc", "label": "NHWC"},
            ],
        ),
        _param(
            "output_layout",
            "输出布局",
            "text",
            default="1x84x8400",
            options=["1x84x8400", "1x85x8400", "1x6x8400", "1x5x8400"],
        ),
        _param(
            "preprocess",
            "预处理",
            "select",
            default="letterbox",
            options=[
                {"value": "letterbox", "label": "Letterbox"},
                {"value": "resize", "label": "Resize"},
                {"value": "none", "label": "无"},
            ],
        ),
        _param("metrics", "指标 (JSON)", "textarea", description='例如 {"mAP50": 0.82}'),
    ],
)
def model_info(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    classes = _classes(params.get("classes"))
    width, height = _size_pair(params.get("input_size"), (640, 640))
    mean = _float_list(params.get("mean"), [0.0, 0.0, 0.0], "mean")
    std = _float_list(params.get("std"), [255.0, 255.0, 255.0], "std")
    layout = str(params.get("layout") or "nchw").strip().upper()
    output_layout = str(params.get("output_layout") or "1x84x8400").strip()
    preprocess = str(params.get("preprocess") or "letterbox").strip().lower()
    metrics = _metrics(params.get("metrics"))
    input_shape: list[int | str | None] = [1, 3, height, width]
    opset: int | None = None
    outputs: list[dict[str, Any]] = []
    log: list[str] = []
    source_meta: dict[str, Any] | None = None

    source_value = params.get("source") or params.get("artifact_id")
    if source_value:
        source = require_artifact(db, source_value)
        path = artifact_path(source)
        source_meta = {
            "artifactId": str(source.id),
            "name": source.name,
            "format": source.format or path.suffix.lstrip("."),
            "sizeBytes": source.size_bytes,
            "sha256": source.sha256,
        }
        log.append(f"输入: {source.name}")
        progress(db, job, percent=15, stage="inspect", message="读取模型信息")
        check_cancel(db, job)
        if path.suffix.lower() == ".onnx":
            onnx_module, model = load_onnx(path, load_external_data=False)
            info = describe_onnx(model, onnx_module)
            if info["inputs"]:
                input_shape = info["inputs"][0]["shape"]
                inferred = [item for item in input_shape[-2:] if isinstance(item, int)]
                if len(inferred) == 2:
                    width, height = inferred[1], inferred[0]
            if info["opset"]:
                opset = int(info["opset"][0]["version"])
            outputs = info["outputs"]
            if outputs and outputs[0]["shape"]:
                output_layout = "x".join(str(item) for item in outputs[0]["shape"])
            log.append(f"ONNX 输入: {input_shape}, opset: {opset}")
        else:
            log.append("非 ONNX 输入，按表单参数生成说明书")

    if not classes and outputs:
        shape = outputs[0]["shape"]
        channel_dim = shape[-2] if len(shape) >= 2 else None
        last_dim = shape[-1]
        if (
            isinstance(channel_dim, int)
            and isinstance(last_dim, int)
            and 5 <= channel_dim <= 1000
            and last_dim > 100
        ):
            class_count = channel_dim - 4
            classes = [f"class_{index}" for index in range(class_count)]
            log.append(f"未提供类别，按输出维度推断 {class_count} 类")

    source_format = (source_meta or {}).get("format", "")
    if source_format == "onnx":
        doc_format = "onnx"
    elif source_format in {"pt", "pth", "pytorch"}:
        doc_format = "pytorch"
    else:
        doc_format = "unknown"

    info_doc: dict[str, Any] = {
        "format": doc_format,
        "classes": classes,
        "classCount": len(classes),
        "input_size": [width, height],
        "inputSize": f"{width}x{height}",
        "input_shape": input_shape,
        "mean": mean,
        "std": std,
        "layout": layout,
        "output_layout": output_layout,
        "outputs": outputs,
        "preprocess": preprocess,
        "normalization": {
            "mean": mean,
            "std": std,
            "note": "uint8 RGB 输入，按 (pixel - mean) / std 归一化",
        },
        "opset": opset,
        "metrics": metrics,
        "source": source_meta,
        "generatedAt": datetime.now(UTC).isoformat(),
        "generator": "ChaoXi Foundry model_info",
    }

    progress(db, job, percent=80, stage="artifact", message="保存 model_info.json")
    check_cancel(db, job)
    data = json.dumps(info_doc, ensure_ascii=False, indent=2).encode("utf-8")
    stem = Path(source_meta["name"]).stem if source_meta else "model"
    artifact = save_file(
        db,
        job,
        kind="model",
        name=f"{stem}_model_info.json",
        data=data,
        fmt="json",
        meta={
            "sourceArtifactId": source_meta["artifactId"] if source_meta else None,
            "classCount": len(classes),
            "inputSize": f"{width}x{height}",
            "log": log,
        },
    )
    log.append(f"产物: {artifact.name} ({artifact.size_bytes} bytes)")
    progress(db, job, percent=100, stage="done", message="model_info.json 已生成")
    return {"artifacts": [_payload(artifact)], "modelInfo": info_doc, "log": log}
