"""Inference tools: calibration sets, benchmarks, model comparison and env checks."""

from __future__ import annotations

import contextlib
import csv
import importlib
import importlib.metadata as metadata
import io
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import text
from sqlalchemy.orm import Session

from ...core.config import settings
from ...models.job import Job
from ..dataset_import import detect_format, parse_dataset_dir
from ..dataset_import.helpers import upload_dir_override
from ..export_ops import collect_images, items_from_parsed
from ..exporters.base import zip_directory
from ..inference_support import (
    IMAGE_SUFFIXES,
    PAD_VALUE,
    InputSpec,
    box_iou,
    decode_yolo_outputs,
    letterbox_image,
    preprocess_image,
    preprocess_pil,
    random_tensor,
    require_onnxruntime,
    resolve_input_spec,
    safe_extract_zip,
    tensor_stats,
    timing_stats,
)
from .base import artifact_path, check_cancel, progress, require_artifact, save_file
from .registry import tool

_CALIBRATION_FORMATS = {"auto", "images", "yolo", "coco", "labelme", "voc"}
_ONNX_HINT = "请先上传或训练一个 ONNX 模型"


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


def _artifact_param(
    name: str,
    label: str,
    accept: str,
    *,
    required: bool = True,
    description: str = "",
) -> dict[str, Any]:
    return _param(
        name,
        label,
        "artifact",
        required=required,
        accept=accept,
        description=description,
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


def _float(
    value: Any,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    label: str = "参数",
) -> float:
    if value is None or value == "":
        result = default
    else:
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} 必须是数字") from exc
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} 不能小于 {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{label} 不能大于 {maximum}")
    return result


def _json_bytes(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


def _input_artifact(db: Session, params: dict[str, Any]) -> Any:
    value = (
        params.get("input")
        or params.get("artifact")
        or params.get("artifactId")
        or params.get("file")
    )
    return require_artifact(db, value)


def _input_zip(db: Session, params: dict[str, Any]) -> Path:
    return artifact_path(_input_artifact(db, params))


def _onnx_source(db: Session, params: dict[str, Any], name: str = "source") -> tuple[Any, Path]:
    artifact = require_artifact(db, params.get(name))
    path = artifact_path(artifact)
    if path.suffix.lower() != ".onnx":
        raise ValueError(f"{name} 需要 ONNX 文件（{_ONNX_HINT}）")
    return artifact, path


def _optional_images(db: Session, params: dict[str, Any], work_dir: Path) -> list[Path]:
    value = params.get("images") or params.get("image_zip")
    if not value:
        return []
    artifact = require_artifact(db, value)
    path = artifact_path(artifact)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    if path.suffix.lower() != ".zip":
        raise ValueError("图片参数需要 .zip 压缩包或单张图片")
    extract = work_dir / "input_images"
    safe_extract_zip(path, extract)
    images = collect_images(extract)
    if not images:
        raise ValueError("图片压缩包中没有找到可用的图片")
    return images


# ── INT8 calibration set ───────────────────────────


def _class_map(items: list[Any]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for item in items:
        name = Path(str(item.image_name)).name.lower()
        classes = {box.class_name for box in item.boxes if box.class_name}
        if classes:
            mapping.setdefault(name, set()).update(classes)
    return mapping


def _candidate_order(
    images: list[Path],
    class_map: dict[str, set[str]],
    seed: int,
) -> list[Path]:
    rng = random.Random(seed)
    shuffled = list(images)
    rng.shuffle(shuffled)
    if not class_map:
        return shuffled

    by_class: dict[str, deque[Path]] = {}
    for path in shuffled:
        for class_name in sorted(class_map.get(path.name.lower(), ())):
            by_class.setdefault(class_name, deque()).append(path)

    seen: set[Path] = set()
    order: list[Path] = []
    while any(by_class.values()):
        for class_name in sorted(by_class):
            queue = by_class[class_name]
            while queue and queue[0] in seen:
                queue.popleft()
            if queue:
                path = queue.popleft()
                seen.add(path)
                order.append(path)
    order.extend(path for path in shuffled if path not in seen)
    return order


@tool(
    "int8_calibration",
    title="INT8 校准集",
    description="从图片/数据集 zip 中确定性抽样，letterbox 到指定尺寸并生成 dataset.txt 与校准报告",
    category="inference",
    icon="ruler",
    params=[
        _artifact_param(
            "input",
            "输入数据包",
            ".zip",
            description="图片 zip，或 YOLO/COCO/VOC/LabelMe 数据集 zip",
        ),
        _param("count", "抽样数量", "number", default=200, min=10, max=1000),
        _param("imgsz", "目标尺寸", "number", default=640, min=32, max=4096, step=32),
        _param(
            "format",
            "输入格式",
            "select",
            default="auto",
            options=["auto", "images", "yolo", "coco", "labelme", "voc"],
        ),
        _param("seed", "随机种子", "number", default=42),
    ],
)
def int8_calibration(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    input_artifact = _input_artifact(db, params)
    zip_path = artifact_path(input_artifact)
    count = _int(params.get("count"), 200, minimum=10, maximum=1000, label="抽样数量")
    imgsz = _int(params.get("imgsz"), 640, minimum=32, maximum=4096, label="目标尺寸")
    seed = _int(params.get("seed"), 42, label="随机种子")
    requested_format = str(params.get("format") or "auto").strip().lower()
    if requested_format not in _CALIBRATION_FORMATS:
        raise ValueError("format 必须是 " + ", ".join(sorted(_CALIBRATION_FORMATS)))

    progress(db, job, percent=5, stage="extract", message="解压校准数据包")
    with tempfile.TemporaryDirectory(prefix="jev-calibration-") as raw:
        work_dir = Path(raw)
        extract = work_dir / "extract"
        safe_extract_zip(zip_path, extract)
        images = collect_images(extract)
        if not images:
            raise ValueError("压缩包中没有找到图片（支持 jpg/jpeg/png/webp/bmp）")
        check_cancel(db, job)

        resolved_format = requested_format
        parsed_items: list[Any] = []
        if requested_format == "auto":
            try:
                resolved_format = detect_format(str(extract))
            except ValueError:
                resolved_format = "images"
        if resolved_format != "images":
            progress(db, job, percent=15, stage="parse", message="解析标注类别")
            try:
                with upload_dir_override(work_dir / "uploads"):
                    parsed = parse_dataset_dir(str(extract), resolved_format)
                parsed_items = items_from_parsed(parsed)
            except Exception as exc:
                raise ValueError(f"解析 {resolved_format} 数据集失败: {exc}") from exc
        check_cancel(db, job)

        class_map = _class_map(parsed_items)
        target = min(count, len(images))
        order = _candidate_order(images, class_map, seed)
        output_dir = work_dir / "output"
        image_dir = output_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        progress(
            db,
            job,
            percent=20,
            stage="sample",
            message=f"抽样 {target} 张并 letterbox",
            total=target,
        )
        selected: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        for path in order:
            if len(selected) >= target:
                break
            check_cancel(db, job)
            filename = f"{len(selected):05d}.jpg"
            target_path = image_dir / filename
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                rgb, info = letterbox_image(image, imgsz, imgsz, pad_value=PAD_VALUE)
                Image.fromarray(rgb).save(target_path, "JPEG", quality=90)
            except Exception as exc:
                failures.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            selected.append(
                {
                    "file": f"images/{filename}",
                    "source": path.relative_to(extract).as_posix(),
                    "classes": sorted(class_map.get(path.name.lower(), ())),
                    "letterbox": info,
                }
            )
            if len(selected) % 10 == 0 or len(selected) == target:
                progress(
                    db,
                    job,
                    percent=20 + 65 * len(selected) / max(1, target),
                    message=f"已处理 {len(selected)}/{target}",
                    current=len(selected),
                )

        if not selected:
            raise ValueError("没有可读取的图片，无法生成校准集")

        relative_lines = [item["file"] for item in selected]
        absolute_lines = [(output_dir / item["file"]).resolve().as_posix() for item in selected]
        (output_dir / "dataset.txt").write_text("\n".join(relative_lines) + "\n", encoding="utf-8")
        (output_dir / "dataset_absolute.txt").write_text(
            "\n".join(absolute_lines) + "\n", encoding="utf-8"
        )

        histogram: dict[str, int] = {}
        for item in selected:
            for class_name in item["classes"]:
                histogram[class_name] = histogram.get(class_name, 0) + 1
        instance_histogram: dict[str, int] = {}
        for item in parsed_items:
            for box in item.boxes:
                if box.class_name:
                    instance_histogram[box.class_name] = (
                        instance_histogram.get(box.class_name, 0) + 1
                    )
        report = {
            "source": {
                "artifactId": str(input_artifact.id),
                "name": input_artifact.name,
                "sizeBytes": zip_path.stat().st_size,
            },
            "format": resolved_format,
            "requested": count,
            "available": len(images),
            "selected": len(selected),
            "skipped": len(images) - len(selected),
            "failed": len(failures),
            "classHistogram": histogram,
            "class_histogram": histogram,
            "classInstanceHistogram": instance_histogram,
            "seed": seed,
            "imgsz": imgsz,
            "letterbox": {
                "method": "letterbox",
                "target": [imgsz, imgsz],
                "padValue": PAD_VALUE,
                "resample": "bilinear",
                "scale": "keep_aspect",
                "rounding": "round",
            },
            "files": selected,
            "failures": failures,
        }
        (output_dir / "calibration_report.json").write_bytes(_json_bytes(report))
        (output_dir / "README.md").write_text(
            "\n".join(
                [
                    "# INT8 校准集",
                    "",
                    f"- 抽样：{len(selected)} / 可用 {len(images)}（请求 {count}）",
                    f"- 图片尺寸：{imgsz} x {imgsz}，letterbox，JPEG quality=90",
                    f"- 随机种子：{seed}",
                    "",
                    "`dataset.txt` 中的路径相对于本 zip 根目录，解压后可直接使用。",
                    "`dataset_absolute.txt` 记录的是生成时服务器上的绝对路径；",
                    "RKNN Toolkit 需要“解压后仍然有效”的绝对路径，因此部署机器上应先",
                    "把本压缩包解压到固定目录，再按实际目录替换该文件中的路径。",
                    "",
                ]
            ),
            encoding="utf-8",
        )

        progress(db, job, percent=90, stage="package", message="打包校准集")
        zip_path_out = work_dir / f"calibration_{len(selected)}.zip"
        zip_directory(output_dir, zip_path_out)
        artifact = save_file(
            db,
            job,
            kind="dataset",
            name=f"calibration_{len(selected)}.zip",
            data=zip_path_out.read_bytes(),
            fmt="zip",
            meta={
                "tool": "int8_calibration",
                "requested": count,
                "selected": len(selected),
                "format": resolved_format,
                "imgsz": imgsz,
                "seed": seed,
            },
        )

    progress(db, job, percent=100, stage="done", message="校准集生成完成")
    return {
        "artifacts": [str(artifact.id)],
        "artifactId": str(artifact.id),
        "requested": count,
        "available": len(images),
        "selected": len(selected),
        "skipped": len(images) - len(selected),
        "classHistogram": histogram,
        "format": resolved_format,
        "imgsz": imgsz,
        "seed": seed,
        "report": report,
    }


# ── benchmark ──────────────────────────────────────


def _resolve_providers(ort: Any, raw: Any) -> tuple[list[str], list[str], list[str], list[str]]:
    available = list(ort.get_available_providers())
    requested = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    if not requested:
        requested = ["CPUExecutionProvider"]
    requested = list(dict.fromkeys(requested))
    chosen = [provider for provider in requested if provider in available]
    missing = [provider for provider in requested if provider not in available]
    if not chosen:
        fallback = (
            ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available[:1]
        )
        if not fallback:
            raise ValueError("onnxruntime 没有可用的 execution provider")
        chosen = fallback
    return requested, chosen, missing, available


def _create_session(ort: Any, path: Path, providers: list[str]) -> Any:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def _session_meta(session: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inputs = [
        {"name": item.name, "shape": list(item.shape or []), "type": item.type}
        for item in session.get_inputs()
    ]
    outputs = [
        {"name": item.name, "shape": list(item.shape or []), "type": item.type}
        for item in session.get_outputs()
    ]
    return inputs, outputs


def _benchmark_inputs(
    session: Any, spec: InputSpec, image_paths: list[Path], runs: int
) -> tuple[list[np.ndarray], list[dict[str, Any]], str, int]:
    if not image_paths:
        rng = np.random.default_rng(42)
        tensor, info = random_tensor(spec, rng)
        return [tensor], [info], "random", 0

    target = min(len(image_paths), max(1, runs))
    tensors: list[np.ndarray] = []
    infos: list[dict[str, Any]] = []
    for path in image_paths:
        if len(tensors) >= target:
            break
        try:
            tensor, info = preprocess_image(path, spec)
        except Exception:
            continue
        tensors.append(tensor)
        infos.append(info)
    if not tensors:
        raise ValueError("图片包中没有可读取的图片")
    return tensors, infos, "images", target


@tool(
    "model_benchmark",
    title="模型基准测试",
    description="onnxruntime 延迟/吞吐基准：首帧、warmup、均值/p50/p95、FPS 与 provider",
    category="inference",
    icon="gauge",
    params=[
        _artifact_param("source", "输入模型", ".onnx", description="当前仅支持 ONNX"),
        _artifact_param("images", "测试图片包", ".zip", required=False),
        _param("runs", "测量次数", "number", default=20, min=1, max=500),
        _param("warmup", "预热次数", "number", default=3, min=0, max=100),
        _param(
            "providers",
            "Providers",
            "select",
            default="CPUExecutionProvider",
            options=[
                "CPUExecutionProvider",
                "CUDAExecutionProvider",
                "TensorrtExecutionProvider",
                "OpenVINOExecutionProvider",
                "DmlExecutionProvider",
                "CoreMLExecutionProvider",
            ],
            help="不可用的 provider 会自动回退到 CPU，并在报告中标注",
        ),
        _param("imgsz", "输入尺寸", "number", default=0, min=0, max=4096, step=32),
    ],
)
def model_benchmark(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    source, path = _onnx_source(db, params, "source")
    runs = _int(params.get("runs"), 20, minimum=1, maximum=500, label="测量次数")
    warmup = _int(params.get("warmup"), 3, minimum=0, maximum=100, label="预热次数")
    imgsz = _int(params.get("imgsz"), 0, minimum=0, maximum=4096, label="输入尺寸")
    ort = require_onnxruntime()

    progress(db, job, percent=5, stage="prepare", message="准备基准测试")
    with tempfile.TemporaryDirectory(prefix="jev-benchmark-") as raw:
        work_dir = Path(raw)
        image_paths = _optional_images(db, params, work_dir)
        requested, chosen, missing, available = _resolve_providers(ort, params.get("providers"))
        session = _create_session(ort, path, chosen)
        check_cancel(db, job)

        spec = resolve_input_spec(session, imgsz)
        tensors, _, mode, preprocessed = _benchmark_inputs(session, spec, image_paths, runs)
        input_names, output_names = _session_meta(session)
        progress(db, job, percent=20, stage="warmup", message="预热模型")

        feed = {spec.name: tensors[0]}
        start = time.perf_counter()
        first_outputs = session.run(None, feed)
        first_ms = (time.perf_counter() - start) * 1000

        warmup_ms: list[float] = []
        for _ in range(warmup):
            check_cancel(db, job)
            start = time.perf_counter()
            session.run(None, feed)
            warmup_ms.append((time.perf_counter() - start) * 1000)

        measured: list[float] = []
        progress(db, job, percent=35, stage="measure", message=f"测量 {runs} 次", total=runs)
        for index in range(runs):
            check_cancel(db, job)
            feed = {spec.name: tensors[index % len(tensors)]}
            start = time.perf_counter()
            session.run(None, feed)
            measured.append((time.perf_counter() - start) * 1000)
            if (index + 1) % 10 == 0 or index + 1 == runs:
                progress(
                    db,
                    job,
                    percent=35 + 45 * (index + 1) / runs,
                    message=f"已测量 {index + 1}/{runs}",
                    current=index + 1,
                )

        stats = timing_stats(measured)
        fps = 1000.0 / stats["mean"] if stats["mean"] > 0 else 0.0
        report = {
            "source": {
                "artifactId": str(source.id),
                "name": source.name,
                "sizeBytes": path.stat().st_size,
            },
            "runs": runs,
            "warmup": warmup,
            "imgsz": imgsz,
            "effectiveImgsz": [spec.height, spec.width],
            "inputMode": mode,
            "imageCount": len(image_paths),
            "preprocessedImages": preprocessed,
            "providersRequested": requested,
            "providersAvailable": available,
            "providersMissing": missing,
            "providerUsed": session.get_providers()[0],
            "providers": list(session.get_providers()),
            "providerFallback": bool(missing or chosen[0] != requested[0]),
            "inputs": input_names,
            "outputs": output_names,
            "inputNames": [item["name"] for item in input_names],
            "outputNames": [item["name"] for item in output_names],
            "inputShapeUsed": list(tensors[0].shape),
            "outputShapes": [list(np.asarray(item).shape) for item in first_outputs],
            "modelSizeBytes": path.stat().st_size,
            "modelSize": path.stat().st_size,
            "firstRunMs": round(first_ms, 4),
            "warmupMs": [round(item, 4) for item in warmup_ms],
            "latencyMs": stats,
            "meanMs": stats["mean"],
            "p50Ms": stats["p50"],
            "p95Ms": stats["p95"],
            "minMs": stats["min"],
            "maxMs": stats["max"],
            "fps": round(fps, 3),
            "throughputFps": round(fps, 3),
            "totalMeasuredMs": round(sum(measured), 4),
            "runsDetail": [round(item, 4) for item in measured],
        }

        progress(db, job, percent=85, stage="save", message="保存基准报告")
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["run", "latency_ms"])
        for index, value in enumerate(measured, start=1):
            writer.writerow([index, f"{value:.4f}"])
        report_artifact = save_file(
            db,
            job,
            kind="report",
            name="benchmark_report.json",
            data=_json_bytes(report),
            fmt="json",
            meta={"tool": "model_benchmark", "runs": runs, "providerUsed": report["providerUsed"]},
        )
        csv_artifact = save_file(
            db,
            job,
            kind="report",
            name="benchmark_runs.csv",
            data=buffer.getvalue().encode("utf-8"),
            fmt="csv",
            meta={"tool": "model_benchmark", "runs": runs},
        )

    progress(db, job, percent=100, stage="done", message="基准测试完成")
    return {
        "artifacts": [str(report_artifact.id), str(csv_artifact.id)],
        "reportArtifactId": str(report_artifact.id),
        "csvArtifactId": str(csv_artifact.id),
        "report": report,
    }


# ── model comparison ───────────────────────────────


def _match_detections(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    match_iou: float,
) -> tuple[int, int, int, float, int, list[tuple[int, int, float]]]:
    pairs: list[tuple[float, int, int]] = []
    for left_index, first in enumerate(left):
        first_box = [first["x1"], first["y1"], first["x2"], first["y2"]]
        for right_index, second in enumerate(right):
            if first["classId"] != second["classId"]:
                continue
            second_box = [second["x1"], second["y1"], second["x2"], second["y2"]]
            overlap = box_iou(first_box, second_box)
            if overlap >= match_iou:
                pairs.append((overlap, left_index, right_index))
    pairs.sort(reverse=True)

    used_left: set[int] = set()
    used_right: set[int] = set()
    matched_pairs: list[tuple[int, int, float]] = []
    for overlap, left_index, right_index in pairs:
        if left_index in used_left or right_index in used_right:
            continue
        used_left.add(left_index)
        used_right.add(right_index)
        matched_pairs.append((left_index, right_index, overlap))

    class_mismatches = 0
    for first in left:
        first_box = [first["x1"], first["y1"], first["x2"], first["y2"]]
        for second in right:
            if first["classId"] == second["classId"]:
                continue
            second_box = [second["x1"], second["y1"], second["x2"], second["y2"]]
            if box_iou(first_box, second_box) >= match_iou:
                class_mismatches += 1

    matched = len(matched_pairs)
    mean_iou = sum(item[2] for item in matched_pairs) / matched if matched else 0.0
    return (
        matched,
        len(left) - matched,
        len(right) - matched,
        mean_iou,
        class_mismatches,
        matched_pairs,
    )


def _open_source(source: Path | Image.Image) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.copy()
    with Image.open(source) as image:
        return image.convert("RGB")


@tool(
    "model_compare",
    title="模型对比",
    description="两个 ONNX 模型跑同一批图片，输出匹配数、漏检/多检、IoU 一致率与逐图 CSV",
    category="inference",
    icon="compare",
    params=[
        _artifact_param("source_a", "模型 A", ".onnx"),
        _artifact_param("source_b", "模型 B", ".onnx"),
        _artifact_param("images", "测试图片包", ".zip", required=False),
        _param("conf", "置信度阈值", "number", default=0.25, min=0, max=1, step=0.01),
        _param("iou", "NMS IoU", "number", default=0.45, min=0, max=1, step=0.01),
        _param("imgsz", "输入尺寸", "number", default=0, min=0, max=4096, step=32),
        _param("match_iou", "匹配 IoU", "number", default=0.5, min=0, max=1, step=0.01),
    ],
)
def model_compare(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    source_a, path_a = _onnx_source(db, params, "source_a")
    source_b, path_b = _onnx_source(db, params, "source_b")
    conf = _float(params.get("conf"), 0.25, minimum=0, maximum=1, label="置信度阈值")
    iou = _float(params.get("iou"), 0.45, minimum=0, maximum=1, label="NMS IoU")
    imgsz = _int(params.get("imgsz"), 0, minimum=0, maximum=4096, label="输入尺寸")
    match_iou = _float(params.get("match_iou"), 0.5, minimum=0, maximum=1, label="匹配 IoU")
    ort = require_onnxruntime()

    progress(db, job, percent=5, stage="prepare", message="加载两个模型")
    with tempfile.TemporaryDirectory(prefix="jev-compare-") as raw:
        work_dir = Path(raw)
        image_paths = _optional_images(db, params, work_dir)
        providers = (
            ["CPUExecutionProvider"]
            if "CPUExecutionProvider" in ort.get_available_providers()
            else ort.get_available_providers()
        )
        session_a = _create_session(ort, path_a, providers)
        session_b = _create_session(ort, path_b, providers)
        check_cancel(db, job)

        spec_a = resolve_input_spec(session_a, imgsz)
        spec_b = resolve_input_spec(session_b, imgsz)
        inputs_a, outputs_a_meta = _session_meta(session_a)
        inputs_b, outputs_b_meta = _session_meta(session_b)
        output_names_a = [item["name"] for item in outputs_a_meta]
        output_names_b = [item["name"] for item in outputs_b_meta]

        if image_paths:
            sources: list[tuple[str, Path | Image.Image]] = [
                (path.name, path) for path in image_paths
            ]
            mode = "images"
        else:
            rng = np.random.default_rng(42)
            synthetic = Image.fromarray(
                rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), mode="RGB"
            )
            sources = [("random.jpg", synthetic)]
            mode = "random"

        progress(db, job, percent=15, stage="warmup", message="预热两个模型")
        warm_image = _open_source(sources[0][1])
        session_a.run(None, {spec_a.name: preprocess_pil(warm_image, spec_a)[0]})
        session_b.run(None, {spec_b.name: preprocess_pil(warm_image, spec_b)[0]})
        check_cancel(db, job)

        per_image: list[dict[str, Any]] = []
        total_matched = 0
        total_only_a = 0
        total_only_b = 0
        total_a = 0
        total_b = 0
        total_iou = 0.0
        total_class_mismatches = 0
        latency_a: list[float] = []
        latency_b: list[float] = []
        decodable = True
        first_stats: dict[str, Any] | None = None

        progress(db, job, percent=25, stage="compare", message="逐图推理", total=len(sources))
        for index, (name, source) in enumerate(sources):
            check_cancel(db, job)
            image = _open_source(source)
            tensor_a, info_a = preprocess_pil(image, spec_a)
            tensor_b, info_b = preprocess_pil(image, spec_b)

            start = time.perf_counter()
            result_a = session_a.run(None, {spec_a.name: tensor_a})
            time_a = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            result_b = session_b.run(None, {spec_b.name: tensor_b})
            time_b = (time.perf_counter() - start) * 1000
            latency_a.append(time_a)
            latency_b.append(time_b)

            detections_a, ok_a, reason_a = decode_yolo_outputs(
                result_a,
                input_width=spec_a.width,
                input_height=spec_a.height,
                original_width=info_a["originalWidth"],
                original_height=info_a["originalHeight"],
                scale=info_a["scale"],
                pad_x=info_a["padX"],
                pad_y=info_a["padY"],
                conf=conf,
                iou=iou,
            )
            detections_b, ok_b, reason_b = decode_yolo_outputs(
                result_b,
                input_width=spec_b.width,
                input_height=spec_b.height,
                original_width=info_b["originalWidth"],
                original_height=info_b["originalHeight"],
                scale=info_b["scale"],
                pad_x=info_b["padX"],
                pad_y=info_b["padY"],
                conf=conf,
                iou=iou,
            )
            if not ok_a or not ok_b:
                decodable = False
                matched = only_a = only_b = class_mismatches = 0
                mean_iou = 0.0
            else:
                matched, only_a, only_b, mean_iou, class_mismatches, _ = _match_detections(
                    detections_a, detections_b, match_iou
                )

            entry: dict[str, Any] = {
                "image": name,
                "width": info_a["originalWidth"],
                "height": info_a["originalHeight"],
                "matched": matched,
                "onlyA": only_a,
                "onlyB": only_b,
                "meanMatchedIou": round(mean_iou, 4),
                "classMismatches": class_mismatches,
                "detectionsA": len(detections_a),
                "detectionsB": len(detections_b),
                "latencyAMs": round(time_a, 4),
                "latencyBMs": round(time_b, 4),
                "decodableA": ok_a,
                "decodableB": ok_b,
            }
            if reason_a:
                entry["reasonA"] = reason_a
            if reason_b:
                entry["reasonB"] = reason_b
            if not ok_a:
                entry["tensorStatsA"] = tensor_stats(result_a, output_names_a)
            if not ok_b:
                entry["tensorStatsB"] = tensor_stats(result_b, output_names_b)
            if first_stats is None and (not ok_a or not ok_b):
                first_stats = {
                    "image": name,
                    "a": tensor_stats(result_a, output_names_a) if not ok_a else [],
                    "b": tensor_stats(result_b, output_names_b) if not ok_b else [],
                }
            per_image.append(entry)

            total_matched += matched
            total_only_a += only_a
            total_only_b += only_b
            total_a += len(detections_a)
            total_b += len(detections_b)
            total_iou += mean_iou * matched
            total_class_mismatches += class_mismatches
            progress(
                db,
                job,
                percent=25 + 55 * (index + 1) / len(sources),
                message=f"已比较 {index + 1}/{len(sources)}",
                current=index + 1,
            )

        denominator = total_matched + total_only_a + total_only_b
        agreement = total_matched / denominator if denominator else 1.0
        mean_iou = total_iou / total_matched if total_matched else 0.0
        report = {
            "images": len(sources),
            "mode": mode,
            "conf": conf,
            "iou": iou,
            "matchIou": match_iou,
            "imgsz": imgsz,
            "effectiveImgszA": [spec_a.height, spec_a.width],
            "effectiveImgszB": [spec_b.height, spec_b.width],
            "modelA": {
                "artifactId": str(source_a.id),
                "name": source_a.name,
                "sizeBytes": path_a.stat().st_size,
                "inputs": inputs_a,
                "outputs": outputs_a_meta,
                "providers": list(session_a.get_providers()),
            },
            "modelB": {
                "artifactId": str(source_b.id),
                "name": source_b.name,
                "sizeBytes": path_b.stat().st_size,
                "inputs": inputs_b,
                "outputs": outputs_b_meta,
                "providers": list(session_b.get_providers()),
            },
            "decodable": decodable,
            "agreementRate": round(agreement, 4),
            "meanMatchedIou": round(mean_iou, 4),
            "avgDetectionsA": round(total_a / len(sources), 3) if sources else 0.0,
            "avgDetectionsB": round(total_b / len(sources), 3) if sources else 0.0,
            "totalMatched": total_matched,
            "totalOnlyA": total_only_a,
            "totalOnlyB": total_only_b,
            "classMismatches": total_class_mismatches,
            "latencyAMs": round(float(np.mean(latency_a)), 4) if latency_a else 0.0,
            "latencyBMs": round(float(np.mean(latency_b)), 4) if latency_b else 0.0,
            "latencyStatsA": timing_stats(latency_a),
            "latencyStatsB": timing_stats(latency_b),
            "perImage": per_image,
        }
        if first_stats is not None:
            report["tensorStats"] = first_stats

        progress(db, job, percent=85, stage="save", message="保存对比报告")
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "image",
                "matched",
                "onlyA",
                "onlyB",
                "meanMatchedIou",
                "classMismatches",
                "detectionsA",
                "detectionsB",
                "latencyAMs",
                "latencyBMs",
                "decodableA",
                "decodableB",
            ]
        )
        for entry in per_image:
            writer.writerow(
                [
                    entry["image"],
                    entry["matched"],
                    entry["onlyA"],
                    entry["onlyB"],
                    f"{entry['meanMatchedIou']:.4f}",
                    entry["classMismatches"],
                    entry["detectionsA"],
                    entry["detectionsB"],
                    f"{entry['latencyAMs']:.4f}",
                    f"{entry['latencyBMs']:.4f}",
                    str(entry["decodableA"]).lower(),
                    str(entry["decodableB"]).lower(),
                ]
            )
        report_artifact = save_file(
            db,
            job,
            kind="report",
            name="compare_report.json",
            data=_json_bytes(report),
            fmt="json",
            meta={"tool": "model_compare", "decodable": decodable},
        )
        csv_artifact = save_file(
            db,
            job,
            kind="report",
            name="compare_per_image.csv",
            data=buffer.getvalue().encode("utf-8"),
            fmt="csv",
            meta={"tool": "model_compare", "images": len(sources)},
        )

    progress(db, job, percent=100, stage="done", message="模型对比完成")
    return {
        "artifacts": [str(report_artifact.id), str(csv_artifact.id)],
        "reportArtifactId": str(report_artifact.id),
        "csvArtifactId": str(csv_artifact.id),
        "decodable": decodable,
        "report": report,
    }


# ── environment check ──────────────────────────────


def _human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _safe_probe(func: Any) -> dict[str, Any]:
    try:
        result = func()
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}
    if not isinstance(result, dict):
        return {"status": "ok", "version": str(result)}
    result.setdefault("status", "ok")
    result.setdefault("detail", "")
    return result


def _version_probe(distribution: str, module_name: str | None = None) -> dict[str, Any]:
    version: str | None = None
    try:
        version = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        version = None
    if module_name:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            if version is None:
                return {"status": "missing", "detail": str(exc)}
            return {"status": "error", "version": version, "detail": str(exc)}
        version = version or getattr(module, "__version__", None)
    if version is None:
        return {"status": "missing", "detail": f"未安装 {distribution}"}
    return {"status": "ok", "version": str(version)}


def _probe_torch() -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        return {"status": "missing", "detail": f"{exc}；请 pip install torch"}
    result: dict[str, Any] = {
        "status": "ok",
        "version": torch.__version__,
        "cudaAvailable": False,
        "rocm": bool(getattr(torch.version, "hip", None)),
        "device": "cpu",
        "deviceCount": 0,
        "deviceName": None,
        "detail": "",
    }
    try:
        result["cudaAvailable"] = bool(torch.cuda.is_available())
        result["deviceCount"] = int(torch.cuda.device_count())
        if result["cudaAvailable"]:
            result["device"] = "rocm" if result["rocm"] else "cuda"
        if result["deviceCount"]:
            result["deviceName"] = torch.cuda.get_device_name(0)
        else:
            result["deviceName"] = result["device"]
    except Exception as exc:
        result["detail"] = f"CUDA 探测失败: {type(exc).__name__}: {exc}"
    return result


def _probe_onnxruntime() -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"status": "missing", "detail": f"{exc}；请 pip install onnxruntime"}
    try:
        providers = list(ort.get_available_providers())
    except Exception as exc:
        return {
            "status": "error",
            "version": getattr(ort, "__version__", ""),
            "detail": f"{type(exc).__name__}: {exc}",
        }
    return {
        "status": "ok",
        "version": getattr(ort, "__version__", ""),
        "providers": providers,
    }


def _probe_openvino() -> dict[str, Any]:
    try:
        import openvino as ov
    except ImportError as exc:
        return {"status": "missing", "detail": str(exc)}
    result: dict[str, Any] = {
        "status": "ok",
        "version": getattr(ov, "__version__", ""),
        "devices": [],
    }
    try:
        result["devices"] = list(ov.Core().available_devices)
    except Exception as exc:
        result["detail"] = f"{type(exc).__name__}: {exc}"
    return result


def _probe_rknn() -> dict[str, Any]:
    try:
        import rknn.api  # noqa: F401
    except ImportError as exc:
        return {"status": "missing", "detail": f"{exc}；请 pip install rknn-toolkit2"}
    for distribution in ("rknn-toolkit2", "rknn-toolkit-lite2"):
        try:
            return {"status": "ok", "version": metadata.version(distribution)}
        except metadata.PackageNotFoundError:
            continue
    return {"status": "ok", "version": ""}


def _probe_ffmpeg() -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError as exc:
        return {"status": "missing", "detail": f"{exc}；请安装 ffmpeg"}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}
    lines = (result.stdout or result.stderr).splitlines()
    if result.returncode != 0 or not lines:
        return {"status": "error", "detail": lines[0] if lines else "ffmpeg 返回非零状态"}
    return {"status": "ok", "version": lines[0]}


def _dir_stats(path: Path, limit: int = 100_000) -> dict[str, Any]:
    try:
        if not path.exists():
            return {
                "status": "missing",
                "exists": False,
                "path": str(path),
                "sizeBytes": 0,
                "sizeHuman": "0 B",
                "files": 0,
            }
        size = 0
        files = 0
        truncated = False
        for item in path.rglob("*"):
            try:
                if not item.is_file():
                    continue
                size += item.stat().st_size
            except OSError:
                continue
            files += 1
            if files >= limit:
                truncated = True
                break
        return {
            "status": "ok",
            "exists": True,
            "path": str(path),
            "sizeBytes": size,
            "sizeHuman": _human_bytes(size),
            "files": files,
            "truncated": truncated,
        }
    except Exception as exc:
        return {
            "status": "error",
            "exists": path.exists(),
            "path": str(path),
            "detail": f"{type(exc).__name__}: {exc}",
        }


def _probe_model_dirs() -> dict[str, Any]:
    candidates = [
        ("model", Path(settings.resolved_model_dir)),
        ("modelscope", Path(settings.resolved_modelscope_dir)),
    ]
    if settings.sam3_model_path:
        candidates.append(("sam3", Path(settings.sam3_model_path)))
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for name, path in candidates:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        item = _dir_stats(path)
        item["name"] = name
        items.append(item)
    return {"status": "ok", "items": items}


def _probe_database(db: Session) -> dict[str, Any]:
    safe_url = ""
    try:
        bind = db.get_bind()
        url = getattr(bind, "url", None)
        if url is not None:
            safe_url = url.render_as_string(hide_password=True)
    except Exception:
        safe_url = ""
    try:
        db.execute(text("SELECT 1"))
        return {
            "status": "ok",
            "dialect": getattr(getattr(db.get_bind(), "dialect", None), "name", ""),
            "url": safe_url,
            "query": "SELECT 1",
            "result": 1,
        }
    except Exception as exc:
        return {
            "status": "error",
            "url": safe_url,
            "detail": f"{type(exc).__name__}: {exc}",
        }


def _probe_artifact_dir() -> dict[str, Any]:
    path = settings.artifact_dir
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=".env_check_", dir=path, delete=False
    ) as handle:
        name = handle.name
        handle.write(b"ok")
        handle.flush()
        os.fsync(handle.fileno())
    with contextlib.suppress(OSError):
        Path(name).unlink()
    return {
        "status": "ok",
        "path": str(path),
        "writable": True,
        "freeBytes": shutil.disk_usage(path).free,
    }


def _probe_memory() -> dict[str, Any]:
    try:
        import psutil

        memory = psutil.virtual_memory()
        return {
            "status": "ok",
            "totalBytes": int(memory.total),
            "availableBytes": int(memory.available),
            "usedBytes": int(memory.used),
            "percent": float(memory.percent),
        }
    except ImportError:
        pass
    try:
        values: dict[str, int] = {}
        with Path("/proc/meminfo").open(encoding="utf-8") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in {"MemTotal", "MemAvailable"}:
                    values[key] = int(rest.strip().split()[0]) * 1024
        return {
            "status": "ok",
            "totalBytes": values.get("MemTotal", 0),
            "availableBytes": values.get("MemAvailable", 0),
        }
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


def _probe_deep() -> dict[str, Any]:
    try:
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper
    except ImportError as exc:
        return {
            "status": "missing",
            "detail": f"{exc}；deep 模式需要 pip install onnx onnxruntime",
        }
    try:
        images = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])
        output = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 32, 32])
        node = helper.make_node("Identity", ["images"], ["output0"])
        graph = helper.make_graph([node], "env_check", [images], [output])
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        onnx.checker.check_model(model)
        providers = (
            ["CPUExecutionProvider"]
            if "CPUExecutionProvider" in ort.get_available_providers()
            else ort.get_available_providers()
        )
        session = ort.InferenceSession(model.SerializeToString(), providers=providers)
        tensor = np.zeros((1, 3, 32, 32), dtype=np.float32)
        start = time.perf_counter()
        outputs = session.run(None, {"images": tensor})
        latency = (time.perf_counter() - start) * 1000
        return {
            "status": "ok",
            "latencyMs": round(latency, 4),
            "providerUsed": session.get_providers()[0],
            "outputShapes": [list(np.asarray(item).shape) for item in outputs],
        }
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


def _env_markdown(report: dict[str, Any]) -> str:
    rows = [
        ("Python", report["python"]),
        ("平台", report["platform"]),
        ("PyTorch", report["torch"]),
        ("ONNX", report["onnx"]),
        ("ONNX Runtime", report["onnxruntime"]),
        ("OpenVINO", report["openvino"]),
        ("TensorRT", report["tensorrt"]),
        ("RKNN Toolkit2", report["rknnToolkit2"]),
        ("Ultralytics", report["ultralytics"]),
        ("Pillow", report["pillow"]),
        ("NumPy", report["numpy"]),
        ("ffmpeg", report["ffmpeg"]),
        ("CPU", report["cpu"]),
        ("内存", report["memory"]),
        ("磁盘", report["disk"]),
        ("数据库", report["database"]),
        ("产物目录", report["artifactDir"]),
        ("模型目录", report["modelDirs"]),
        ("深度检测", report["deep"]),
    ]
    lines = ["# 环境自检报告", "", f"生成时间：{report['generatedAt']}", ""]
    lines.extend(["| 项目 | 状态 | 详情 |", "|---|---|---|"])
    for label, value in rows:
        status = value.get("status", "ok") if isinstance(value, dict) else "ok"
        detail = _md_detail(value)
        lines.append(f"| {label} | {status} | {detail} |")
    if report.get("detail"):
        lines.extend(["", "## 说明", "", str(report["detail"])])
    lines.append("")
    return "\n".join(lines)


def _md_detail(value: Any) -> str:
    if not isinstance(value, dict):
        text = str(value)
    elif value.get("detail"):
        text = str(value["detail"])
    elif "items" in value:
        text = ", ".join(
            f"{item.get('name', '')}={item.get('sizeHuman', 'missing')}" for item in value["items"]
        )
    else:
        keys = (
            "version",
            "providers",
            "cudaAvailable",
            "rocm",
            "deviceName",
            "count",
            "totalBytes",
            "availableBytes",
            "freeBytes",
            "writable",
            "url",
            "latencyMs",
            "providerUsed",
        )
        parts = [
            f"{key}={value[key]}"
            for key in keys
            if key in value and value[key] not in (None, "", [])
        ]
        text = ", ".join(parts) or json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", " ").replace("|", "\\|")
    return text[:500]


@tool(
    "env_check",
    title="环境自检",
    description=(
        "检查 Python、PyTorch、ONNX Runtime、OpenVINO、TensorRT、RKNN、磁盘、数据库与模型目录"
    ),
    category="inference",
    icon="shieldcheck",
    params=[
        _param(
            "deep",
            "深度检测",
            "boolean",
            default=False,
            description="运行一次极小 ONNX 推理",
        )
    ],
)
def env_check(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    deep = _bool(params.get("deep"), False)
    progress(db, job, percent=5, stage="probe", message="检查运行时")
    check_cancel(db, job)

    report: dict[str, Any] = {
        "generatedAt": datetime.now(UTC).isoformat(),
        "python": {
            "status": "ok",
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "status": "ok",
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "torch": _safe_probe(_probe_torch),
        "onnx": _safe_probe(lambda: _version_probe("onnx", "onnx")),
        "onnxruntime": _safe_probe(_probe_onnxruntime),
        "openvino": _safe_probe(_probe_openvino),
        "tensorrt": _safe_probe(lambda: _version_probe("tensorrt", "tensorrt")),
        "rknnToolkit2": _safe_probe(_probe_rknn),
        "ultralytics": _safe_probe(lambda: _version_probe("ultralytics", "ultralytics")),
        "pillow": _safe_probe(lambda: _version_probe("Pillow", "PIL")),
        "numpy": _safe_probe(lambda: _version_probe("numpy", "numpy")),
    }
    progress(db, job, percent=30, stage="probe", message="检查系统资源")
    check_cancel(db, job)

    report["ffmpeg"] = _safe_probe(_probe_ffmpeg)
    report["cpu"] = _safe_probe(lambda: {"status": "ok", "count": os.cpu_count() or 0})
    report["memory"] = _safe_probe(_probe_memory)
    report["disk"] = _safe_probe(
        lambda: {
            "status": "ok",
            "path": str(settings.project_root),
            "totalBytes": shutil.disk_usage(settings.project_root).total,
            "usedBytes": shutil.disk_usage(settings.project_root).used,
            "freeBytes": shutil.disk_usage(settings.project_root).free,
        }
    )
    report["modelDirs"] = _safe_probe(_probe_model_dirs)
    report["artifactDir"] = _safe_probe(_probe_artifact_dir)
    progress(db, job, percent=60, stage="probe", message="检查数据库")
    check_cancel(db, job)

    report["database"] = _safe_probe(lambda: _probe_database(db))
    progress(db, job, percent=75, stage="probe", message="运行深度检测")
    report["deep"] = (
        _safe_probe(_probe_deep) if deep else {"status": "ok", "detail": "deep=false（已跳过）"}
    )
    check_cancel(db, job)

    progress(db, job, percent=90, stage="save", message="保存环境报告")
    json_artifact = save_file(
        db,
        job,
        kind="report",
        name="env_report.json",
        data=_json_bytes(report),
        fmt="json",
        meta={"tool": "env_check", "deep": deep},
    )
    markdown_artifact = save_file(
        db,
        job,
        kind="report",
        name="env_report.md",
        data=_env_markdown(report).encode("utf-8"),
        fmt="md",
        meta={"tool": "env_check"},
    )

    progress(db, job, percent=100, stage="done", message="环境自检完成")
    return {
        "artifacts": [str(json_artifact.id), str(markdown_artifact.id)],
        "reportArtifactId": str(json_artifact.id),
        "markdownArtifactId": str(markdown_artifact.id),
        "report": report,
    }
