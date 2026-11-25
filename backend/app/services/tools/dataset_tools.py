"""Dataset tools: audit, split, convert and LabelMe normalisation.

Every handler follows the ``handler(db, job, params) -> dict`` contract and
works in a temporary directory so large archives never accumulate in storage.
"""

from __future__ import annotations

import io
import json
import logging
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from ..dataset_import import detect_format, parse_dataset_dir
from ..dataset_import.helpers import upload_dir_override
from ..export_ops import (
    audit_items,
    build_export_zip,
    collect_images,
    find_bad_images,
    find_duplicates,
    items_from_parsed,
)
from .base import artifact_path, check_cancel, progress, require_artifact, save_file
from .registry import tool

logger = logging.getLogger(__name__)

_INPUT_PARAM = {
    "name": "input",
    "label": "输入数据包",
    "type": "artifact",
    "required": True,
    "accept": ".zip",
}

_FORMAT_OPTIONS = [
    "labelme",
    "coco",
    "voc",
    "yolo",
    "yolo-seg",
    "yolo-obb",
    "yolo-pose",
    "createml",
]


def _input_zip(db, params: dict[str, Any]) -> Path:
    value = (
        params.get("input")
        or params.get("artifact")
        or params.get("artifactId")
        or params.get("file")
    )
    return artifact_path(require_artifact(db, value))


def _extract(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                logger.warning("Skipping suspicious path in ZIP: %s", member.filename)
                continue
            archive.extract(member, destination)


def _load_items(extract: Path, fmt: str, work_dir: Path) -> tuple[str, list]:
    resolved = fmt if fmt and fmt != "auto" else detect_format(str(extract))
    with upload_dir_override(work_dir / "uploads"):
        parsed = parse_dataset_dir(str(extract), resolved)
    return resolved, items_from_parsed(parsed)


def _read_report(data: bytes) -> dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
        try:
            return json.loads(archive.read("report.json"))
        except KeyError:
            return {}


def _save_report(db, job, report: dict[str, Any]):
    payload = json.dumps(report, ensure_ascii=False, indent=2).encode()
    return save_file(
        db,
        job,
        kind="report",
        name="dataset_report.json",
        data=payload,
        fmt="json",
        meta={"tool": job.kind},
    )


def _parse_ratios(value: Any) -> dict[str, float] | None:
    if value is None or value == "":
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, (list, tuple)):
        return list(value)
    text = str(value).replace("/", ",").replace(" ", ",")
    parts = [part for part in text.split(",") if part]
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError("ratios 必须是 0.7,0.2,0.1 这样的数字") from exc
    if len(numbers) not in (2, 3):
        raise ValueError("ratios 需要 2 或 3 个数字（train/val/test）")
    return numbers


@tool(
    "dataset_audit",
    title="数据集体检",
    description="检查图片、类别分布、空标签、越界框、坏图和重复图片，输出 report.json",
    category="dataset",
    icon="clipboard-check",
    params=[
        _INPUT_PARAM,
        {
            "name": "format",
            "label": "格式",
            "type": "select",
            "default": "auto",
            "options": ["auto", *_FORMAT_OPTIONS],
        },
    ],
)
def dataset_audit(db, job, params: dict[str, Any]) -> dict[str, Any]:
    zip_path = _input_zip(db, params)
    progress(db, job, percent=5, stage="extract", message="解压数据包")

    with tempfile.TemporaryDirectory(prefix="dataset-audit-") as temp:
        work_dir = Path(temp)
        extract = work_dir / "extract"
        _extract(zip_path, extract)
        check_cancel(db, job)

        progress(db, job, percent=30, stage="parse", message="解析标注")
        fmt, items = _load_items(extract, params.get("format", "auto"), work_dir)
        check_cancel(db, job)

        progress(db, job, percent=70, stage="audit", message="检查图片与重复")
        image_paths = collect_images(extract)
        report = audit_items(items, check_images=False)
        report["format"] = fmt
        report["archive_images"] = len(image_paths)
        report["bad_images"] = find_bad_images(image_paths)
        report["duplicate_groups"] = find_duplicates(image_paths)
        report["duplicate_images"] = sum(
            len(group["files"]) - 1 for group in report["duplicate_groups"]
        )

        progress(db, job, percent=90, stage="save", message="保存报告")
        artifact = _save_report(db, job, report)

    return {"artifacts": [str(artifact.id)], "report": report}


@tool(
    "dataset_split",
    title="数据集切分",
    description="按类别分层切分 train/val/test，生成 images/labels 目录、data.yaml 和 report.json",
    category="dataset",
    icon="split",
    params=[
        _INPUT_PARAM,
        {
            "name": "format",
            "label": "输入格式",
            "type": "select",
            "default": "auto",
            "options": ["auto", *_FORMAT_OPTIONS],
        },
        {
            "name": "ratios",
            "label": "切分比例",
            "type": "text",
            "default": "0.7,0.2,0.1",
            "help": "train,val,test，允许 0",
            "options": ["0.7,0.2,0.1", "0.8,0.2", "0.9,0.1"],
        },
        {"name": "seed", "label": "随机种子", "type": "number", "default": 42},
        {"name": "allow_empty", "label": "保留空标签", "type": "boolean", "default": False},
        {
            "name": "oob_policy",
            "label": "越界处理",
            "type": "select",
            "default": "clip",
            "options": ["clip", "skip"],
        },
    ],
)
def dataset_split(db, job, params: dict[str, Any]) -> dict[str, Any]:
    zip_path = _input_zip(db, params)
    ratios = _parse_ratios(params.get("ratios"))
    seed = int(params.get("seed", 42) or 42)
    allow_empty = bool(params.get("allow_empty", False))
    oob_policy = str(params.get("oob_policy", "clip") or "clip")

    progress(db, job, percent=5, stage="extract", message="解压数据包")
    with tempfile.TemporaryDirectory(prefix="dataset-split-") as temp:
        work_dir = Path(temp)
        extract = work_dir / "extract"
        _extract(zip_path, extract)
        check_cancel(db, job)

        progress(db, job, percent=35, stage="parse", message="解析标注")
        source, items = _load_items(extract, params.get("format", "auto"), work_dir)
        target_fmt = source if source in ("yolo-seg", "yolo-obb", "yolo-pose") else "yolo"
        check_cancel(db, job)

        progress(db, job, percent=60, stage="split", message="分层切分并打包")
        data = build_export_zip(
            items,
            fmt=target_fmt,
            ratios=ratios,
            seed=seed,
            split=True,
            allow_empty=allow_empty,
            oob_policy=oob_policy,
        )
        report = _read_report(data)

        progress(db, job, percent=90, stage="save", message="保存切分数据包")
        name = f"{zip_path.stem}_{target_fmt}_split.zip"
        dataset_artifact = save_file(db, job, kind="dataset", name=name, data=data, fmt="zip")
        report_artifact = _save_report(db, job, report)

    return {
        "artifacts": [str(dataset_artifact.id), str(report_artifact.id)],
        "report": report,
    }


@tool(
    "dataset_convert",
    title="数据集格式转换",
    description="LabelMe / COCO / VOC / YOLO / YOLO-seg / CreateML 互转，输出 ZIP 和 report.json",
    category="dataset",
    icon="swap",
    params=[
        _INPUT_PARAM,
        {
            "name": "from",
            "label": "源格式",
            "type": "select",
            "default": "auto",
            "options": ["auto", *_FORMAT_OPTIONS],
        },
        {
            "name": "to",
            "label": "目标格式",
            "type": "select",
            "default": "coco",
            "options": _FORMAT_OPTIONS,
            "required": True,
        },
        {
            "name": "ratios",
            "label": "切分比例（可选）",
            "type": "text",
            "default": "",
            "help": "留空则整包转换；如 0.7,0.2,0.1",
            "options": ["0.7,0.2,0.1", "0.8,0.2", "0.9,0.1"],
        },
        {"name": "seed", "label": "随机种子", "type": "number", "default": 42},
        {"name": "allow_empty", "label": "保留空标签", "type": "boolean", "default": False},
        {
            "name": "oob_policy",
            "label": "越界处理",
            "type": "select",
            "default": "clip",
            "options": ["clip", "skip"],
        },
    ],
)
def dataset_convert(db, job, params: dict[str, Any]) -> dict[str, Any]:
    zip_path = _input_zip(db, params)
    target = str(params.get("to") or "coco").lower()
    if target not in _FORMAT_OPTIONS:
        raise ValueError(f"不支持的目标格式: {target}")
    ratios = _parse_ratios(params.get("ratios"))
    seed = int(params.get("seed", 42) or 42)

    progress(db, job, percent=5, stage="extract", message="解压数据包")
    with tempfile.TemporaryDirectory(prefix="dataset-convert-") as temp:
        work_dir = Path(temp)
        extract = work_dir / "extract"
        _extract(zip_path, extract)
        check_cancel(db, job)

        progress(db, job, percent=30, stage="parse", message="解析源格式")
        source, items = _load_items(extract, params.get("from", "auto"), work_dir)
        check_cancel(db, job)

        progress(db, job, percent=60, stage="convert", message=f"{source} → {target}")
        data = build_export_zip(
            items,
            fmt=target,
            ratios=ratios,
            seed=seed,
            split=ratios is not None,
            allow_empty=bool(params.get("allow_empty", False)),
            oob_policy=str(params.get("oob_policy", "clip") or "clip"),
        )
        report = _read_report(data)
        report["source_format"] = source
        report["target_format"] = target

        progress(db, job, percent=90, stage="save", message="保存转换结果")
        name = f"{zip_path.stem}_{source}_to_{target}.zip"
        dataset_artifact = save_file(db, job, kind="dataset", name=name, data=data, fmt="zip")
        report_artifact = _save_report(db, job, report)

    return {
        "artifacts": [str(dataset_artifact.id), str(report_artifact.id)],
        "report": report,
    }


@tool(
    "labelme_import",
    title="LabelMe 导入",
    description="解析 LabelMe ZIP（矩形 + 多边形）并规范化为 COCO/YOLO 数据包",
    category="dataset",
    icon="tag",
    params=[
        _INPUT_PARAM,
        {
            "name": "to",
            "label": "输出格式",
            "type": "select",
            "default": "coco",
            "options": _FORMAT_OPTIONS,
        },
        {
            "name": "ratios",
            "label": "切分比例（可选）",
            "type": "text",
            "default": "",
            "help": "留空则整包输出；如 0.7,0.2,0.1",
            "options": ["0.7,0.2,0.1", "0.8,0.2", "0.9,0.1"],
        },
        {"name": "seed", "label": "随机种子", "type": "number", "default": 42},
    ],
)
def labelme_import(db, job, params: dict[str, Any]) -> dict[str, Any]:
    zip_path = _input_zip(db, params)
    target = str(params.get("to") or "coco").lower()
    if target not in _FORMAT_OPTIONS:
        raise ValueError(f"不支持的目标格式: {target}")
    ratios = _parse_ratios(params.get("ratios"))
    seed = int(params.get("seed", 42) or 42)

    progress(db, job, percent=5, stage="extract", message="解压 LabelMe 数据包")
    with tempfile.TemporaryDirectory(prefix="labelme-import-") as temp:
        work_dir = Path(temp)
        extract = work_dir / "extract"
        _extract(zip_path, extract)
        check_cancel(db, job)

        progress(db, job, percent=35, stage="parse", message="解析 LabelMe JSON")
        _, items = _load_items(extract, "labelme", work_dir)
        check_cancel(db, job)

        progress(db, job, percent=65, stage="normalize", message=f"输出 {target}")
        data = build_export_zip(
            items,
            fmt=target,
            ratios=ratios,
            seed=seed,
            split=ratios is not None,
            allow_empty=bool(params.get("allow_empty", False)),
        )
        report = _read_report(data)
        report["source_format"] = "labelme"
        report["target_format"] = target

        progress(db, job, percent=90, stage="save", message="保存规范化数据包")
        name = f"{zip_path.stem}_labelme_{target}.zip"
        dataset_artifact = save_file(db, job, kind="dataset", name=name, data=data, fmt="zip")
        report_artifact = _save_report(db, job, report)

    return {
        "artifacts": [str(dataset_artifact.id), str(report_artifact.id)],
        "report": report,
    }
