"""ONNX exporter plus shared ONNX inspection helpers."""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from .base import (
    BaseExporter,
    CancelCallback,
    ExportError,
    ExportResult,
    ProgressCallback,
    output_stem,
    register,
    require_module,
    stage_source,
    unique_path,
)

_TORCH_SUFFIXES = (".pt", ".pth")


def load_onnx(path: Path, *, load_external_data: bool = True):
    onnx = require_module("onnx", "onnx", "onnx")
    try:
        return onnx, onnx.load(str(path), load_external_data=load_external_data)
    except Exception as exc:  # noqa: BLE001 - surfaced to the tool result
        raise ExportError(f"无法读取 ONNX 模型 {path.name}: {exc}") from exc


def _shape(value_info) -> list[int | str | None]:
    tensor_type = value_info.type.tensor_type
    dims: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(dim.dim_param)
        else:
            dims.append(None)
    return dims


def _value_info(onnx, value_info) -> dict[str, Any]:
    tensor_type = value_info.type.tensor_type
    dtype = onnx.TensorProto.DataType.Name(tensor_type.elem_type).lower()
    return {"name": value_info.name, "shape": _shape(value_info), "dtype": dtype}


def describe_onnx(model, onnx_module=None) -> dict[str, Any]:
    """Return a JSON-serialisable description of an ONNX ModelProto."""
    onnx = onnx_module or require_module("onnx", "onnx", "onnx")
    operators = Counter(node.op_type for node in model.graph.node)
    return {
        "irVersion": int(model.ir_version),
        "opset": [
            {"domain": item.domain or "ai.onnx", "version": int(item.version)}
            for item in model.opset_import
        ],
        "producer": {"name": model.producer_name, "version": model.producer_version},
        "inputs": [_value_info(onnx, item) for item in model.graph.input],
        "outputs": [_value_info(onnx, item) for item in model.graph.output],
        "nodeCount": len(model.graph.node),
        "initializerCount": len(model.graph.initializer),
        "operators": {
            "total": sum(operators.values()),
            "top": [{"name": name, "count": count} for name, count in operators.most_common(10)],
        },
    }


def _set_static_batch(model, batch: int) -> None:
    if not model.graph.input:
        raise ExportError("ONNX 模型没有输入，无法固定 batch")
    shape = model.graph.input[0].type.tensor_type.shape
    if not shape.dim:
        raise ExportError("ONNX 输入没有维度信息，无法固定 batch")
    dim = shape.dim[0]
    if dim.HasField("dim_param"):
        dim.ClearField("dim_param")
    dim.dim_value = int(batch)


def _convert_opset(model, opset: int):
    current = {item.domain or "ai.onnx": int(item.version) for item in model.opset_import}
    if current.get("ai.onnx") == opset:
        return model
    from onnx import version_converter

    try:
        return version_converter.convert_version(model, int(opset))
    except Exception as exc:  # noqa: BLE001 - version converter messages are useful
        raise ExportError(f"ONNX opset 转换到 {opset} 失败: {exc}") from exc


def _simplify(model):
    """Return ``(model, backend)`` or ``(None, "")`` when no simplifier exists."""
    try:
        from onnxsim import simplify
    except ImportError:
        simplify = None
    if simplify is not None:
        try:
            simplified, ok = simplify(model)
        except Exception as exc:  # noqa: BLE001
            raise ExportError(f"onnxsim 简化失败: {exc}") from exc
        if not ok:
            raise ExportError("onnxsim 简化后校验失败")
        return simplified, "onnxsim"

    try:
        import onnxslim
    except ImportError:
        return None, ""
    try:
        simplified = onnxslim.slim(model)
    except Exception as exc:  # noqa: BLE001
        raise ExportError(f"onnxslim 简化失败: {exc}") from exc
    return (simplified if simplified is not None else model), "onnxslim"


def optimize_onnx(
    source: Path,
    target: Path,
    *,
    opset: int | None = None,
    simplify: bool = True,
    static_batch: int | None = None,
    strict_simplify: bool = False,
) -> dict[str, Any]:
    """Copy/convert an ONNX model in place.

    ``strict_simplify`` makes a missing onnxsim/onnxslim an error. Tools that only
    need fixed shapes call this with ``False`` and receive a note instead.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    needs_model = bool(opset) or static_batch is not None or simplify
    if not needs_model:
        shutil.copy2(source, target)
        return {"simplified": False, "notes": notes, "backend": "", "opset": None}

    onnx, model = load_onnx(source)
    original_opset = next(
        (int(item.version) for item in model.opset_import if not item.domain), None
    )

    if opset:
        model = _convert_opset(model, int(opset))
        notes.append(f"opset: {original_opset} -> {opset}")
    if static_batch is not None:
        _set_static_batch(model, int(static_batch))
        notes.append(f"固定 batch: {int(static_batch)}")

    simplified = False
    backend = ""
    if simplify:
        simplified_model, backend = _simplify(model)
        if simplified_model is None:
            message = "未安装 onnxslim 或 onnxsim，已跳过简化"
            if strict_simplify:
                raise ExportError("未安装 onnxslim 或 onnxsim，请 pip install onnxslim")
            notes.append(message)
        else:
            model = simplified_model
            simplified = True
            notes.append(f"已使用 {backend} 简化")

    onnx.save(model, str(target))
    final_opset = next((int(item.version) for item in model.opset_import if not item.domain), None)
    return {
        "simplified": simplified,
        "backend": backend,
        "opset": final_opset,
        "notes": notes,
    }


class OnnxExporter(BaseExporter):
    format = "onnx"
    title = "ONNX"
    extensions = (*_TORCH_SUFFIXES, ".onnx")

    def export(
        self,
        source: Path,
        out_dir: Path,
        options: dict[str, Any],
        progress: ProgressCallback | None = None,
        cancel: CancelCallback | None = None,
    ) -> ExportResult:
        suffix = source.suffix.lower()
        if suffix not in self.extensions:
            raise ExportError(f"ONNX 导出不支持 {suffix or '无扩展名'}，仅支持 .pt/.pth/.onnx")

        imgsz = int(options.get("imgsz") or 640)
        batch = int(options.get("batch") or 1)
        opset = options.get("opset")
        simplify = bool(options.get("simplify", True))
        dynamic = bool(options.get("dynamic", False))
        nms_option = options.get("nms", False)
        nms = nms_option if nms_option is None else bool(nms_option)
        half = bool(options.get("half", False))

        out_dir.mkdir(parents=True, exist_ok=True)
        if suffix == ".onnx":
            return self._copy_existing(
                source,
                out_dir,
                options,
                simplify=simplify,
                opset=opset,
                progress=progress,
                cancel=cancel,
            )

        self.report(progress, 5, "加载 ultralytics 模型")
        self.check_cancel(cancel)
        ultralytics = require_module("ultralytics", "ultralytics", "ultralytics")

        target = unique_path(out_dir, f"{output_stem(source, options)}.onnx")
        self.report(progress, 10, f"导出 ONNX（imgsz={imgsz}, batch={batch}）")
        export_options: dict[str, Any] = {
            "format": "onnx",
            "imgsz": imgsz,
            "batch": batch,
            "simplify": simplify,
            "dynamic": dynamic,
            "nms": nms,
        }
        if half:
            export_options["half"] = True
        if opset:
            export_options["opset"] = int(opset)

        self.report(progress, 8, "复制模型到临时目录")
        work_source = stage_source(source, out_dir / "_work")
        model = ultralytics.YOLO(str(work_source))
        try:
            exported = model.export(**export_options)
        except Exception as exc:  # noqa: BLE001 - ultralytics raises many types
            missing = getattr(exc, "name", None)
            if isinstance(exc, ModuleNotFoundError) and missing:
                raise ExportError(f"未安装 {missing}，请 pip install {missing}") from exc
            raise ExportError(f"ultralytics ONNX 导出失败: {exc}") from exc
        self.check_cancel(cancel)

        exported_path = self._resolve_exported(exported, work_source)
        if exported_path.resolve() != target.resolve():
            shutil.copy2(exported_path, target)

        self.report(progress, 95, "ONNX 导出完成")
        return ExportResult(
            format=self.format,
            path=target,
            meta={
                "imgsz": imgsz,
                "batch": batch,
                "opset": int(opset) if opset else None,
                "simplify": simplify,
                "dynamic": dynamic,
                "nms": nms,
                "half": half,
                "sourceFormat": suffix.lstrip("."),
            },
        )

    def _copy_existing(
        self,
        source: Path,
        out_dir: Path,
        options: dict[str, Any],
        *,
        simplify: bool,
        opset: Any,
        progress: ProgressCallback | None,
        cancel: CancelCallback | None,
    ) -> ExportResult:
        target = unique_path(out_dir, f"{output_stem(source, options)}.onnx")
        self.report(progress, 20, "复制现有 ONNX 模型")
        self.check_cancel(cancel)
        shutil.copy2(source, target)
        meta: dict[str, Any] = {"sourceFormat": "onnx", "simplify": simplify}
        if simplify or opset:
            self.report(progress, 55, "简化 / 转换 ONNX")
            meta.update(
                optimize_onnx(
                    target,
                    target,
                    opset=int(opset) if opset else None,
                    simplify=simplify,
                    strict_simplify=True,
                )
            )
        self.report(progress, 95, "ONNX 已就绪")
        return ExportResult(format=self.format, path=target, meta=meta)

    @staticmethod
    def _resolve_exported(exported: Any, source: Path) -> Path:
        candidates: list[Path] = []
        if isinstance(exported, (list, tuple)):
            candidates = [Path(item) for item in exported if item]
        elif exported:
            candidates = [Path(exported)]
        candidates.append(source.with_suffix(".onnx"))
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise ExportError("ultralytics 未返回 ONNX 文件，请检查导出日志")


register(OnnxExporter())
