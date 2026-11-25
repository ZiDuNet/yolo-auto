"""TensorRT engine builder using ``trtexec``."""

from __future__ import annotations

import shutil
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
    run_command,
    unique_path,
)
from .onnx_exporter import OnnxExporter

_TORCH_SUFFIXES = (".pt", ".pth")
_TRTEXEC_FALLBACKS = (
    "/usr/src/tensorrt/bin/trtexec",
    "/usr/local/bin/trtexec",
    "/opt/tensorrt/bin/trtexec",
)


def _find_trtexec() -> str | None:
    executable = shutil.which("trtexec")
    if executable:
        return executable
    for candidate in _TRTEXEC_FALLBACKS:
        path = Path(candidate)
        if path.exists() and path.is_file():
            return str(path)
    return None


def _input_name(onnx_path: Path) -> str:
    """Read the real graph input name; ultralytics uses ``images``."""
    try:
        import onnx

        model = onnx.load(str(onnx_path), load_external_data=False)
        if model.graph.input:
            return model.graph.input[0].name
    except Exception:  # noqa: BLE001 - trtexec can still use the fallback
        pass
    return "input"


def _shape(batch: int, imgsz: int, name: str) -> str:
    return f"{name}:{batch}x3x{imgsz}x{imgsz}"


class TensorRTExporter(BaseExporter):
    format = "tensorrt"
    title = "TensorRT"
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
            raise ExportError(f"TensorRT 导出不支持 {suffix or '无扩展名'}，仅支持 .pt/.pth/.onnx")

        trtexec = _find_trtexec()
        if trtexec is None:
            raise ExportError(
                "未安装 TensorRT (trtexec)，请 pip install tensorrt 并确保 trtexec 在 PATH 中"
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        imgsz = int(options.get("imgsz") or 640)
        batch = max(1, int(options.get("batch") or 1))
        max_batch = max(batch, int(options.get("max_batch") or batch))
        fp16 = bool(options.get("fp16", True))
        int8 = bool(options.get("int8", False))
        log: list[str] = []

        onnx_path = source
        if suffix in _TORCH_SUFFIXES:
            self.report(progress, 10, "先将 PyTorch 模型导出为 ONNX")
            onnx_dir = out_dir / "_onnx"
            onnx_result = OnnxExporter().export(
                source,
                onnx_dir,
                {
                    "imgsz": imgsz,
                    "batch": batch,
                    "opset": options.get("opset"),
                    "simplify": bool(options.get("simplify", True)),
                    "dynamic": False,
                    "nms": False,
                    "half": False,
                },
                progress=None,
                cancel=cancel,
            )
            onnx_path = onnx_result.path

        self.check_cancel(cancel)
        engine = unique_path(out_dir, f"{output_stem(source, options)}.engine")
        input_name = str(options.get("input_name") or _input_name(onnx_path))
        min_shapes = options.get("min_shapes") or _shape(1, imgsz, input_name)
        opt_shapes = options.get("opt_shapes") or _shape(batch, imgsz, input_name)
        max_shapes = options.get("max_shapes") or _shape(max_batch, imgsz, input_name)

        command = [
            trtexec,
            f"--onnx={onnx_path}",
            f"--saveEngine={engine}",
            f"--minShapes={min_shapes}",
            f"--optShapes={opt_shapes}",
            f"--maxShapes={max_shapes}",
        ]
        if int8:
            command.append("--int8")
        elif fp16:
            command.append("--fp16")

        self.report(progress, 30, "trtexec 构建 TensorRT engine")
        run_command(command, cancel=cancel, log=log)
        self.check_cancel(cancel)
        self._validate_engine(engine)
        self.report(progress, 95, "TensorRT engine 构建完成")
        return ExportResult(
            format=self.format,
            path=engine,
            meta={
                "imgsz": imgsz,
                "batch": batch,
                "fp16": fp16 and not int8,
                "int8": int8,
                "inputName": input_name,
                "shapes": {"min": min_shapes, "opt": opt_shapes, "max": max_shapes},
                "onnx": str(onnx_path),
                "log": log,
            },
        )

    @staticmethod
    def _validate_engine(engine: Path) -> None:
        if not engine.exists() or engine.stat().st_size == 0:
            raise ExportError("trtexec 未生成有效的 .engine 文件，请检查日志")
        header = engine.read_bytes()[:4]
        if len(header) < 4:
            raise ExportError("生成的 .engine 文件不完整")


register(TensorRTExporter())
