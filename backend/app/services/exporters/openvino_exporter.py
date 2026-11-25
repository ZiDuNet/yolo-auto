"""OpenVINO exporter: ultralytics direct export first, Model Optimizer fallback."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from .base import (
    BaseExporter,
    CancelCallback,
    ExportError,
    ExportResult,
    ProgressCallback,
    list_files,
    output_stem,
    register,
    require_module,
    run_command,
    stage_source,
    unique_path,
    zip_directory,
)
from .onnx_exporter import OnnxExporter

_TORCH_SUFFIXES = (".pt", ".pth")


def _find_mo() -> list[str] | None:
    executable = shutil.which("mo")
    if executable:
        return [executable]
    try:
        import openvino.tools.mo  # noqa: F401
    except ImportError:
        return None
    return [sys.executable, "-m", "openvino.tools.mo"]


class OpenVINOExporter(BaseExporter):
    format = "openvino"
    title = "OpenVINO"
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
            raise ExportError(f"OpenVINO 导出不支持 {suffix or '无扩展名'}，仅支持 .pt/.pth/.onnx")

        out_dir.mkdir(parents=True, exist_ok=True)
        imgsz = int(options.get("imgsz") or 640)
        batch = int(options.get("batch") or 1)
        fp16 = bool(options.get("fp16", True))
        int8 = bool(options.get("int8", False))
        log: list[str] = []
        notes: list[str] = []
        stem = output_stem(source, options)
        model_dir = out_dir / f"{stem}_openvino_model"

        converted = False
        if suffix in _TORCH_SUFFIXES:
            try:
                self.report(progress, 10, "尝试 ultralytics 直导 OpenVINO")
                self._export_ultralytics(
                    source, model_dir, imgsz=imgsz, batch=batch, fp16=fp16, int8=int8
                )
                converted = True
                notes.append("ultralytics 直导 OpenVINO 成功")
            except ExportError:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to Model Optimizer
                log.append(f"ultralytics OpenVINO 直导失败: {exc}")
                notes.append("ultralytics 直导失败，回退 Model Optimizer")
        self.check_cancel(cancel)

        if not converted:
            onnx_path = source
            if suffix in _TORCH_SUFFIXES:
                self.report(progress, 20, "先导出 ONNX 供 Model Optimizer 使用")
                work_dir = out_dir / "_onnx"
                onnx_result = OnnxExporter().export(
                    source,
                    work_dir,
                    {
                        "imgsz": imgsz,
                        "batch": batch,
                        "simplify": bool(options.get("simplify", True)),
                        "dynamic": False,
                        "nms": False,
                    },
                    progress=None,
                    cancel=cancel,
                )
                onnx_path = onnx_result.path

            self.report(progress, 45, "运行 Model Optimizer (mo)")
            self._run_mo(
                onnx_path,
                model_dir,
                imgsz=imgsz,
                batch=batch,
                fp16=fp16,
                int8=int8,
                cancel=cancel,
                log=log,
            )

        self.check_cancel(cancel)
        if not model_dir.exists() or not any(model_dir.rglob("*")):
            raise ExportError(f"OpenVINO 导出未生成文件: {model_dir}")

        self.report(progress, 85, "打包 OpenVINO 模型")
        archive = unique_path(out_dir, f"{stem}_openvino.zip")
        zip_directory(model_dir, archive)
        files = list_files(model_dir)
        self.report(progress, 95, "OpenVINO 模型已打包")
        return ExportResult(
            format=self.format,
            path=archive,
            meta={
                "directory": str(model_dir),
                "files": files,
                "imgsz": imgsz,
                "batch": batch,
                "fp16": fp16,
                "int8": int8,
                "notes": notes,
                "log": log,
            },
        )

    def _export_ultralytics(
        self,
        source: Path,
        model_dir: Path,
        *,
        imgsz: int,
        batch: int,
        fp16: bool,
        int8: bool,
    ) -> None:
        ultralytics = require_module("ultralytics", "ultralytics", "ultralytics")
        work_source = stage_source(source, model_dir.parent / "_ov_work")
        model = ultralytics.YOLO(str(work_source))
        options: dict[str, Any] = {
            "format": "openvino",
            "imgsz": imgsz,
            "batch": batch,
            "half": fp16,
            "int8": int8,
        }
        exported = model.export(**options)
        exported_path = self._first_path(exported)
        if exported_path is None or not exported_path.exists():
            raise ExportError("ultralytics 未返回 OpenVINO 导出路径")
        exported_dir = exported_path if exported_path.is_dir() else exported_path.parent
        if exported_path.is_file() and exported_path.suffix == ".xml":
            exported_dir = exported_path.parent
        model_dir.mkdir(parents=True, exist_ok=True)
        for item in exported_dir.iterdir():
            destination = model_dir / item.name
            if item.is_dir():
                shutil.copytree(item, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(item, destination)

    def _run_mo(
        self,
        onnx_path: Path,
        model_dir: Path,
        *,
        imgsz: int,
        batch: int,
        fp16: bool,
        int8: bool,
        cancel: CancelCallback | None,
        log: list[str],
    ) -> None:
        mo = _find_mo()
        if mo is None:
            raise ExportError("未安装 OpenVINO Model Optimizer，请 pip install openvino-dev")
        model_dir.mkdir(parents=True, exist_ok=True)
        compress = fp16 and not int8
        if int8:
            log.append("提示: mo 不直接量化 int8，请使用 POT/NNCF 生成校准模型")
        command = [
            *mo,
            "--input_model",
            str(onnx_path),
            "--output_dir",
            str(model_dir),
            "--input_shape",
            f"[{batch},3,{imgsz},{imgsz}]",
            f"--compress_to_fp16={str(compress)}",
        ]
        run_command(command, cancel=cancel, log=log)
        if not any(model_dir.rglob("*.xml")):
            raise ExportError("mo 未生成 .xml 模型文件，请检查日志")

    @staticmethod
    def _first_path(exported: Any) -> Path | None:
        if isinstance(exported, (list, tuple)):
            for item in exported:
                if item:
                    return Path(item)
            return None
        return Path(exported) if exported else None


register(OpenVINOExporter())
