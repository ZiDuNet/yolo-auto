"""RKNN two-stage export.

This exporter only performs the x86-side step: produce a deployment ONNX that
follows the usual RKNN adaptation rules (opset 19, simplified, fixed batch,
ideally 1x3x640x640). Board-side conversion requires ``rknn-toolkit2`` on the
target machine, so this stage emits scripts and a README instead of pretending
the ``.rknn`` file exists.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

from .base import (
    BaseExporter,
    CancelCallback,
    ExportError,
    ExportResult,
    ProgressCallback,
    copy_tree,
    list_files,
    output_stem,
    register,
    stage_source,
    unique_path,
    zip_directory,
)
from .onnx_exporter import OnnxExporter, _set_static_batch, load_onnx

_IMAGE_SIZE = 640

_BOARD_SCRIPT = '''"""Convert a deployment ONNX model to RKNN on the board / x86 host.

Usage:
    python convert_rknn.py --onnx model.onnx --platform rk3588 --output model.rknn

Requires rknn-toolkit2 matching the board runtime (see README.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rknn.api import RKNN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default="model.onnx")
    parser.add_argument("--platform", default="rk3588")
    parser.add_argument("--output", default="model.rknn")
    parser.add_argument("--dataset", default="", help="int8 calibration dataset.txt")
    args = parser.parse_args()

    rknn = RKNN(verbose=True)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=args.platform,
        quantized_dtype="w8a8",
    )
    if rknn.load_onnx(model=args.onnx) != 0:
        raise SystemExit("load_onnx failed")
    if rknn.build(do_quantization=bool(args.dataset), dataset=args.dataset or None) != 0:
        raise SystemExit("build failed")
    if rknn.export_rknn(str(Path(args.output))) != 0:
        raise SystemExit("export_rknn failed")
    rknn.release()


if __name__ == "__main__":
    main()
'''

_README = """# RKNN 导出说明（第一步：x86 端 ONNX）

本包由潮汐·铸模（ChaoXi Foundry）生成，只包含**板端转换所需的 ONNX 与脚本**，不包含
`.rknn` 文件。真正的 RKNN 转换必须在安装了 `rknn-toolkit2` 的环境中执行。

## 适配参数（已应用到 model.onnx）

- opset: 19
- 已简化（onnxslim / onnxsim，取决于生成环境）
- 平台导出的 PyTorch 模型使用 `nms=False`，不含 NMS / end2end 节点
- 输入 batch 固定为 1；空间尺寸尽量保持 640x640
- 预处理: letterbox，RGB，uint8 NHWC 输入，mean=0，std=255

## 板端 / x86 转换

1. 安装与板卡 runtime 匹配的 `rknn-toolkit2`（RK3588 常用 2.x 系列）。
2. 执行：

   ```bash
   python convert_rknn.py --onnx model.onnx --platform rk3588 --output model.rknn
   ```

3. 如需 int8 量化，先准备 100–200 张图片的 `dataset.txt`（每行一个绝对路径），
   再执行：

   ```bash
   python convert_rknn.py --onnx model.onnx --platform rk3588 --output model.rknn \\
       --dataset dataset.txt
   ```

4. 在板上用 `rknn-toolkit-lite2` 加载 `model.rknn`，输入按
   `rknn_params.json` 中的 `inputShape`、RGB、letterbox 预处理，输出为 YOLO
   检测头原始结果，后处理（置信度过滤 + NMS）在 CPU 端完成。

## 注意

- 不要对 RKNN 使用 `half=True` 的 ONNX；板端精度由 `rknn.config` 控制。
- PyTorch 模型使用 `nms=False` 导出，不含 end2end 节点；外部 ONNX 若检测到
  NMS/end2end 节点，会在导出日志中提示，请用标准检测头重新导出。
"""


class RknnExporter(BaseExporter):
    format = "rknn"
    title = "RKNN"
    extensions = (".pt", ".pth", ".onnx")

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
            raise ExportError(f"RKNN 导出不支持 {suffix or '无扩展名'}，仅支持 .pt/.pth/.onnx")

        out_dir.mkdir(parents=True, exist_ok=True)
        log: list[str] = []
        stem = output_stem(source, options)
        package_dir = out_dir / f"{stem}_rknn"
        package_dir.mkdir(parents=True, exist_ok=True)
        deployment = package_dir / "model.onnx"
        opset = int(options.get("opset") or 19)
        batch = 1
        simplify = bool(options.get("simplify", True))

        if suffix == ".onnx":
            self.report(progress, 15, "适配现有 ONNX（固定 640 / opset 19）")
            self.check_cancel(cancel)
            shutil.copy2(source, deployment)
            adapted = self._adapt_onnx(
                deployment, opset=opset, batch=batch, simplify=simplify, log=log, cancel=cancel
            )
        else:
            self.report(progress, 10, "导出 RKNN 适配 ONNX")
            onnx_result = OnnxExporter().export(
                source,
                package_dir,
                {
                    "imgsz": _IMAGE_SIZE,
                    "batch": batch,
                    "opset": opset,
                    "simplify": False,
                    "dynamic": False,
                    "nms": None,
                },
                progress=None,
                cancel=cancel,
            )
            if onnx_result.path != deployment:
                shutil.move(str(onnx_result.path), deployment)
            adapted = self._adapt_onnx(
                deployment, opset=opset, batch=batch, simplify=simplify, log=log, cancel=cancel
            )

        self.check_cancel(cancel)
        self.report(progress, 65, "尝试 ultralytics RKNN 直导（若已安装 rknn-toolkit2）")
        rknn_output = self._try_ultralytics_rknn(source, package_dir, options, log)

        params = {
            "stage": "x86-onnx",
            "inputShape": adapted["inputShape"],
            "opset": opset,
            "simplify": simplify,
            "nms": False,
            "end2end": adapted["end2end"],
            "mean": [0, 0, 0],
            "std": [255, 255, 255],
            "layout": "NCHW",
            "preprocess": "letterbox",
            "targetPlatforms": ["rk3588", "rk3576", "rk3568", "rk3566"],
            "boardConversion": "rknn-toolkit2",
        }
        (package_dir / "rknn_params.json").write_text(
            json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (package_dir / "convert_rknn.py").write_text(_BOARD_SCRIPT, encoding="utf-8")
        (package_dir / "README.md").write_text(_README, encoding="utf-8")

        if rknn_output:
            rknn_dir = package_dir / "rknn_direct"
            copy_tree(rknn_output, rknn_dir)

        log.append("板端转换未执行：请在板端安装 rknn-toolkit2 后运行 convert_rknn.py")
        self.report(progress, 85, "打包 RKNN 交付包")
        archive = unique_path(out_dir, f"{stem}_rknn.zip")
        zip_directory(package_dir, archive)
        files = list_files(package_dir)
        self.report(progress, 95, "RKNN 交付包已生成（板端转换未执行）")
        return ExportResult(
            format=self.format,
            path=archive,
            meta={
                "stage": "x86-onnx",
                "boardReady": False,
                "rknnGenerated": rknn_output is not None,
                "onnx": "model.onnx",
                "files": files,
                "params": params,
                "warnings": adapted["warnings"],
                "log": log,
            },
        )

    @staticmethod
    def _adapt_onnx(
        path: Path,
        *,
        opset: int,
        batch: int,
        simplify: bool,
        log: list[str],
        cancel: CancelCallback | None,
    ) -> dict[str, Any]:
        onnx, model = load_onnx(path)
        _set_static_batch(model, batch)
        shape: list[int | str] = [1, 3, _IMAGE_SIZE, _IMAGE_SIZE]
        if model.graph.input:
            dims = model.graph.input[0].type.tensor_type.shape.dim
            shape = [
                int(dim.dim_value) if dim.HasField("dim_value") else (dim.dim_param or 0)
                for dim in dims
            ]
        warnings: list[str] = []
        if len(shape) >= 4 and (shape[-2] != _IMAGE_SIZE or shape[-1] != _IMAGE_SIZE):
            warnings.append(f"输入空间尺寸为 {shape[-2]}x{shape[-1]}，未强制改为 640x640")
        operators = {node.op_type for node in model.graph.node}
        end2end = bool(operators & {"NonMaxSuppression", "EfficientNMS_TRT"})
        for output in model.graph.output:
            dims = output.type.tensor_type.shape.dim
            values = [dim.dim_value if dim.HasField("dim_value") else None for dim in dims]
            if len(values) == 3 and values[-1] == 6 and isinstance(values[-2], int):
                end2end = True
        if end2end:
            warnings.append(
                "检测到 NMS/end2end 输出（如 1x300x6），未自动改写计算图；"
                "建议使用非 end2end 模型导出"
            )
        current = {item.domain or "ai.onnx": int(item.version) for item in model.opset_import}
        if current.get("ai.onnx") != opset:
            from onnx import version_converter

            try:
                model = version_converter.convert_version(model, opset)
                log.append(f"opset 转换为 {opset}")
            except Exception as exc:  # noqa: BLE001
                raise ExportError(f"RKNN 适配 opset {opset} 失败: {exc}") from exc
        if simplify:
            try:
                from onnxsim import simplify as onnx_simplify
            except ImportError:
                onnx_simplify = None
            if onnx_simplify is not None:
                try:
                    model, ok = onnx_simplify(model)
                except Exception as exc:  # noqa: BLE001
                    raise ExportError(f"RKNN 适配 onnxsim 简化失败: {exc}") from exc
                if not ok:
                    raise ExportError("RKNN 适配 onnxsim 简化校验失败")
                log.append("已使用 onnxsim 简化")
            else:
                try:
                    import onnxslim
                except ImportError:
                    onnxslim = None
                if onnxslim is not None:
                    try:
                        slimmed = onnxslim.slim(model)
                    except Exception as exc:  # noqa: BLE001
                        raise ExportError(f"RKNN 适配 onnxslim 简化失败: {exc}") from exc
                    if slimmed is not None:
                        model = slimmed
                    log.append("已使用 onnxslim 简化")
                else:
                    raise ExportError("未安装 onnxslim 或 onnxsim，请 pip install onnxslim")
        BaseExporter.check_cancel(cancel)
        onnx.save(model, str(path))
        for warning in warnings:
            log.append(f"警告: {warning}")
        return {"inputShape": shape, "end2end": end2end, "warnings": warnings}

    @staticmethod
    def _try_ultralytics_rknn(
        source: Path,
        package_dir: Path,
        options: dict[str, Any],
        log: list[str],
    ) -> Path | None:
        if importlib.util.find_spec("rknn") is None:
            log.append("未安装 rknn-toolkit2，跳过 x86 端 RKNN 直导；请按 README 在板端转换")
            return None
        if source.suffix.lower() == ".onnx":
            log.append("输入为 ONNX，跳过 ultralytics RKNN 直导，使用 convert_rknn.py")
            return None
        work_source = stage_source(source, package_dir / "_rknn_work")
        try:
            from ultralytics import YOLO

            model = YOLO(str(work_source))
            exported = model.export(
                format="rknn",
                imgsz=_IMAGE_SIZE,
                batch=1,
                int8=bool(options.get("int8", False)),
            )
        except Exception as exc:  # noqa: BLE001 - direct export is best effort
            log.append(f"ultralytics RKNN 直导失败: {exc}")
            work_source.unlink(missing_ok=True)
            return None
        work_source.unlink(missing_ok=True)
        first = exported[0] if isinstance(exported, (list, tuple)) and exported else exported
        path = Path(first) if isinstance(first, str) else None
        if path is None or not path.exists():
            log.append("ultralytics RKNN 直导未返回文件")
            return None
        log.append(f"ultralytics 已生成 RKNN 目录: {path}")
        return path.parent if path.is_file() else path


register(RknnExporter())
