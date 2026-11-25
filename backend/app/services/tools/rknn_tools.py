"""RKNN validation tool: dependency probe, smoke test and board script.

The x86 side can only *prepare* an RKNN model. Real inference needs
``rknn-toolkit-lite2`` on the target board, so this tool always emits a
portable ``validate_rknn.py`` plus a report describing what was and was not
verified on this host.
"""

from __future__ import annotations

import importlib.metadata as metadata
import importlib.util
import io
import json
import platform
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ...models.job import Job
from .base import artifact_path, check_cancel, progress, require_artifact, save_file
from .registry import tool

_PLATFORMS = ["rk3588", "rk3576", "rk3568", "rk3566", "rk3562", "rv1106", "rv1103"]
_DOWNLOAD_URL = "/api/v1/artifacts/{artifact_id}/download"

_BOARD_SCRIPT = '''"""Validate an .rknn model on an RK board (rknn-toolkit-lite2).

Usage:
    python validate_rknn.py --model model.rknn --imgsz __IMGSZ__ --platform __PLATFORM__
"""

from __future__ import annotations

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model.rknn")
    parser.add_argument("--imgsz", type=int, default=__IMGSZ__)
    parser.add_argument(
        "--layout",
        default="nhwc",
        choices=["nhwc", "nchw"],
        help="input layout used when the model was built",
    )
    args = parser.parse_args()

    from rknnlite.api import RKNNLite

    rknn = RKNNLite(verbose=True)
    ret = rknn.load_rknn(args.model)
    if ret != 0:
        raise SystemExit(f"load_rknn failed: {ret}")
    ret = rknn.init_runtime()
    if ret != 0:
        raise SystemExit(f"init_runtime failed: {ret}")

    shape = (
        (1, args.imgsz, args.imgsz, 3)
        if args.layout == "nhwc"
        else (1, 3, args.imgsz, args.imgsz)
    )
    data = np.random.randint(0, 255, shape, dtype=np.uint8)
    outputs = rknn.inference(inputs=[data])
    if not outputs:
        raise SystemExit("inference returned no outputs")
    for index, output in enumerate(outputs):
        array = np.asarray(output)
        print(
            f"output[{index}]: shape={array.shape} dtype={array.dtype} "
            f"min={array.min():.4f} max={array.max():.4f}"
        )
        if not np.isfinite(array).all():
            raise SystemExit(f"output[{index}] contains NaN/Inf")
    print("RKNN smoke test OK")
    rknn.release()


if __name__ == "__main__":
    main()
'''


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


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - broken metadata must not abort the probe
        return None


def probe_packages() -> dict[str, Any]:
    return {
        "rknnToolkit2": {
            "distribution": _version("rknn-toolkit2"),
            "module": importlib.util.find_spec("rknn") is not None,
        },
        "rknnToolkitLite2": {
            "distribution": _version("rknn-toolkit-lite2"),
            "module": importlib.util.find_spec("rknnlite") is not None,
        },
    }


def _board_script(imgsz: int, platform_name: str) -> str:
    return _BOARD_SCRIPT.replace("__IMGSZ__", str(imgsz)).replace("__PLATFORM__", platform_name)


def _readme(platform_name: str, imgsz: int, packages: dict[str, Any]) -> str:
    toolkit = packages["rknnToolkit2"]
    lite = packages["rknnToolkitLite2"]
    return f"""# RKNN 实机验证说明

目标平台：`{platform_name}`

## 本机检测结果

| 依赖 | 版本 | 模块可用 |
|---|---|---|
| rknn-toolkit2 | {toolkit["distribution"] or "未安装"} | {toolkit["module"]} |
| rknn-toolkit-lite2 | {lite["distribution"] or "未安装"} | {lite["module"]} |

## 板端验证

1. 在板端安装与固件匹配的 `rknn-toolkit-lite2`。
2. 把 `validate_rknn.py` 与 `.rknn` 模型拷到板端。
3. 运行：

```bash
python validate_rknn.py --model model.rknn --imgsz {imgsz} --platform {platform_name}
```

期望输入：`1x{imgsz}x{imgsz}x3`（NHWC, uint8；若模型按 NCHW 构建请加 `--layout nchw`）。
校验点：`load_rknn` / `init_runtime` 返回 0，输出张量 shape 非空、数值无 NaN/Inf。

## 在 x86 上转换 ONNX → RKNN

```bash
pip install rknn-toolkit2
python convert_rknn.py --onnx model.onnx --platform {platform_name} --output model.rknn
```
"""


def _run_lite_smoke(path: Path, imgsz: int) -> dict[str, Any]:
    """Run a real RKNNLite inference when the runtime is installed."""
    try:
        import numpy as np
        from rknnlite.api import RKNNLite

        runtime = RKNNLite(verbose=False)
        loaded = runtime.load_rknn(str(path))
        if loaded != 0:
            return {"status": "failed", "stage": "load_rknn", "returnCode": int(loaded)}
        initialized = runtime.init_runtime()
        if initialized != 0:
            return {
                "status": "failed",
                "stage": "init_runtime",
                "returnCode": int(initialized),
            }
        data = np.random.randint(0, 255, (1, imgsz, imgsz, 3), dtype=np.uint8)
        outputs = runtime.inference(inputs=[data])
        runtime.release()
        if not outputs:
            return {"status": "failed", "stage": "inference", "error": "no outputs"}
        shapes = [list(getattr(item, "shape", [])) for item in outputs]
        return {"status": "passed", "outputShapes": shapes}
    except Exception as exc:  # noqa: BLE001 - report instead of crashing the job
        return {"status": "failed", "error": str(exc)[:500]}


def _try_convert(path: Path, platform_name: str, output: Path, log: list[str]) -> dict[str, Any]:
    try:
        from rknn.api import RKNN
    except ImportError:
        log.append("未安装 rknn-toolkit2，跳过 ONNX → RKNN 转换")
        return {"status": "skipped", "reason": "rknn-toolkit2 missing"}
    try:
        rknn = RKNN(verbose=False)
        rknn.config(
            mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform=platform_name
        )
        if rknn.load_onnx(model=str(path)) != 0:
            return {"status": "failed", "stage": "load_onnx"}
        if rknn.build(do_quantization=False) != 0:
            return {"status": "failed", "stage": "build"}
        if rknn.export_rknn(str(output)) != 0:
            return {"status": "failed", "stage": "export_rknn"}
        rknn.release()
        log.append(f"已生成 RKNN 模型: {output.name}")
        return {"status": "passed", "path": output.name}
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "error": str(exc)[:500]}


@tool(
    "rknn_validate",
    title="RKNN 实机验证",
    description="检测 RKNN 工具链、对 .rknn 做加载推理自检，并生成板端验证脚本",
    category="deploy",
    icon="cpu",
    params=[
        _param(
            "source",
            "RKNN 或 ONNX 模型",
            "artifact",
            required=False,
            accept=".rknn,.onnx",
            description="留空则只做环境检测并生成脚本",
        ),
        _param(
            "platform",
            "目标平台",
            "select",
            default="rk3588",
            options=[{"value": item, "label": item} for item in _PLATFORMS],
        ),
        _param("imgsz", "输入尺寸", "number", default=640, min=32, max=4096, step=32),
        _param("convert", "ONNX 转 RKNN", "boolean", default=False),
    ],
)
def rknn_validate(db: Session, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    platform_name = str(params.get("platform") or "rk3588").strip().lower()
    if platform_name not in _PLATFORMS:
        raise ValueError(f"不支持的平台: {platform_name}")
    try:
        imgsz = int(params.get("imgsz") or 640)
    except (TypeError, ValueError) as exc:
        raise ValueError("输入尺寸必须是整数") from exc
    if imgsz < 32 or imgsz > 4096:
        raise ValueError("输入尺寸必须在 32–4096 之间")

    log: list[str] = []
    packages = probe_packages()
    progress(db, job, percent=15, stage="probe", message="检测 RKNN 工具链")
    check_cancel(db, job)

    source_value = params.get("source") or params.get("artifact_id")
    source_path: Path | None = None
    source_name = ""
    converted: Path | None = None
    smoke: dict[str, Any] = {"status": "skipped", "reason": "no .rknn model"}
    if source_value:
        source = require_artifact(db, source_value)
        source_path = artifact_path(source)
        source_name = source.name
        log.append(f"输入: {source.name}")
        if source_path.suffix.lower() == ".onnx" and _bool(params.get("convert"), False):
            progress(db, job, percent=40, stage="convert", message="转换 ONNX → RKNN")
            target_dir = source_path.parent
            converted = target_dir / f"{source_path.stem}_{platform_name}.rknn"
            conversion = _try_convert(source_path, platform_name, converted, log)
            if conversion["status"] != "passed":
                converted = None
        if converted is None and source_path.suffix.lower() == ".rknn":
            converted = source_path

    progress(db, job, percent=65, stage="smoke", message="运行 RKNN 自检")
    if converted is not None:
        lite = packages["rknnToolkitLite2"]
        if lite["module"]:
            smoke = _run_lite_smoke(converted, imgsz)
        else:
            smoke = {
                "status": "unavailable",
                "reason": "rknn-toolkit-lite2 not installed on this host",
            }
        log.append(f"自检: {smoke['status']}")

    report = {
        "generatedAt": datetime.now(UTC).isoformat(),
        "platform": platform_name,
        "host": {
            "machine": platform.machine(),
            "system": platform.system(),
            "python": platform.python_version(),
        },
        "packages": packages,
        "source": {"name": source_name, "kind": "rknn" if converted else "none"},
        "expectedInput": {
            "shape": [1, imgsz, imgsz, 3],
            "layout": "nhwc",
            "dtype": "uint8",
            "note": "NCHW 模型请用 validate_rknn.py --layout nchw",
        },
        "checks": {
            "toolkit2": packages["rknnToolkit2"]["module"],
            "lite2": packages["rknnToolkitLite2"]["module"],
            "smoke": smoke,
        },
        "status": smoke["status"] if converted else "script_only",
        "log": log,
    }

    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("validate_rknn.py", _board_script(imgsz, platform_name))
        archive.writestr("README.md", _readme(platform_name, imgsz, packages))
        archive.writestr("rknn_validation.json", json.dumps(report, ensure_ascii=False, indent=2))
        if converted is not None and converted.exists():
            archive.write(converted, converted.name)

    progress(db, job, percent=90, stage="artifact", message="保存验证包")
    artifact = save_file(
        db,
        job,
        kind="report",
        name=f"rknn_validation_{platform_name}.zip",
        data=bundle.getvalue(),
        fmt="zip",
        meta={"platform": platform_name, "status": report["status"], "smoke": smoke},
    )
    log.append(f"产物: {artifact.name}")
    progress(db, job, percent=100, stage="done", message="RKNN 验证包已生成")
    return {
        "artifacts": [
            {
                "id": str(artifact.id),
                "name": artifact.name,
                "format": artifact.format,
                "sizeBytes": artifact.size_bytes,
                "downloadUrl": _DOWNLOAD_URL.format(artifact_id=artifact.id),
            }
        ],
        "report": report,
        "log": log,
    }
