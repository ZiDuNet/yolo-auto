"""D-FINE training backend.

Platform detections are exported into a self-contained D-FINE bundle:

- ``dataset/images/{train,val}`` + ``dataset/annotations/{train,val}.json`` (COCO)
- ``configs/dfine_<variant>.yml``
- ``scripts/`` with train / static ONNX export / OpenVINO / TensorRT commands
- ``README.md`` with install hints and board-side steps

If a D-FINE checkout (or the ``dfine`` package) is available *and*
``DFINE_TRAIN_COMMAND`` is set, the command is executed and the best checkpoint
is registered. Otherwise the bundle itself is the deliverable — we never crash
just because the optional dependency is missing.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import uuid as uuid_lib
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ...core.config import settings
from .. import artifacts as artifact_service
from ..yolo_format import _get_filtered_boxes
from . import register
from .base import TrainContext, TrainerBackend

_INSTALL_HINT = (
    "D-FINE 依赖未安装。请克隆 https://github.com/Peterande/D-FINE ，"
    "在仓库内 pip install -r requirements.txt，并设置 DFINE_REPO 指向该目录；"
    "如需平台内直接训练，再设置 DFINE_TRAIN_COMMAND（支持 {config} {output} {epochs} "
    "{imgsz} {batch} {repo} 占位符）。"
)


def _as_uuid(value: str | uuid_lib.UUID) -> uuid_lib.UUID:
    return value if isinstance(value, uuid_lib.UUID) else uuid_lib.UUID(str(value))


def _load_detections(detection_ids: list[str], db: Any) -> list[Any]:
    from ...models.detection import Detection

    detections = []
    for det_id in detection_ids:
        try:
            det_uuid = _as_uuid(det_id)
        except (ValueError, TypeError):
            continue
        det = db.query(Detection).filter(Detection.id == det_uuid).first()
        if not det or det.status != "completed":
            continue
        if not Path(det.image_path).exists():
            continue
        detections.append(det)
    return detections


def _split_sizes(count: int, train_ratio: float, val_ratio: float) -> tuple[int, int, bool]:
    has_test = max(0.0, 1.0 - train_ratio - val_ratio) > 0
    train_end = max(1, int(count * train_ratio))
    val_end = max(train_end + 1, int(count * (train_ratio + val_ratio))) if has_test else count
    if val_end == train_end and count > 1:
        train_end = max(1, train_end - 1)
    if val_end == count and count > 1:
        train_end = max(1, count - 1)
        if not has_test:
            val_end = count
    return train_end, val_end, has_test


def build_coco_dataset(
    detections: list[Any],
    bundle_dir: Path,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, Any]:
    """Copy images and write COCO annotations for train/val splits."""
    rng = random.Random(42)
    ordered = list(detections)
    rng.shuffle(ordered)

    class_names = sorted(
        {
            box["class_name"]
            for det in ordered
            for box in _get_filtered_boxes(det)
            if box.get("class_name")
        }
    )
    class_map = {name: index for index, name in enumerate(class_names)}

    train_end, val_end, _ = _split_sizes(len(ordered), train_ratio, val_ratio)
    splits = {"train": ordered[:train_end], "val": ordered[train_end:val_end]}
    counts: dict[str, int] = {}
    total_boxes = 0

    for split, dets in splits.items():
        images_dir = bundle_dir / "dataset" / "images" / split
        ann_dir = bundle_dir / "dataset" / "annotations"
        images_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)

        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = 1
        for image_id, det in enumerate(dets, start=1):
            src = Path(det.image_path)
            name = f"{det.id}{src.suffix or '.jpg'}"
            shutil.copy2(src, images_dir / name)
            images.append(
                {
                    "id": image_id,
                    "file_name": name,
                    "width": int(det.image_width or 0),
                    "height": int(det.image_height or 0),
                }
            )
            for box in _get_filtered_boxes(det):
                class_name = box.get("class_name")
                if class_name not in class_map:
                    continue
                x1, y1 = float(box["x1"]), float(box["y1"])
                x2, y2 = float(box["x2"]), float(box["y2"])
                width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if width <= 0 or height <= 0:
                    continue
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": class_map[class_name] + 1,
                        "bbox": [x1, y1, width, height],
                        "area": width * height,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        payload = {
            "info": {
                "description": "ChaoXi Foundry export",
                "date_created": datetime.now(UTC).isoformat(),
            },
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": index + 1, "name": name, "supercategory": "none"}
                for name, index in class_map.items()
            ],
        }
        (ann_dir / f"{split}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        counts[split] = len(images)
        total_boxes += len(annotations)

    (bundle_dir / "dataset" / "classes.txt").write_text(
        "\n".join(class_names) + ("\n" if class_names else ""),
        encoding="utf-8",
    )
    return {
        "classMap": class_map,
        "classNames": class_names,
        "counts": counts,
        "total": sum(counts.values()),
        "boxes": total_boxes,
    }


def _config_yaml(
    *,
    class_count: int,
    epochs: int,
    batch: int,
    imgsz: int,
    model_variant: str,
) -> str:
    return f"""# D-FINE config generated by ChaoXi Foundry
task: detection
seed: 42
num_classes: {class_count}
remap_mscoco_category: False
dfine_model: {model_variant}

train_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: dataset/images/train
    ann_file: dataset/annotations/train.json
    return_masks: False
    transforms:
      type: Compose
      ops: ~
  shuffle: True
  num_workers: 4
  drop_last: True
  total_batch_size: {batch}
  collate_fn:
    type: BatchImageCollateFunction

val_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: dataset/images/val
    ann_file: dataset/annotations/val.json
    return_masks: False
    transforms:
      type: Compose
      ops: ~
  shuffle: False
  num_workers: 4
  drop_last: False

optimizer:
  type: AdamW
  lr: 0.0004
  params:
    - params: '^(?=.*backbone)(?!.*norm|bn).*$'
      lr: 0.0004
    - params: '^(?=.*(?:norm|bn)).*$'
      lr: 0.0

epoches: {epochs}
epochs: {epochs}
batch_size: {batch}
eval_spatial_size: [{imgsz}, {imgsz}]
output_dir: output
"""


_STATIC_ONNX_SCRIPT = '''"""Export a trained D-FINE checkpoint to a static-shape ONNX model.

Run inside the D-FINE repository (needs torch + the repo on PYTHONPATH):
    python export_static_onnx.py --config configs/dfine_config.yml \\
        --weights output/best_stg2.pth --imgsz 640 --batch 1 --output model.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def load_model(config: str, weights: str):
    # D-FINE repos expose YAMLConfig; adapt the import if your checkout differs.
    from dfine.core import YAMLConfig

    cfg = YAMLConfig(config)
    model = cfg.model
    state = torch.load(weights, map_location="cpu")
    state = state.get("model", state) if isinstance(state, dict) else state
    model.load_state_dict(state, strict=False)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--output", default="model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model = load_model(args.config, args.weights)
    dummy = torch.randn(args.batch, 3, args.imgsz, args.imgsz)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        opset_version=args.opset,
        input_names=["images"],
        output_names=["logits", "boxes"],
        dynamic_axes=None,
        do_constant_folding=True,
    )
    print(f"static ONNX written: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
'''


def _train_script(config_abs: str, repo: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
REPO="${{DFINE_REPO:-{repo}}}"
cd "$REPO"
python tools/train.py -c "{config_abs}" --output-dir "$(pwd)/output"
"""


def _export_script(config_abs: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
WEIGHTS="${{1:-output/best_stg2.pth}}"
python "$SCRIPT_DIR/../export_static_onnx.py" --config "{config_abs}" --weights "$WEIGHTS" \\
  --imgsz 640 --batch 1 --output model_static.onnx
# OpenVINO
mo --input_model model_static.onnx --output_dir openvino_model
# TensorRT (x86 with GPU)
trtexec --onnx=model_static.onnx --saveEngine=model_static.engine --fp16
"""


def _readme(installed: bool, counts: dict[str, int], class_count: int, platform: str) -> str:
    status = "D-FINE 依赖：已检测到" if installed else f"D-FINE 依赖：未检测到。{_INSTALL_HINT}"
    return f"""# D-FINE 训练交付包

{status}

## 内容

| 路径 | 说明 |
|---|---|
| `dataset/images/{{train,val}}` | 导出图片 |
| `dataset/annotations/{{train,val}}.json` | COCO 标注（{class_count} 类） |
| `dataset/classes.txt` | 类别顺序（与 COCO category_id-1 对应） |
| `configs/dfine_config.yml` | 训练配置 |
| `scripts/train.sh` | 在 D-FINE 仓库内训练 |
| `scripts/export_onnx.sh` | 静态 ONNX → OpenVINO → TensorRT |
| `export_static_onnx.py` | 动态 checkpoint 导出为固定 {platform} 输入 |

数据划分：{counts.get("train", 0)} train / {counts.get("val", 0)} val，共 {class_count} 类。

## 使用

```bash
git clone https://github.com/Peterande/D-FINE
cd D-FINE && pip install -r requirements.txt
export DFINE_REPO=$PWD
cd <本交付包目录>
bash scripts/train.sh
bash scripts/export_onnx.sh
```

平台内直接训练：设置 `DFINE_TRAIN_COMMAND`，例如

```bash
DFINE_TRAIN_COMMAND='cd {platform} && python tools/train.py -c {{config}} --output-dir {{output}}'
```
"""


def _zip_bundle(bundle_dir: Path) -> bytes:
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(bundle_dir).as_posix())
    return buffer.getvalue()


def dfine_available() -> bool:
    if importlib.util.find_spec("dfine") is not None:
        return True
    repo = os.environ.get("DFINE_REPO", "").strip()
    return bool(repo) and Path(repo).is_dir()


def _find_weights(run_dir: Path) -> Path | None:
    candidates = [
        path
        for path in run_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".pth", ".pt"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda path: ("best" not in path.name, -path.stat().st_mtime))
    return candidates[0]


def run_dfine_training(
    *,
    job_id: str,
    detection_ids: list[str],
    db: Any,
    epochs: int,
    imgsz: int,
    batch: int,
    train_ratio: float,
    val_ratio: float,
    options: dict[str, Any] | None = None,
) -> str:
    from ...models.train import TrainingJob
    from ..trainer import sync_unified_job

    options = dict(options or {})
    job = db.query(TrainingJob).filter(TrainingJob.id == _as_uuid(job_id)).first()
    work_dir = settings.project_root / "training_runs" / job_id
    bundle_dir = work_dir / "dfine_bundle"
    models_dir = settings.project_root / "trained_models"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    detections = _load_detections(detection_ids, db)
    if not detections:
        raise ValueError("No valid training samples found")

    summary = build_coco_dataset(detections, bundle_dir, train_ratio, val_ratio)
    if not summary["classNames"]:
        raise ValueError("No classes found in training data")
    if summary["total"] == 0:
        raise ValueError("No valid training samples found")

    model_variant = str(options.get("modelVariant") or "").strip()
    if not model_variant.lower().startswith("dfine"):
        model_variant = "dfine_s"
    config_path = bundle_dir / "configs" / "dfine_config.yml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        _config_yaml(
            class_count=len(summary["classNames"]),
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            model_variant=model_variant,
        ),
        encoding="utf-8",
    )

    scripts_dir = bundle_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    repo_hint = os.environ.get("DFINE_REPO", "D-FINE")
    train_sh = scripts_dir / "train.sh"
    train_sh.write_text(_train_script(str(config_path), repo_hint), encoding="utf-8")
    train_sh.chmod(0o755)
    export_sh = scripts_dir / "export_onnx.sh"
    export_sh.write_text(_export_script(str(config_path)), encoding="utf-8")
    export_sh.chmod(0o755)
    (bundle_dir / "export_static_onnx.py").write_text(_STATIC_ONNX_SCRIPT, encoding="utf-8")

    installed = dfine_available()
    (bundle_dir / "README.md").write_text(
        _readme(installed, summary["counts"], len(summary["classNames"]), "640"),
        encoding="utf-8",
    )

    log: list[str] = [
        f"导出 {summary['total']} 张图片 / {summary['boxes']} 个框 / "
        f"{len(summary['classNames'])} 类",
        _INSTALL_HINT if not installed else "已检测到 D-FINE 依赖",
    ]
    mode = "bundle"
    trained_weights: Path | None = None
    onnx_exported: Path | None = None
    command = os.environ.get("DFINE_TRAIN_COMMAND", "").strip()
    if command and installed:
        rendered = command.format(
            config=config_path,
            output=bundle_dir / "output",
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            repo=repo_hint,
        )
        log.append(f"执行: {rendered}")
        completed = subprocess.run(
            rendered,
            shell=True,
            capture_output=True,
            text=True,
            cwd=str(bundle_dir),
            check=False,
        )
        (bundle_dir / "dfine_train.log").write_text(
            (completed.stdout or "") + "\n" + (completed.stderr or ""),
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "D-FINE 训练失败（exit "
                f"{completed.returncode}）：{(completed.stderr or completed.stdout)[-800:]}"
            )
        trained_weights = _find_weights(bundle_dir / "output")
        if trained_weights is not None:
            target = models_dir / f"{job_id}{trained_weights.suffix.lower()}"
            shutil.copy2(trained_weights, target)
            trained_weights = target
            mode = "trained"
            log.append(f"训练权重: {target}")
            export_command = os.environ.get("DFINE_EXPORT_COMMAND", "").strip()
            onnx_target = models_dir / f"{job_id}.onnx"
            if export_command:
                rendered = export_command.format(
                    weights=target,
                    config=config_path,
                    output=onnx_target,
                )
                exported = subprocess.run(
                    rendered,
                    shell=True,
                    capture_output=True,
                    text=True,
                    cwd=str(bundle_dir),
                    check=False,
                )
                if exported.returncode == 0 and onnx_target.is_file():
                    onnx_exported = onnx_target
                    log.append(f"静态 ONNX: {onnx_target}")
                else:
                    log.append(
                        "静态 ONNX 导出失败，请使用 scripts/export_onnx.sh："
                        f"{(exported.stderr or exported.stdout)[-300:]}"
                    )
            else:
                log.append("未设置 DFINE_EXPORT_COMMAND，导出脚本已写入交付包")
    elif command:
        log.append("未检测到 D-FINE 依赖，跳过自动训练，仅产出交付包")

    archive = models_dir / f"{job_id}_dfine_bundle.zip"
    archive.write_bytes(_zip_bundle(bundle_dir))

    artifact_id: str | None = None
    unified_id = (job.options or {}).get("jobId") if job else None
    if unified_id:
        try:
            artifact = artifact_service.save_bytes(
                db,
                kind="model",
                name=f"dfine_bundle_{job_id}.zip",
                data=archive.read_bytes(),
                fmt="zip",
                job_id=_as_uuid(unified_id),
                project_id=job.project_id if job else None,
                meta={
                    "framework": "dfine",
                    "mode": mode,
                    "classes": summary["classNames"],
                    "counts": summary["counts"],
                    "log": log,
                },
            )
            artifact_id = str(artifact.id)
            log.append(f"产物: {artifact.name}")
        except Exception:  # noqa: BLE001 - artifact registration is best effort
            log.append("产物登记失败，交付包仍在 trained_models 目录")

    metrics = {
        "framework": "dfine",
        "mode": mode,
        "num_samples": summary["total"],
        "num_boxes": summary["boxes"],
        "num_classes": len(summary["classNames"]),
        "class_map": {index: name for name, index in summary["classMap"].items()},
        "epochs": epochs,
    }
    model_path = str(trained_weights or archive)
    if job:
        job.status = "completed"
        job.metrics = metrics
        job.class_map = summary["classMap"]
        job.options = {**options, "framework": "dfine", "mode": mode, "log": log}
        job.model_path = model_path
        job.completed_at = datetime.now(UTC)
        db.commit()
        with contextlib.suppress(Exception):
            sync_unified_job(
                db,
                job,
                status="succeeded",
                progress=100.0,
                message="D-FINE 交付包已生成" if mode == "bundle" else "D-FINE 训练完成",
                stage="completed",
                result={
                    "trainingJobId": job_id,
                    "framework": "dfine",
                    "mode": mode,
                    "modelPath": model_path,
                    "onnxPath": str(onnx_exported) if onnx_exported else None,
                    "artifactId": artifact_id,
                    "metrics": metrics,
                },
            )
    return model_path


class DFineTrainer(TrainerBackend):
    name = "dfine"
    label = "D-FINE"
    supports_resume = False

    def prepare_dataset(self, ctx: TrainContext) -> dict[str, Any]:
        return {"bundle": str(ctx.work_dir / "dfine_bundle")}

    def train(self, ctx: TrainContext) -> str:
        return run_dfine_training(
            job_id=ctx.job_id,
            detection_ids=ctx.detection_ids,
            db=ctx.options.get("_db"),
            epochs=ctx.epochs,
            imgsz=ctx.imgsz,
            batch=ctx.batch,
            train_ratio=ctx.train_ratio,
            val_ratio=ctx.val_ratio,
            options=ctx.options,
        )


register(DFineTrainer())
