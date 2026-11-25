"""Exporter plugin interface and registry.

Every exporter turns one model file into another deployment format. Exporters
never touch the database: they receive a source path and an output directory and
return an :class:`ExportResult`. Artifact registration is the caller's job so the
same code works for platform-trained models and user uploads.

Optional heavy dependencies must be imported lazily. A missing dependency raises
:class:`ExportError` with an install hint instead of breaking the whole service.
"""

from __future__ import annotations

import importlib
import logging
import shutil
import subprocess
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], None]


class ExportError(RuntimeError):
    """Raised when an export cannot be completed."""


@dataclass
class ExportResult:
    format: str
    path: Path
    meta: dict[str, Any] = field(default_factory=dict)


class BaseExporter(ABC):
    """Base class for all model exporters."""

    format: ClassVar[str] = ""
    title: ClassVar[str] = ""
    extensions: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def export(
        self,
        source: Path,
        out_dir: Path,
        options: dict[str, Any],
        progress: ProgressCallback | None = None,
        cancel: CancelCallback | None = None,
    ) -> ExportResult:
        """Export *source* into *out_dir* and return the produced path."""

    def supports(self, source: Path) -> bool:
        return source.suffix.lower() in self.extensions

    @staticmethod
    def report(progress: ProgressCallback | None, percent: float, message: str) -> None:
        if progress is not None:
            progress(max(0.0, min(100.0, float(percent))), message)

    @staticmethod
    def check_cancel(cancel: CancelCallback | None) -> None:
        if cancel is not None:
            cancel()


_EXPORTERS: dict[str, BaseExporter] = {}

_ALIASES = {
    "trt": "tensorrt",
    "engine": "tensorrt",
    "ov": "openvino",
    "ir": "openvino",
    "rknn-toolkit2": "rknn",
}


def normalize_format(value: str) -> str:
    key = str(value or "").strip().lower()
    return _ALIASES.get(key, key)


def register(exporter: type[BaseExporter] | BaseExporter) -> BaseExporter:
    instance = exporter() if isinstance(exporter, type) else exporter
    if not instance.format:
        raise ValueError("exporter.format 不能为空")
    _EXPORTERS[normalize_format(instance.format)] = instance
    return instance


def get(name: str) -> BaseExporter | None:
    return _EXPORTERS.get(normalize_format(name))


def list_exporters() -> list[BaseExporter]:
    return [item for _, item in sorted(_EXPORTERS.items())]


# ``list`` is part of the documented registry API.
list = list_exporters  # noqa: A001 - intentional public alias


def require_module(module: str, label: str, package: str) -> Any:
    """Import an optional dependency or raise a user-facing ExportError."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ExportError(f"未安装 {label}，请 pip install {package}") from exc


def unique_path(directory: Path, filename: str) -> Path:
    """Return a non-existing path inside *directory*."""
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    for index in range(2, 1000):
        candidate = directory / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
    raise ExportError(f"输出目录中同名文件过多: {filename}")


def output_stem(source: Path, options: dict[str, Any]) -> str:
    """Prefer the caller-supplied display name over the storage-key filename."""
    value = options.get("output_stem")
    if value:
        return Path(str(value)).stem
    return source.stem


def stage_source(source: Path, directory: Path) -> Path:
    """Copy a model into a scratch directory so converters do not pollute storage."""
    directory.mkdir(parents=True, exist_ok=True)
    staged = directory / f"_input{source.suffix}"
    shutil.copy2(source, staged)
    return staged


def zip_directory(directory: Path, target: Path) -> Path:
    """Zip a directory without loading file contents into memory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())
    return target


def list_files(directory: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            files.append(
                {
                    "path": path.relative_to(directory).as_posix(),
                    "sizeBytes": path.stat().st_size,
                }
            )
    return files


def run_command(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    cancel: CancelCallback | None = None,
    log: list[str] | None = None,
    tail: int = 40,
) -> list[str]:
    """Run an external converter, streaming output and honouring cancellation."""
    printable = " ".join(str(part) for part in command)
    logger.info("export command: %s", printable)
    if log is not None:
        log.append(f"$ {printable}")

    try:
        process = subprocess.Popen(
            [str(part) for part in command],
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise ExportError(f"未找到可执行文件 {command[0]}，请先安装对应工具") from exc

    output: list[str] = []
    assert process.stdout is not None
    try:
        with process.stdout:
            for raw in process.stdout:
                line = raw.rstrip()
                if line:
                    output.append(line)
                    if log is not None:
                        log.append(line)
                    if len(output) > 400:
                        del output[:200]
                if cancel is not None:
                    cancel()
        code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise

    if code != 0:
        detail = "\n".join(output[-tail:]) or "无输出"
        raise ExportError(f"{command[0]} 执行失败（退出码 {code}）:\n{detail}")
    return output


def copy_tree(source: Path, target: Path) -> Path:
    """Copy a directory tree with shutil so large files stay out of memory."""
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        destination = target / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(item, destination)
    return target
