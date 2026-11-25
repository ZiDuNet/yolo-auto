"""Shared helpers for dataset import parsers."""

import contextvars
import logging
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from ...core.config import settings

logger = logging.getLogger(__name__)

_UPLOAD_DIR_OVERRIDE: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "dataset_import_upload_dir", default=None
)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".JPG", ".JPEG", ".PNG")
_IGNORED_PARTS = {"__MACOSX", ".git", ".svn"}


@contextmanager
def upload_dir_override(path: str | Path) -> Iterator[Path]:
    """Send ``save_image`` output to ``path`` for the current context.

    Tool jobs parse datasets into a temporary directory so they do not pollute
    the shared upload folder; regular imports keep the default behavior.
    """
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    token = _UPLOAD_DIR_OVERRIDE.set(target)
    try:
        yield target
    finally:
        _UPLOAD_DIR_OVERRIDE.reset(token)


def find_dir(extract: Path, name: str) -> Path | None:
    """Find a directory by name, case-insensitive."""
    name_lower = name.lower()
    for p in extract.iterdir():
        if p.is_dir() and p.name.lower() == name_lower:
            return p
    return None


def find_dirs(extract: Path, name: str) -> list[Path]:
    """Find every directory with ``name`` recursively, shallowest first.

    YOLO archives commonly nest splits (``train/images``, ``valid/images``)
    instead of using a single top-level ``images`` folder.
    """
    name_lower = name.lower()
    matches: list[Path] = []
    for path in sorted(extract.rglob("*"), key=lambda item: (len(item.parts), str(item))):
        if not path.is_dir() or path.name.lower() != name_lower:
            continue
        try:
            relative_parts = path.relative_to(extract).parts
        except ValueError:
            relative_parts = path.parts
        if any(part in _IGNORED_PARTS for part in relative_parts):
            continue
        matches.append(path)
    return matches


def iter_image_files(directory: Path) -> list[Path]:
    """Return image files under ``directory`` recursively, ignoring metadata."""
    images: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix not in IMAGE_SUFFIXES:
            continue
        if any(part in _IGNORED_PARTS for part in path.parts):
            continue
        images.append(path)
    return images


def find_file(extract: Path, pattern: str) -> Path | None:
    """Find a file by name or glob pattern."""
    if "*" in pattern:
        results = sorted(extract.rglob(pattern))
        return results[0] if results else None
    for p in extract.rglob(pattern):
        if p.is_file():
            return p
    return None


def find_image_for_stem(images_dir: Path, stem: str) -> Path | None:
    """Find image file matching a stem, trying common extensions."""
    for ext in IMAGE_SUFFIXES:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    # Exported split datasets use images/train, images/val, ... subdirectories.
    for p in images_dir.rglob("*"):
        if p.is_file() and p.stem == stem and p.suffix in IMAGE_SUFFIXES:
            return p
    return None


def find_image_by_name(extract: Path, filename: str) -> Path | None:
    """Find image file by filename, searching images/ subdir first then recursively."""
    name = Path(filename).name
    images_dir = find_dir(extract, "images")
    if images_dir:
        for ext in ("", ".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            p = images_dir / f"{name}{ext}"
            if p.exists():
                return p
            for f in images_dir.iterdir():
                if f.is_file() and f.name.lower() == name.lower():
                    return f
    for p in extract.rglob(name):
        if p.is_file():
            return p
    return None


def read_image_size(path: str) -> tuple[int, int]:
    """Read image dimensions without fully decoding."""
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return 0, 0


def save_image(src: str, original_name: str) -> str:
    """Copy image to upload_dir with UUID prefix to avoid name collisions."""
    upload_dir = _UPLOAD_DIR_OVERRIDE.get() or Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dst_name = f"{uuid.uuid4().hex}_{original_name}"
    dst = upload_dir / dst_name
    shutil.copy2(src, dst)
    return str(dst)
