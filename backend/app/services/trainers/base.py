"""Trainer backend contract.

The ultralytics path stays in ``services.trainer`` for backward compatibility;
new frameworks plug in here so a training job can dispatch by ``framework``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainContext:
    """Everything a backend needs to prepare, train and export a model."""

    job_id: str
    work_dir: Path
    models_dir: Path
    detection_ids: list[str]
    epochs: int
    imgsz: int
    batch: int
    train_ratio: float
    val_ratio: float
    options: dict[str, Any] = field(default_factory=dict)


class TrainerBackend:
    name = "base"
    label = "Base"
    supports_resume = False

    def prepare_dataset(self, ctx: TrainContext) -> dict[str, Any]:
        raise NotImplementedError

    def train(self, ctx: TrainContext) -> str:
        raise NotImplementedError

    def export(self, ctx: TrainContext, model_path: Path) -> dict[str, Any]:
        raise NotImplementedError

    def validate(self, ctx: TrainContext) -> dict[str, Any]:
        return {}
