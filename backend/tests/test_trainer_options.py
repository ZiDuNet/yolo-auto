"""Training option validation, metrics history parsing and OOM retry tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.schemas.train import TrainRequest
from app.services import trainer as trainer_module
from app.services.trainer import (
    _parse_results_csv,
    _resolve_resume_checkpoint,
    _train_with_oom_retry,
    _training_metrics,
    collect_metrics_history,
    find_last_checkpoint,
    run_training,
    validate_train_options,
)


def test_validate_options_accepts_auto_batch_and_partial_augment():
    options = validate_train_options(
        resume=True,
        save_period=5,
        augment={"mosaic": 0.5, "degrees": 90, "scale": 0.25},
        batch=-1,
    )

    assert options["resume"] is True
    assert options["save_period"] == 5
    # Only explicitly provided keys are forwarded to ultralytics.
    assert options["augment"] == {"mosaic": 0.5, "degrees": 90.0, "scale": 0.25}


def test_validate_options_allows_disabled_save_period():
    options = validate_train_options(save_period=-1, augment=None, batch=16)
    assert options["save_period"] == -1
    assert options["augment"] == {}


@pytest.mark.parametrize(
    ("augment", "message"),
    [
        ({"mosaic": 1.5}, "augment.mosaic"),
        ({"mixup": -0.1}, "augment.mixup"),
        ({"degrees": 181}, "augment.degrees"),
        ({"scale": 1.2}, "augment.scale"),
        ({"fliplr": 1.5}, "augment.fliplr"),
        ({"hsv_h": -1}, "augment.hsv_h"),
        ({"hsv_s": 2}, "augment.hsv_s"),
        ({"hsv_v": float("nan")}, "augment.hsv_v"),
    ],
)
def test_validate_options_rejects_out_of_range_augment(augment, message):
    with pytest.raises(ValueError, match=message):
        validate_train_options(augment=augment)


def test_validate_options_rejects_unknown_augment_key():
    with pytest.raises(ValueError, match="Unknown augment"):
        validate_train_options(augment={"shear": 0.2})


@pytest.mark.parametrize("save_period", [0, 1001, -2])
def test_validate_options_rejects_invalid_save_period(save_period):
    with pytest.raises(ValueError, match="save_period"):
        validate_train_options(save_period=save_period)


@pytest.mark.parametrize("batch", [0, -2])
def test_validate_options_rejects_invalid_batch(batch):
    with pytest.raises(ValueError, match="batch"):
        validate_train_options(batch=batch)


def test_train_request_accepts_new_fields():
    request = TrainRequest(
        detection_ids=["det-1"],
        batch=-1,
        resume=True,
        save_period=3,
        augment={"mosaic": 0.4, "degrees": 15},
    )

    assert request.batch == -1
    assert request.resume is True
    assert request.save_period == 3
    assert request.augment is not None
    assert request.augment.model_dump(exclude_unset=True) == {"mosaic": 0.4, "degrees": 15.0}


def test_parse_results_csv_standard_columns(tmp_path: Path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,train/box_loss,train/cls_loss,train/dfl_loss,"
        "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),"
        "metrics/mAP50-95(B),lr/pg0\n"
        "1,1.50,0.90,1.10,0.61,0.52,0.71,0.45,0.0100\n"
        "2,1.20,0.70,0.90,0.66,0.58,0.76,0.49,0.0050\n",
        encoding="utf-8",
    )

    history = _parse_results_csv(csv_path)

    assert len(history) == 2
    assert history[0] == {
        "epoch": 1,
        "box_loss": 1.5,
        "cls_loss": 0.9,
        "dfl_loss": 1.1,
        "precision": 0.61,
        "recall": 0.52,
        "map50": 0.71,
        "map50_95": 0.45,
        "lr": 0.01,
    }
    assert history[1]["epoch"] == 2
    assert history[1]["map50_95"] == 0.49


def test_parse_results_csv_tolerates_column_variants(tmp_path: Path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        " epoch , box_loss , cls_loss , dfl_loss , precision , recall ,"
        " mAP_0.5 , mAP_0.5:0.95 , lr \n"
        "0, 2.0, 1.0, 1.5, 0.4, 0.3, 0.5, 0.25, 0.02\n",
        encoding="utf-8",
    )

    history = _parse_results_csv(csv_path)

    assert history == [
        {
            "epoch": 0,
            "box_loss": 2.0,
            "cls_loss": 1.0,
            "dfl_loss": 1.5,
            "precision": 0.4,
            "recall": 0.3,
            "map50": 0.5,
            "map50_95": 0.25,
            "lr": 0.02,
        }
    ]


def test_parse_results_csv_missing_columns_become_none(tmp_path: Path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text("epoch,metrics/mAP50(B)\n1,0.8\n", encoding="utf-8")

    history = _parse_results_csv(csv_path)

    assert history[0]["epoch"] == 1
    assert history[0]["map50"] == 0.8
    assert history[0]["box_loss"] is None
    assert history[0]["precision"] is None


def test_parse_results_csv_caps_history_at_1000(tmp_path: Path):
    csv_path = tmp_path / "results.csv"
    rows = ["epoch,train/box_loss"] + [f"{epoch},{epoch * 0.1}" for epoch in range(1, 1006)]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    history = _parse_results_csv(csv_path)

    assert len(history) == 1000
    assert history[0]["epoch"] == 6
    assert history[-1]["epoch"] == 1005


def test_collect_metrics_history_finds_nested_csv(tmp_path: Path):
    run_dir = tmp_path / "runs" / "detect" / "train"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B)\n1,0.5\n",
        encoding="utf-8",
    )

    history = collect_metrics_history(tmp_path)

    assert history[0]["map50"] == 0.5


def test_training_metrics_keeps_segment_keys():
    class SegmentMetrics:
        results_dict = {
            "metrics/precision(M)": 0.5,
            "metrics/recall(M)": 0.4,
            "metrics/mAP50(M)": 0.6,
            "metrics/mAP50-95(M)": 0.3,
        }

    metrics = _training_metrics(SegmentMetrics(), 12, {"cat": 0, "dog": 1})

    assert metrics["mAP50"] == 0.6
    assert metrics["mAP50-95"] == 0.3
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.4
    assert metrics["num_samples"] == 12


def test_find_last_checkpoint_prefers_weights_dir(tmp_path: Path):
    weights = tmp_path / "runs" / "train" / "weights"
    weights.mkdir(parents=True)
    checkpoint = weights / "last.pt"
    checkpoint.write_bytes(b"weights")

    assert find_last_checkpoint(tmp_path) == checkpoint
    assert _resolve_resume_checkpoint(tmp_path) == checkpoint


def test_resolve_resume_checkpoint_honours_explicit_path(tmp_path: Path):
    explicit = tmp_path / "elsewhere" / "last.pt"
    explicit.parent.mkdir()
    explicit.write_bytes(b"weights")

    assert _resolve_resume_checkpoint(tmp_path, {"resumeFrom": str(explicit)}) == explicit


def test_run_training_resume_without_checkpoint_fails(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(trainer_module, "settings", SimpleNamespace(project_root=tmp_path))

    with pytest.raises(ValueError, match="last.pt"):
        run_training(
            job_id="job-without-checkpoint",
            detection_ids=[],
            db=None,  # type: ignore[arg-type]
            options={"resume": True},
        )


class _FakeTrainModel:
    def __init__(self, failures: int, message: str = "CUDA out of memory"):
        self.failures = failures
        self.message = message
        self.calls: list[int] = []

    def train(self, **kwargs):
        self.calls.append(kwargs["batch"])
        if len(self.calls) <= self.failures:
            raise RuntimeError(self.message)
        return {"save_dir": "/tmp/fake-run"}


def test_oom_retry_halves_batch_and_records_retries():
    model = _FakeTrainModel(failures=2)
    retry_events: list[tuple[int, int]] = []

    results, batch, retries = _train_with_oom_retry(
        model,
        {"epochs": 1},
        initial_batch=16,
        on_retry=lambda items, next_batch: retry_events.append((len(items), next_batch)),
    )

    assert results == {"save_dir": "/tmp/fake-run"}
    assert model.calls == [16, 8, 4]
    assert batch == 4
    assert [item["to"] for item in retries] == [8, 4]
    assert retry_events == [(1, 8), (2, 4)]


def test_oom_retry_gives_up_after_three_retries():
    model = _FakeTrainModel(failures=10)

    with pytest.raises(RuntimeError, match="out of memory"):
        _train_with_oom_retry(model, {"epochs": 1}, initial_batch=16, max_retries=3)

    assert model.calls == [16, 8, 4, 2]


def test_non_oom_errors_are_not_retried():
    model = _FakeTrainModel(failures=10, message="dataset.yaml not found")

    with pytest.raises(RuntimeError, match="dataset.yaml"):
        _train_with_oom_retry(model, {"epochs": 1}, initial_batch=16)

    assert model.calls == [16]
