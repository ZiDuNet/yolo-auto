"""Acceptance tests for the unified job/artifact foundation."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401 - register all tables
from app.core.database import Base
from app.services import artifacts as artifact_service
from app.services import jobs as job_service


@pytest.fixture()
def session_factory(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'jobs.db'}", connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture()
def db(session_factory):
    session = session_factory()
    yield session
    session.close()


@pytest.fixture()
def artifact_root(tmp_path: Path, monkeypatch):
    root = tmp_path / "artifacts"
    monkeypatch.setattr(artifact_service, "artifact_root", lambda: root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _wait(session_factory, job_id, timeout: float = 5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        session = session_factory()
        try:
            job = session.get(job_service.Job, job_id)
            if job and job.status in ("succeeded", "failed", "canceled"):
                return job
        finally:
            session.close()
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


def test_handler_progress_and_result(session_factory, monkeypatch):
    monkeypatch.setattr(job_service, "SessionLocal", session_factory)

    def handler(db, job, params):
        job_service.progress(db, job, percent=50, stage="half", message="working")
        return {"value": params["value"] * 2}

    job_service.register_handler("test_double", handler)
    session = session_factory()
    job = job_service.create_job(session, kind="test_double", params={"value": 21})
    job_id = job.id
    session.close()

    job_service.run_async(job_id)
    done = _wait(session_factory, job_id)
    assert done.status == "succeeded"
    assert done.progress == 100
    assert done.result == {"value": 42}


def test_handler_failure_is_captured(session_factory, monkeypatch):
    monkeypatch.setattr(job_service, "SessionLocal", session_factory)

    def handler(db, job, params):
        raise RuntimeError("boom")

    job_service.register_handler("test_boom", handler)
    session = session_factory()
    job = job_service.create_job(session, kind="test_boom")
    job_id = job.id
    session.close()

    job_service.run_async(job_id)
    done = _wait(session_factory, job_id)
    assert done.status == "failed"
    assert "boom" in (done.error or "")


def test_handler_cancel_is_respected(session_factory, monkeypatch):
    monkeypatch.setattr(job_service, "SessionLocal", session_factory)

    def handler(db, job, params):
        raise job_service.JobCanceledError()

    job_service.register_handler("test_cancel", handler)
    session = session_factory()
    job = job_service.create_job(session, kind="test_cancel")
    job_id = job.id
    session.close()

    job_service.run_async(job_id)
    done = _wait(session_factory, job_id)
    assert done.status == "canceled"


def test_sweep_marks_stale_jobs_failed(db):
    job = job_service.create_job(db, kind="ghost")
    job.status = "running"
    db.commit()

    count = job_service.sweep_stale(db)
    db.refresh(job)
    assert count >= 1
    assert job.status == "failed"


def test_artifact_roundtrip(db, artifact_root):
    artifact = artifact_service.save_bytes(
        db, kind="report", name="hello.txt", data=b"hello", fmt="txt"
    )
    path = artifact_service.artifact_path(artifact)
    assert path.read_bytes() == b"hello"
    assert artifact.sha256 == artifact_service.hashlib.sha256(b"hello").hexdigest()
    assert path.is_relative_to(artifact_root)

    items, total = artifact_service.list_artifacts(db, kind="report")
    assert total == 1
    assert items[0].id == artifact.id

    artifact_service.delete_artifact(db, artifact)
    assert not path.exists()
    assert artifact_service.list_artifacts(db, kind="report")[1] == 0


def test_adopt_path_copies_file(db, artifact_root, tmp_path: Path):
    source = tmp_path / "model.onnx"
    source.write_bytes(b"fake-onnx")
    artifact = artifact_service.adopt_path(
        db, kind="model", name=source.name, path=source, fmt="onnx"
    )
    assert source.exists()
    assert artifact_service.artifact_path(artifact).read_bytes() == b"fake-onnx"
    assert artifact.size_bytes == 9


def test_retry_job_reuses_params_and_overrides(session_factory, monkeypatch):
    from app.api.routes.jobs import RetryJobIn, retry_job

    monkeypatch.setattr(job_service, "SessionLocal", session_factory)
    seen: list[int] = []

    def handler(db, job, params):
        seen.append(params["value"])
        return {"value": params["value"]}

    job_service.register_handler("test_retry", handler)
    session = session_factory()
    original = job_service.create_job(session, kind="test_retry", params={"value": 7})
    original.status = "failed"
    original.error = "boom"
    session.commit()
    original_id = original.id

    response = retry_job(original_id, RetryJobIn(overrides={"value": 9}), session)
    retried_id = uuid.UUID(str(response.data.id))
    assert retried_id != original_id
    done = _wait(session_factory, retried_id)
    assert done.status == "succeeded"
    assert done.result == {"value": 9}
    assert done.params == {"value": 9}
    session.close()


def test_retry_job_rejects_running_job(db):
    from fastapi import HTTPException

    from app.api.routes.jobs import retry_job

    job = job_service.create_job(db, kind="test_running_retry")
    job.status = "running"
    db.commit()

    with pytest.raises(HTTPException) as excinfo:
        retry_job(job.id, None, db)
    assert excinfo.value.status_code == 409
