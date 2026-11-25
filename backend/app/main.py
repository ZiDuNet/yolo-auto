from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api.routes.detection import router as detection_router
from .api.routes.export import router as export_router
from .api.routes.import_dataset import router as import_router
from .api.routes.jobs import router as jobs_router
from .api.routes.predict import router as predict_router
from .api.routes.projects import router as projects_router
from .api.routes.prompts import router as prompts_router
from .api.routes.providers import router as providers_router
from .api.routes.tools import router as tools_router
from .api.routes.train import router as train_router
from .api.routes.video import router as video_router
from .core.config import settings
from .core.database import init_db
from .core.exceptions import AppError
from .core.logging import setup_logging
from .core.middleware import RequestTracingMiddleware
from .services.runtime_config import get_runtime_config, set_inference_device

logger = logging.getLogger(__name__)


# CleanJSONResponse removed to prevent high-cost recursive none cleaning
# (replaced with Pydantic exclude_none)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    init_db()

    from .services.provider_store import apply_active_to_settings

    apply_active_to_settings()

    from .services.model_manager import restore_paths

    restore_paths()

    from .services.tools import list_tools

    list_tools()

    # 清理上次意外中断的训练任务
    from .core.database import SessionLocal
    from .models.train import TrainingJob

    db = SessionLocal()
    try:
        stale = db.query(TrainingJob).filter(TrainingJob.status == "running").all()
        if stale:
            logger.info("Cleaning up %d zombie training jobs", len(stale))
            for job in stale:
                job.status = "failed"
                job.error_message = "服务重启，训练中断"
            db.commit()
    except Exception as e:
        logger.exception("Failed to clean up zombie training jobs: %s", str(e))
    finally:
        db.close()

    # 统一任务中心：上次进程遗留的任务标记为失败
    from .services.jobs import sweep_stale

    db = SessionLocal()
    try:
        sweep_stale(db)
    finally:
        db.close()

    yield


app = FastAPI(
    title="ChaoXi Foundry API",
    version="0.1.0",
    lifespan=lifespan,
    default_response_class=JSONResponse,
)

# ── Middleware (order matters: last-added runs first for request) ──
app.add_middleware(RequestTracingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": type(exc).__name__, "message": exc.detail}},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": "HTTP_ERROR", "message": str(exc.detail)}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    errors = exc.errors()
    messages = [f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in errors]
    return JSONResponse(
        status_code=422,
        content={"error": {"code": "VALIDATION_ERROR", "message": "; ".join(messages)}},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "INTERNAL_ERROR", "message": "Internal server error"}},
    )


app.include_router(projects_router)
app.include_router(providers_router)
app.include_router(detection_router)
app.include_router(export_router)
app.include_router(import_router)
app.include_router(video_router)
app.include_router(predict_router)
app.include_router(train_router)
app.include_router(prompts_router)
app.include_router(jobs_router)
app.include_router(tools_router)


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}


@app.get("/api/v1/config")
def app_config() -> dict:
    return get_runtime_config()


class DeviceSelection(BaseModel):
    device: str


@app.post("/api/v1/config/device")
def switch_inference_device(body: DeviceSelection) -> dict:
    try:
        return set_inference_device(body.device)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc


class SPAStaticFiles(StaticFiles):
    """Serve index.html for client-side routes while preserving API 404s."""

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404 and not scope.get("path", "").startswith("/api/"):
                return await super().get_response("index.html", scope)
            raise


# Mount frontend conditionally (for single-container deployments)
if os.path.exists("../frontend/dist"):
    app.mount("/", SPAStaticFiles(directory="../frontend/dist", html=True), name="frontend")
