"""FastAPI application entry point for RouteIQ."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.db.database import init_db
from app.routers import datasets, demo_scenarios, driver, history, management, optimization, phase6, scenarios
from app.schemas.responses import ErrorResponse, HealthResponse
from app.services.data_validator import DatasetValidationError
from app.utils.errors import ApiError

APP_NAME = "RouteIQ"
APP_VERSION = "1.0.0"

logger = logging.getLogger("routeiq.api")

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
cors_origins = [
    origin.strip()
    for origin in os.getenv("ROUTEIQ_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
    if origin.strip()
]

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(seed_demo=True)
    yield


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "Multi-Depot Capacitated Vehicle Routing Optimization API (PS-TRANS-03). "
        "Provides dataset loading, persistent SQLite fleet management, hybrid optimization, and schedule export."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def _error_json(
    *,
    status_code: int,
    error: str,
    message: str,
    details: list[str] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=error,
        message=message,
        details=details or [],
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@app.exception_handler(ApiError)
def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
    return _error_json(
        status_code=exc.status_code,
        error=exc.error,
        message=exc.message,
        details=exc.details,
    )


@app.exception_handler(DatasetValidationError)
def handle_dataset_validation_error(
    _request: Request, exc: DatasetValidationError
) -> JSONResponse:
    return _error_json(
        status_code=400,
        error="INVALID_DATASET",
        message="Dataset failed validation.",
        details=exc.errors,
    )


@app.exception_handler(RequestValidationError)
def handle_request_validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    details = [
        f"{'.'.join(str(part) for part in err.get('loc', []))}: {err.get('msg', 'Invalid value')}"
        for err in exc.errors()
    ]
    return _error_json(
        status_code=422,
        error="REQUEST_VALIDATION_ERROR",
        message="Request payload failed schema validation.",
        details=details,
    )


@app.exception_handler(StarletteHTTPException)
def handle_http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return _error_json(
        status_code=exc.status_code,
        error=f"HTTP_{exc.status_code}",
        message=str(exc.detail),
    )


@app.exception_handler(Exception)
def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    # Log internally, never expose internal stack traces to API callers.
    logger.exception("Unhandled server error: %s", exc)
    return _error_json(
        status_code=500,
        error="INTERNAL_SERVER_ERROR",
        message="An unexpected server error occurred.",
    )


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return service health metadata."""
    return HealthResponse(
        status="healthy",
        application=APP_NAME,
        version=APP_VERSION,
    )


app.include_router(datasets.router, prefix="/api")
app.include_router(optimization.router, prefix="/api")
app.include_router(scenarios.router, prefix="/api")
app.include_router(management.router, prefix="/api")
app.include_router(phase6.router, prefix="/api")
app.include_router(history.router, prefix="/api")
app.include_router(driver.router, prefix="/api")
app.include_router(demo_scenarios.router, prefix="/api")
