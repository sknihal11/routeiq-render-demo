"""Dataset listing, loading, upload, and validation endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, UploadFile

from app.models import DistanceMode
from app.schemas.requests import ValidateDatasetRequest
from app.schemas.responses import (
    DatasetLoadResponse,
    DatasetValidationResponse,
    ErrorResponse,
    SampleDatasetsListResponse,
)
from app.services.data_validator import (
    DatasetValidationError,
    parse_integer,
    validate_file_format,
    validate_vehicle_capacity,
)
from app.services.dataset_parser import parse_csv_content, parse_vrp_content
from app.services.export_service import (
    build_dataset_summary,
    list_registered_samples,
    load_registered_sample,
    validate_dataset_payload,
)
from app.utils.errors import ApiError

router = APIRouter(prefix="/datasets", tags=["Datasets"])

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
UPLOAD_CHUNK_BYTES = 64 * 1024  # 64 KB
VALID_DISTANCE_MODES: frozenset[str] = frozenset({"benchmark", "planar_km", "road_network"})


@router.get(
    "/samples",
    response_model=SampleDatasetsListResponse,
    summary="List available sample and benchmark datasets",
)
def get_sample_datasets() -> SampleDatasetsListResponse:
    """Return metadata for all allowlisted sample and benchmark datasets."""
    return SampleDatasetsListResponse(datasets=list_registered_samples())


@router.get(
    "/samples/{name}",
    response_model=DatasetLoadResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Load a registered sample or benchmark dataset",
)
def get_sample_dataset(name: str) -> DatasetLoadResponse:
    """Load and normalize a dataset strictly from the allowlisted registry."""
    try:
        instance = load_registered_sample(name)
    except KeyError as exc:
        raise ApiError(
            status_code=404,
            error="SAMPLE_NOT_FOUND",
            message=str(exc).strip("'\""),
        ) from exc

    return DatasetLoadResponse(
        instance=instance,
        summary=build_dataset_summary(instance),
    )


@router.post(
    "/upload",
    response_model=DatasetLoadResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
    },
    summary="Upload and parse a CSV or VRP dataset (max 5 MB)",
)
def upload_dataset(
    file: UploadFile = File(..., description="CSV or VRP dataset file (max 5 MB)."),
    vehicle_capacity: str | None = Form(
        default=None,
        description="Required positive integer for CSV files. Ignored for VRP files (uses file CAPACITY).",
    ),
    distance_mode: str | None = Form(
        default=None,
        description="Optional mode override: 'planar_km', 'benchmark', or 'road_network'.",
    ),
) -> DatasetLoadResponse:
    """Accept, size-check, parse, and validate an uploaded CSV or VRP dataset."""
    filename = (file.filename or "").strip()
    if not filename:
        raise ApiError(
            status_code=400,
            error="MISSING_FILENAME",
            message="Uploaded file must include a filename with a .csv or .vrp extension.",
        )

    try:
        extension = validate_file_format(filename)
    except DatasetValidationError as exc:
        raise ApiError(
            status_code=400,
            error="UNSUPPORTED_FILE_FORMAT",
            message=str(exc),
            details=exc.errors,
        ) from exc

    # Read bounded chunks to avoid loading oversized uploads into memory.
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = file.file.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > MAX_UPLOAD_BYTES:
            raise ApiError(
                status_code=413,
                error="FILE_TOO_LARGE",
                message="Uploaded file exceeds the maximum allowed size of 5 MB.",
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise ApiError(
            status_code=400,
            error="EMPTY_FILE",
            message=f"Uploaded file '{Path(filename).name}' is empty.",
        )

    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ApiError(
            status_code=400,
            error="INVALID_ENCODING",
            message="Uploaded file must be UTF-8 encoded text.",
        ) from exc

    cleaned_mode = (distance_mode or "").strip()
    resolved_mode: DistanceMode | None = None
    if cleaned_mode:
        if cleaned_mode not in VALID_DISTANCE_MODES:
            raise ApiError(
                status_code=400,
                error="INVALID_DISTANCE_MODE",
                message=(
                    f"Unsupported distance_mode '{cleaned_mode}'. "
                    "Expected 'planar_km', 'benchmark', or 'road_network'."
                ),
            )
        resolved_mode = cleaned_mode  # type: ignore[assignment]

    warnings: list[str] = []
    dataset_name = Path(filename).stem or "uploaded_dataset"
    cleaned_capacity = (vehicle_capacity or "").strip()

    try:
        if extension == ".csv":
            if not cleaned_capacity:
                raise ApiError(
                    status_code=400,
                    error="MISSING_CAPACITY",
                    message="vehicle_capacity is required when uploading a CSV dataset.",
                )
            try:
                parsed_int = parse_integer(
                    cleaned_capacity,
                    field_name="vehicle_capacity",
                    record_label="upload request",
                )
                validated_capacity = validate_vehicle_capacity(parsed_int)
            except DatasetValidationError as exc:
                raise ApiError(
                    status_code=400,
                    error="INVALID_CAPACITY",
                    message=str(exc),
                    details=exc.errors,
                ) from exc

            instance = parse_csv_content(
                content,
                vehicle_capacity=validated_capacity,
                name=dataset_name,
                distance_mode=resolved_mode,
            )
        else:
            if resolved_mode == "road_network":
                raise ApiError(
                    status_code=400,
                    error="INVALID_DISTANCE_MODE",
                    message=(
                        "VRP benchmark files cannot use distance_mode='road_network'. "
                        "Use 'benchmark' (default) for VRP coordinates."
                    ),
                )
            if cleaned_capacity:
                warnings.append(
                    "Ignored provided vehicle_capacity form field; VRP files use CAPACITY from the file header."
                )
            instance = parse_vrp_content(
                content,
                name=None,
                vehicle_capacity=None,
                distance_mode=resolved_mode or "benchmark",
            )
    except DatasetValidationError as exc:
        raise ApiError(
            status_code=400,
            error="INVALID_DATASET",
            message="Uploaded dataset failed validation.",
            details=exc.errors,
        ) from exc

    return DatasetLoadResponse(
        instance=instance,
        summary=build_dataset_summary(instance),
        warnings=warnings,
    )


@router.post(
    "/validate",
    response_model=DatasetValidationResponse,
    responses={422: {"model": ErrorResponse}},
    summary="Validate a normalized RoutingInstance payload",
)
def validate_dataset(request: ValidateDatasetRequest) -> DatasetValidationResponse:
    """Validate a RoutingInstance-shaped payload and return counts and lower-bound trucks."""
    return validate_dataset_payload(request.model_dump())
