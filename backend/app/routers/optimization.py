"""Optimization execution and export endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models import OptimizationResult
from app.schemas.requests import ExportPlanRequest, ExportSolutionRequest, OptimizeRequest
from app.schemas.responses import ErrorResponse
from app.services.data_validator import DatasetValidationError
from app.services.export_service import (
    export_routes_csv,
    export_solution_text,
    sanitize_export_filename,
)
from app.services.history_service import matching_runs, save_optimization_run
from app.services.optimization_solver import solve_instance
from app.services.road_distance_service import (
    RoadRoutingError,
    attach_route_geometries,
    resolve_road_distance_matrix,
)
from app.utils.errors import ApiError

router = APIRouter(tags=["Optimization & Export"])


@router.post(
    "/optimize",
    response_model=OptimizationResult,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
    summary="Run hybrid multi-depot CVRP optimization",
)
def optimize_routes(
    request: OptimizeRequest,
    db: Session = Depends(get_db),
) -> OptimizationResult:
    """Run baseline, local search, and OR-Tools GLS synchronously on a threadpool worker."""
    if request.instance.has_schedule:
        from app.routers.phase6 import optimize_time_windows
        from app.schemas.phase6 import TimeWindowOptimizeRequest

        return optimize_time_windows(TimeWindowOptimizeRequest(**request.model_dump()), db)

    try:
        dm = None
        if request.instance.distance_mode == "road_network":
            dm = resolve_road_distance_matrix(
                request.instance,
                allow_straight_line_fallback=request.allow_straight_line_fallback,
            )

        result = solve_instance(
            request.instance,
            time_limit_seconds=request.time_limit_seconds,
            dm=dm,
        )

        if request.instance.distance_mode == "road_network" and request.include_route_geometry:
            result = attach_route_geometries(request.instance, result)
        save_optimization_run(
            db,
            instance=request.instance,
            result=result,
            planning_mode="sample",
        )
        return result
    except RoadRoutingError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
            details=exc.details,
        ) from exc
    except DatasetValidationError as exc:
        raise ApiError(
            status_code=400,
            error="INVALID_DATASET",
            message="Routing instance failed validation before optimization.",
            details=exc.errors,
        ) from exc
    except RuntimeError as exc:
        raise ApiError(
            status_code=500,
            error="OPTIMIZATION_FAILED",
            message=str(exc),
        ) from exc


def _snapshot_validation(db: Session, request: ExportPlanRequest):
    # A client cannot supply its own capacity manifest or historical road matrix.
    # Reuse a saved check only after matching the entire input AND candidate.
    instance, plan = request.instance, request.plan
    scheduled = instance.has_schedule or plan.algorithm == "ortools_vrptw"
    partial = plan.algorithm == "ortools_partial_priority"
    heterogeneous = any(r.capacity is not None and r.capacity != instance.vehicle_capacity for r in plan.routes)
    if scheduled or heterogeneous or partial or instance.distance_mode == "road_network":
        for _, result in matching_runs(db, instance):
            if result.validation.is_valid and plan in (result.optimized, result.baseline):
                return result.validation, result.partial_plan_summary
        if scheduled or heterogeneous or partial:
            raise DatasetValidationError("No exact validated snapshot matches this scheduled, partial, or managed plan.")
    return None, None


@router.post(
    "/export/csv",
    responses={
        200: {"content": {"text/csv": {}}, "description": "Downloadable stop-level CSV schedule."},
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Export a validated routing plan as CSV",
)
def export_csv(request: ExportPlanRequest, db: Session = Depends(get_db)) -> Response:
    """Revalidate the submitted plan and return a downloadable CSV delivery schedule."""
    try:
        saved_val, partial_summary = _snapshot_validation(db, request)
        csv_content = export_routes_csv(
            request.instance,
            request.plan,
            saved_validation=saved_val,
            partial_summary=partial_summary,
            allow_straight_line_fallback=request.allow_straight_line_fallback,
        )
    except RoadRoutingError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
            details=exc.details,
        ) from exc
    except DatasetValidationError as exc:
        raise ApiError(
            status_code=400,
            error="INVALID_EXPORT_REQUEST",
            message="Cannot export an invalid routing plan.",
            details=exc.errors,
        ) from exc

    filename = sanitize_export_filename(request.instance.name, "routes.csv")
    return Response(
        content=csv_content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post(
    "/export/solution",
    responses={
        200: {"content": {"text/plain": {}}, "description": "Downloadable plaintext solution report."},
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Export a validated routing plan as readable plaintext",
)
def export_solution(request: ExportSolutionRequest, db: Session = Depends(get_db)) -> Response:
    """Revalidate the submitted plan and return a downloadable plaintext solution report."""
    try:
        saved_val, partial_summary = _snapshot_validation(db, request)
        text_content = export_solution_text(
            request.instance,
            request.plan,
            saved_validation=saved_val,
            partial_summary=partial_summary,
            execution_time_ms=request.execution_time_ms,
            allow_straight_line_fallback=request.allow_straight_line_fallback,
        )
    except RoadRoutingError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
            details=exc.details,
        ) from exc
    except DatasetValidationError as exc:
        raise ApiError(
            status_code=400,
            error="INVALID_EXPORT_REQUEST",
            message="Cannot export an invalid routing plan.",
            details=exc.errors,
        ) from exc

    filename = sanitize_export_filename(
        request.instance.name, "sol" if request.instance.distance_mode == "benchmark" else "solution.txt"
    )
    return Response(
        content=text_content,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
