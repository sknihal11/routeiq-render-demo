"""API endpoints for optional VRPTW time-window optimization and in-simulation dynamic rerouting."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models import OptimizationResult
from app.schemas.phase6 import (
    SimulationDisruptionRequest,
    SimulationDisruptionResponse,
    TimeWindowOptimizeRequest,
)
from app.schemas.responses import ErrorResponse
from app.services.distance_matrix import build_distance_matrix
from app.services.dynamic_reroute_service import (
    DynamicRerouteError,
    run_simulation_disruption,
)
from app.services.history_service import save_optimization_run
from app.services.road_distance_service import (
    RoadRoutingError,
    attach_route_geometries,
    resolve_road_distance_matrix,
)
from app.services.time_window_service import TimeWindowError, solve_with_time_windows
from app.utils.errors import ApiError

router = APIRouter(tags=["Time Windows & Dynamic Rerouting"])


@router.post(
    "/optimize/time-windows",
    response_model=OptimizationResult,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
    summary="Solve multi-depot VRPTW with optional delivery windows, service durations, and depot hours",
)
def optimize_time_windows(
    request: TimeWindowOptimizeRequest,
    db: Session = Depends(get_db),
) -> OptimizationResult:
    if request.instance.distance_mode == "benchmark":
        raise ApiError(
            status_code=400,
            error="TIME_WINDOWS_NOT_SUPPORTED_IN_BENCHMARK",
            message=(
                "Delivery time windows cannot be applied to official IFAC benchmark mode."
            ),
        )
    try:
        dm = (
            resolve_road_distance_matrix(
                request.instance,
                allow_straight_line_fallback=request.allow_straight_line_fallback,
            )
            if request.instance.distance_mode == "road_network"
            else build_distance_matrix(request.instance)
        )
        result = solve_with_time_windows(
            request.instance,
            dm=dm,
            assumed_speed_kmh=request.assumed_speed_kmh,
            dispatch_start_minutes=request.dispatch_start_minutes,
            time_limit_seconds=request.time_limit_seconds,
        )
        if request.instance.distance_mode == "road_network" and request.include_route_geometry:
            result = attach_route_geometries(request.instance, result)
        save_optimization_run(
            db,
            instance=request.instance,
            result=result,
            planning_mode="time_windows",
        )
        return result
    except RoadRoutingError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
            details=exc.details,
        ) from exc
    except TimeWindowError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
            details=exc.details,
        ) from exc


@router.post(
    "/simulation/disruption",
    response_model=SimulationDisruptionResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Evaluate an in-progress simulation disruption (strictly separate from pre-dispatch scenarios)",
)
def evaluate_simulation_disruption(
    request: SimulationDisruptionRequest,
) -> SimulationDisruptionResponse:
    try:
        return run_simulation_disruption(request)
    except DynamicRerouteError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
        ) from exc
