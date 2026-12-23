"""Stateless pre-dispatch scenario endpoints (vehicle unavailability & new delivery)."""

from __future__ import annotations

from fastapi import APIRouter

from app.models import ScenarioResult
from app.schemas.requests import NewDeliveryRequest, VehicleUnavailableRequest
from app.schemas.responses import ErrorResponse
from app.services.data_validator import DatasetValidationError
from app.services.road_distance_service import RoadRoutingError
from app.services.scenario_service import (
    run_new_delivery_scenario,
    run_vehicle_unavailable_scenario,
)
from app.utils.errors import ApiError

router = APIRouter(prefix="/scenarios", tags=["Pre-Dispatch Scenarios"])


@router.post(
    "/vehicle-unavailable",
    response_model=ScenarioResult,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    summary="Simulate pre-dispatch truck unavailability",
)
def simulate_vehicle_unavailable(request: VehicleUnavailableRequest) -> ScenarioResult:
    """Replan deliveries after removing one active truck from the pre-dispatch fleet."""
    try:
        return run_vehicle_unavailable_scenario(
            instance=request.instance,
            original_plan=request.original_plan,
            unavailable_vehicle_id=request.unavailable_vehicle_id,
            add_reserve_truck=request.add_reserve_truck,
            reserve_depot_id=request.reserve_depot_id,
            time_limit_seconds=request.time_limit_seconds,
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
            error="INVALID_SCENARIO_REQUEST",
            message=str(exc),
            details=exc.errors,
        ) from exc


@router.post(
    "/new-delivery",
    response_model=ScenarioResult,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    summary="Simulate adding a new pre-dispatch delivery request",
)
def simulate_new_delivery(request: NewDeliveryRequest) -> ScenarioResult:
    """Insert a new customer order using minimum additional distance and bounded replanning."""
    try:
        return run_new_delivery_scenario(
            instance=request.instance,
            original_plan=request.original_plan,
            new_customer=request.new_customer,
            add_reserve_truck=request.add_reserve_truck,
            reserve_depot_id=request.reserve_depot_id,
            time_limit_seconds=request.time_limit_seconds,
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
            error="INVALID_SCENARIO_REQUEST",
            message=str(exc),
            details=exc.errors,
        ) from exc
