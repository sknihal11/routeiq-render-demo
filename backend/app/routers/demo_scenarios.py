"""Stateless isolated demo-scenario endpoints (never modify SQLite managed fleet or history)."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.responses import ErrorResponse
from app.services.demo_scenario_service import (
    DemoScenarioRunRequest,
    DemoScenarioRunResponse,
    DemoScenarioSummary,
    list_demo_scenarios,
    run_demo_scenario,
)
from app.services.dynamic_reroute_service import DynamicRerouteError
from app.services.managed_fleet_solver import ManagedFleetError
from app.services.time_window_service import TimeWindowError
from app.utils.errors import ApiError

router = APIRouter(prefix="/demo-scenarios", tags=["Demo Scenarios"])


@router.get(
    "",
    response_model=list[DemoScenarioSummary],
    summary="List versioned synthetic offline demo scenario presets",
)
def get_demo_scenarios() -> list[DemoScenarioSummary]:
    return list_demo_scenarios()


@router.post(
    "/run",
    response_model=DemoScenarioRunResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Run an isolated in-memory demo scenario using the real solver (zero DB writes)",
)
def post_run_demo_scenario(request: DemoScenarioRunRequest) -> DemoScenarioRunResponse:
    try:
        return run_demo_scenario(request)
    except KeyError as exc:
        raise ApiError(status_code=404, error="DEMO_SCENARIO_NOT_FOUND", message=str(exc).strip("'\"")) from exc
    except ManagedFleetError as exc:
        raise ApiError(status_code=exc.status_code, error=exc.code, message=exc.message, details=exc.details) from exc
    except TimeWindowError as exc:
        raise ApiError(status_code=exc.status_code, error=exc.code, message=exc.message, details=exc.details) from exc
    except DynamicRerouteError as exc:
        raise ApiError(status_code=exc.status_code, error=exc.code, message=exc.message) from exc
