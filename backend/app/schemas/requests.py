"""Pydantic request schemas for RouteIQ API endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.models import CandidateSolution, Customer, RoutingInstance


class ValidateDatasetRequest(BaseModel):
    """Permissive validation payload matching RoutingInstance structure.

    Allows invalid node records to reach the domain validator and return
    structured field-level error reports instead of crashing request parsing.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "name": "boundary_test",
                    "depots": [
                        {"id": "A", "x": 0, "y": 0, "demand": 0},
                        {"id": "B", "x": 20, "y": 0, "demand": 0},
                    ],
                    "customers": [
                        {"id": "C1", "x": 1, "y": 0, "demand": 1},
                        {"id": "C2", "x": 2, "y": 0, "demand": 1},
                        {"id": "C3", "x": 9, "y": 0, "demand": 1},
                        {"id": "C4", "x": 11, "y": 0, "demand": 1},
                    ],
                    "vehicle_capacity": 2,
                    "distance_mode": "planar_km",
                }
            ]
        }
    )

    name: str | None = Field(default=None, description="Dataset or instance name.")
    depots: list[dict[str, Any]] = Field(default_factory=list, description="List of depot nodes.")
    customers: list[dict[str, Any]] = Field(
        default_factory=list, description="List of customer nodes."
    )
    vehicle_capacity: Any = Field(default=None, description="Uniform vehicle capacity (> 0).")
    distance_mode: str = Field(
        default="planar_km",
        description="Distance calculation mode: 'benchmark', 'planar_km', or 'road_network'.",
    )


class OptimizeRequest(BaseModel):
    """Request payload for running the multi-depot CVRP hybrid optimizer."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "instance": {
                        "name": "boundary_test",
                        "depots": [
                            {"id": "A", "x": 0, "y": 0, "demand": 0},
                            {"id": "B", "x": 20, "y": 0, "demand": 0},
                        ],
                        "customers": [
                            {"id": "C1", "x": 1, "y": 0, "demand": 1},
                            {"id": "C2", "x": 2, "y": 0, "demand": 1},
                            {"id": "C3", "x": 9, "y": 0, "demand": 1},
                            {"id": "C4", "x": 11, "y": 0, "demand": 1},
                        ],
                        "vehicle_capacity": 2,
                        "distance_mode": "planar_km",
                    },
                    "time_limit_seconds": 5,
                }
            ]
        }
    )

    instance: RoutingInstance = Field(..., description="Validated RoutingInstance to optimize.")
    time_limit_seconds: float = Field(
        default=5.0,
        ge=1.0,
        le=30.0,
        description="OR-Tools search time budget in seconds (1 to 30).",
    )
    allow_straight_line_fallback: bool = Field(
        default=False,
        description=(
            "Explicitly permit Haversine straight-line fallback when road_network routing is "
            "unavailable. Never enabled silently."
        ),
    )
    include_route_geometry: bool = Field(
        default=True,
        description="Fetch road-following polylines for road_network solutions after scoring.",
    )


class ExportPlanRequest(BaseModel):
    """Request payload for exporting a validated routing plan to CSV."""

    instance: RoutingInstance = Field(..., description="Original RoutingInstance.")
    plan: CandidateSolution = Field(
        ..., description="Selected CandidateSolution (e.g., optimized or baseline)."
    )
    allow_straight_line_fallback: bool = Field(
        default=False,
        description="Explicitly permit Haversine straight-line fallback when validating road_network exports.",
    )


class ExportSolutionRequest(ExportPlanRequest):
    """Request payload for exporting a human-readable plaintext solution summary."""

    execution_time_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional optimization execution time in milliseconds.",
    )


class VehicleUnavailableRequest(BaseModel):
    """Request payload for pre-dispatch vehicle unavailability replanning."""

    instance: RoutingInstance = Field(..., description="Original validated RoutingInstance.")
    original_plan: CandidateSolution = Field(
        ..., description="Original validated optimized plan."
    )
    unavailable_vehicle_id: str = Field(
        ..., min_length=1, description="Active vehicle ID to remove before departure."
    )
    add_reserve_truck: bool = Field(
        default=False,
        description="Explicitly add exactly one reserve truck at reserve_depot_id.",
    )
    reserve_depot_id: str | None = Field(
        default=None,
        description="Depot ID where the optional reserve truck starts and returns.",
    )
    time_limit_seconds: float = Field(
        default=5.0,
        ge=1.0,
        le=30.0,
        description="Solver time limit in seconds (1 to 30).",
    )
    allow_straight_line_fallback: bool = Field(
        default=False,
        description="Explicitly permit Haversine fallback when road_network routing is unavailable.",
    )


class NewDeliveryRequest(BaseModel):
    """Request payload for pre-dispatch new delivery request insertion and replanning."""

    instance: RoutingInstance = Field(..., description="Original validated RoutingInstance.")
    original_plan: CandidateSolution = Field(
        ..., description="Original validated optimized plan."
    )
    new_customer: Customer = Field(..., description="New customer delivery to insert.")
    add_reserve_truck: bool = Field(
        default=False,
        description="Explicitly add exactly one reserve truck at reserve_depot_id.",
    )
    reserve_depot_id: str | None = Field(
        default=None,
        description="Depot ID where the optional reserve truck starts and returns.",
    )
    time_limit_seconds: float = Field(
        default=5.0,
        ge=1.0,
        le=30.0,
        description="Solver time limit in seconds (1 to 30).",
    )
    allow_straight_line_fallback: bool = Field(
        default=False,
        description="Explicitly permit Haversine fallback when road_network routing is unavailable.",
    )
