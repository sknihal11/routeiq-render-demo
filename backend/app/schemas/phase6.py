"""Pydantic request/response schemas for RouteIQ 2.0 Phase 6 VRPTW & dynamic rerouting."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.models import Customer, RoutingInstance, StopSchedule

DisruptionType = Literal[
    "vehicle_breakdown",
    "new_delivery",
    "customer_cancellation",
    "blocked_connection",
    "traffic_delay",
]
FeasibilityStatus = Literal[
    "feasible",
    "manual_recovery_required",
    "insufficient_capacity",
    "requires_depot_pickup",
    "no_feasible_solution_found",
]
FailureReason = Literal[
    "proven_infeasible",
    "solver_timeout",
    "insufficient_capacity",
    "manual_recovery_required",
    "requires_depot_pickup",
]


class TimeWindowOptimizeRequest(BaseModel):
    instance: RoutingInstance
    assumed_speed_kmh: float = Field(default=40.0, gt=0.0, le=150.0)
    dispatch_start_minutes: int | None = Field(default=None, ge=0)
    time_limit_seconds: float = Field(default=5.0, ge=1.0, le=30.0)
    allow_straight_line_fallback: bool = False
    include_route_geometry: bool = True


class SimulationVehicleSnapshot(BaseModel):
    vehicle_id: str = Field(..., min_length=1)
    depot_id: str = Field(..., min_length=1)
    capacity: int = Field(..., gt=0)
    current_x: float
    current_y: float
    status: Literal["at_depot", "in_transit", "delivering", "returning", "completed"]
    completed_customer_ids: list[str] = Field(default_factory=list)
    pending_customer_ids: list[str] = Field(default_factory=list)
    remaining_load: int = Field(..., ge=0)
    previous_remaining_distance_km: float = Field(default=0.0, ge=0.0)
    current_leg_from_id: str | None = None
    current_leg_to_id: str | None = None
    current_leg_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    departure_depot_id: str | None = None
    elapsed_seconds_on_leg: float | None = Field(default=None, ge=0.0)
    remaining_dwell_seconds: float | None = Field(default=None, ge=0.0)
    route_departure_seconds: int | None = Field(default=None, ge=0)
    remaining_ev_range: float | None = Field(default=None, ge=0.0)
    powertrain: Literal["conventional", "ev"] | None = None
    available_range_km: float | None = Field(default=None, ge=0.0)
    reserve_range_km: float | None = Field(default=None, ge=0.0)
    distance_already_travelled_km: float | None = Field(default=None, ge=0.0)


class SimulationDisruptionRequest(BaseModel):
    instance: RoutingInstance
    disruption_type: DisruptionType
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    affected_vehicle_id: str | None = None
    cancelled_customer_id: str | None = None
    new_customer: Customer | None = None
    allow_rescue_pickup: bool = False
    add_reserve_truck_at_depot: str | None = None
    require_complete_snapshot: bool = False
    blocked_from_id: str | None = None
    blocked_to_id: str | None = None
    block_reverse_direction: bool = False
    delay_from_id: str | None = None
    delay_to_id: str | None = None
    delay_reverse_direction: bool = False
    delay_minutes: float | None = Field(default=None, gt=0.0, le=1440.0)
    assumed_speed_kmh: float = Field(default=40.0, gt=0.0, le=150.0)
    dispatch_start_minutes: int | None = Field(default=None, ge=0)
    dwell_seconds: int = Field(default=120, ge=0, le=3600)
    schedule_origin_seconds: int | None = Field(default=None, ge=0)
    time_limit_seconds: float = Field(default=3.0, ge=0.5, le=30.0)
    vehicles: list[SimulationVehicleSnapshot] = Field(..., min_length=1)


class RevisedActiveRoute(BaseModel):
    leg_distances: list[float] = Field(default_factory=list)
    leg_durations_seconds: list[float] | None = None
    vehicle_id: str
    depot_id: str
    start_x: float
    start_y: float
    completed_stops_preserved: list[str] = Field(default_factory=list)
    ordered_pending_stops: list[str] = Field(default_factory=list)
    remaining_distance: float
    remaining_duration_seconds: float | None = None
    remaining_load_after_pickup: int
    requires_rescue_pickup_at: str | None = None
    committed_leg_from_id: str | None = None
    committed_leg_to_id: str | None = None
    committed_leg_remaining_distance: float | None = None
    committed_leg_remaining_duration_seconds: float | None = None
    stop_schedules: list[StopSchedule] | None = None
    previous_route_completion_seconds: float | None = None
    route_completion_seconds: float | None = None
    route_changed: bool = False
    projected_return_range_km: float | None = None


class SimulationDisruptionResponse(BaseModel):
    disruption_type: DisruptionType
    feasibility_status: FeasibilityStatus
    failure_reason: FailureReason | None = None
    cargo_handling_mode: str
    elapsed_seconds_preserved: float
    snapshot_decision_clock_seconds: float | None = None
    previous_remaining_distance: float
    revised_remaining_distance: float | None = None
    additional_distance: float | None = None
    additional_travel_time_seconds: float | None = None
    previous_completion_seconds: float | None = None
    revised_completion_seconds: float | None = None
    completion_time_delta_seconds: float | None = None
    affected_customers: list[str] = Field(default_factory=list)
    reassigned_customers: list[str] = Field(default_factory=list)
    manual_recovery_customers: list[str] = Field(default_factory=list)
    preserved_completed_customers: list[str] = Field(default_factory=list)
    changed_vehicles: list[str] = Field(default_factory=list)
    changed_stops: list[str] = Field(default_factory=list)
    blocked_edges: list[dict[str, str]] = Field(default_factory=list)
    committed_legs_preserved: list[dict[str, str]] = Field(default_factory=list)
    late_stops: list[dict[str, object]] = Field(default_factory=list)
    delay_minutes_applied: float | None = None
    time_window_checked: bool = False
    route_unchanged: bool = False
    recovery_options: list[str] = Field(default_factory=list)
    additional_vehicles_required: int = 0
    capacity_shortfall: int = 0
    revised_routes: list[RevisedActiveRoute] = Field(default_factory=list)
    distance_unit: str
    routing_source: str | None = None
    source_label: str | None = None
    matrix_id: str | None = None
    cost_basis_matched: bool = True
    savings_comparison_disabled: bool = False
    message: str
    warnings: list[str] = Field(default_factory=list)
