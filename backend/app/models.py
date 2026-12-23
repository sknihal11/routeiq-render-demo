"""Pydantic domain models for RouteIQ multi-depot CVRP instances."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DistanceMode = Literal["benchmark", "planar_km", "road_network"]
DeliveryPriority = Literal["mandatory", "high", "standard"]


def _validate_non_empty_id(value: str, field_name: str = "id") -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return stripped


def _validate_finite_float(value: float, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, not a boolean.")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    return float(value)


def _validate_strict_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.")
    if value <= 0:
        raise ValueError(f"{field_name} must be greater than zero, got {value}.")
    return value


class Depot(BaseModel):
    """Represents a distribution depot with zero demand."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id: str = Field(..., min_length=1, description="Unique depot identifier.")
    name: str | None = Field(default=None, description="Optional human-readable depot name.")
    x: float = Field(..., description="X coordinate (longitude in road_network mode).")
    y: float = Field(..., description="Y coordinate (latitude in road_network mode).")
    demand: Literal[0] = Field(default=0, description="Depot demand (always 0).")
    operating_hours_start: int | None = Field(
        default=None,
        ge=0,
        description="Optional depot opening time in minutes since midnight.",
    )
    operating_hours_end: int | None = Field(
        default=None,
        ge=0,
        description="Optional depot closing time in minutes since midnight.",
    )

    @model_validator(mode="after")
    def check_operating_hours(self) -> Depot:
        if (
            self.operating_hours_start is not None
            and self.operating_hours_end is not None
            and self.operating_hours_start > self.operating_hours_end
        ):
            raise ValueError(
                f"Depot '{self.id}' operating_hours_start ({self.operating_hours_start}) "
                f"cannot exceed operating_hours_end ({self.operating_hours_end})."
            )
        return self

    @field_validator("id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_non_empty_id(value, "Depot id")

    @field_validator("x", "y")
    @classmethod
    def check_coordinate(cls, value: float, info) -> float:
        return _validate_finite_float(value, f"Depot {info.field_name}")

    @field_validator("demand", mode="before")
    @classmethod
    def check_demand(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            raise ValueError(f"Depot demand must always be 0, got {value!r}.")
        return value


class Customer(BaseModel):
    """Represents a delivery customer with strictly positive integer demand."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id: str = Field(..., min_length=1, description="Unique customer identifier.")
    name: str | None = Field(default=None, description="Optional human-readable customer name.")
    x: float = Field(..., description="X coordinate (longitude in road_network mode).")
    y: float = Field(..., description="Y coordinate (latitude in road_network mode).")
    demand: int = Field(..., gt=0, description="Positive integer delivery demand.")
    delivery_window_start: int | None = Field(
        default=None,
        ge=0,
        description="Optional earliest delivery arrival in minutes since midnight.",
    )
    delivery_window_end: int | None = Field(
        default=None,
        ge=0,
        description="Optional latest delivery arrival in minutes since midnight.",
    )
    service_duration_minutes: int = Field(
        default=0,
        ge=0,
        description="Optional service/unloading duration at stop in minutes.",
    )
    priority: DeliveryPriority = Field(
        default="mandatory",
        description="Delivery priority ('mandatory', 'high', or 'standard'). Defaults to 'mandatory' for strict full coverage.",
    )

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, value: object) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            return "mandatory"
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in {"mandatory", "high", "standard"}:
                return norm
        raise ValueError(f"priority must be 'mandatory', 'high', or 'standard', got {value!r}.")

    @model_validator(mode="after")
    def check_delivery_window(self) -> Customer:
        if (
            self.delivery_window_start is not None
            and self.delivery_window_end is not None
            and self.delivery_window_start > self.delivery_window_end
        ):
            raise ValueError(
                f"Customer '{self.id}' delivery_window_start ({self.delivery_window_start}) "
                f"cannot exceed delivery_window_end ({self.delivery_window_end})."
            )
        return self

    @field_validator("id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_non_empty_id(value, "Customer id")

    @field_validator("x", "y")
    @classmethod
    def check_coordinate(cls, value: float, info) -> float:
        return _validate_finite_float(value, f"Customer {info.field_name}")

    @field_validator("demand", mode="before")
    @classmethod
    def check_demand(cls, value: object) -> int:
        return _validate_strict_positive_int(value, "Customer demand")  # type: ignore[arg-type]


class RoutingInstance(BaseModel):
    """Validated multi-depot CVRP problem instance."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    name: str = Field(..., min_length=1, description="Dataset or instance name.")
    depots: list[Depot] = Field(..., min_length=1, description="Available depots.")
    customers: list[Customer] = Field(..., min_length=1, description="Customers to serve.")
    vehicle_capacity: int = Field(..., gt=0, description="Uniform vehicle capacity.")
    distance_mode: DistanceMode = Field(
        default="planar_km",
        description="Distance calculation mode: 'benchmark', 'planar_km', or 'road_network'.",
    )
    dispatch_start_minutes: int | None = Field(
        default=None,
        ge=0,
        description="Optional fleet dispatch start time in minutes since midnight (e.g., 480 = 08:00).",
    )

    @property
    def has_schedule(self) -> bool:
        return (self.dispatch_start_minutes is not None
                or any(d.operating_hours_start is not None or d.operating_hours_end is not None
                       for d in self.depots)
                or any(c.delivery_window_start is not None or c.delivery_window_end is not None
                       or c.service_duration_minutes for c in self.customers))

    @field_validator("name")
    @classmethod
    def check_name(cls, value: str) -> str:
        return _validate_non_empty_id(value, "Instance name")

    @field_validator("vehicle_capacity", mode="before")
    @classmethod
    def check_capacity(cls, value: object) -> int:
        return _validate_strict_positive_int(value, "vehicle_capacity")  # type: ignore[arg-type]

    @model_validator(mode="after")
    def check_instance_integrity(self) -> RoutingInstance:
        seen_ids: dict[str, str] = {}
        errors: list[str] = []

        for depot in self.depots:
            if depot.id in seen_ids:
                errors.append(
                    f"Duplicate node ID '{depot.id}': already defined as {seen_ids[depot.id]}."
                )
            else:
                seen_ids[depot.id] = "depot"

            if self.distance_mode == "road_network":
                if not (-90.0 <= depot.y <= 90.0):
                    errors.append(
                        f"Depot '{depot.id}' latitude ({depot.y}) must be between -90 and 90."
                    )
                if not (-180.0 <= depot.x <= 180.0):
                    errors.append(
                        f"Depot '{depot.id}' longitude ({depot.x}) must be between -180 and 180."
                    )

        for customer in self.customers:
            if customer.id in seen_ids:
                errors.append(
                    f"Duplicate node ID '{customer.id}': already defined as {seen_ids[customer.id]}."
                )
            else:
                seen_ids[customer.id] = "customer"

            if self.distance_mode == "road_network":
                if not (-90.0 <= customer.y <= 90.0):
                    errors.append(
                        f"Customer '{customer.id}' latitude ({customer.y}) must be between -90 and 90."
                    )
                if not (-180.0 <= customer.x <= 180.0):
                    errors.append(
                        f"Customer '{customer.id}' longitude ({customer.x}) must be between -180 and 180."
                    )

            if customer.demand > self.vehicle_capacity:
                errors.append(
                    f"Customer '{customer.id}' demand ({customer.demand}) exceeds "
                    f"vehicle capacity ({self.vehicle_capacity})."
                )

        if errors:
            raise ValueError("; ".join(errors))

        return self


class Vehicle(BaseModel):
    """Represents a delivery vehicle assigned to a depot."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    vehicle_id: str = Field(..., min_length=1, description="Unique vehicle identifier.")
    depot_id: str = Field(..., min_length=1, description="Assigned depot identifier.")
    capacity: int = Field(..., gt=0, description="Maximum vehicle load capacity.")

    @field_validator("vehicle_id", "depot_id")
    @classmethod
    def check_identifier(cls, value: str, info) -> str:
        return _validate_non_empty_id(value, info.field_name)

    @field_validator("capacity", mode="before")
    @classmethod
    def check_capacity(cls, value: object) -> int:
        return _validate_strict_positive_int(value, "Vehicle capacity")  # type: ignore[arg-type]


class StopSchedule(BaseModel):
    """Per-stop arrival, waiting, service, and departure timestamps (seconds since midnight)."""

    model_config = ConfigDict(frozen=True)

    stop_id: str = Field(..., min_length=1)
    role: Literal["depart_depot", "delivery", "return_depot"]
    arrival_seconds: int = Field(..., ge=0)
    window_start_seconds: int | None = Field(default=None, ge=0)
    window_end_seconds: int | None = Field(default=None, ge=0)
    waiting_seconds: int = Field(default=0, ge=0)
    service_seconds: int = Field(default=0, ge=0)
    departure_seconds: int = Field(..., ge=0)


class Route(BaseModel):
    """Represents a planned route executed by a single vehicle."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    vehicle_id: str = Field(..., min_length=1, description="Vehicle executing this route.")
    depot_id: str = Field(..., min_length=1, description="Origin and return depot ID.")
    ordered_stops: list[str] = Field(
        default_factory=list,
        description="Ordered sequence of visited stop IDs, including start and end depot.",
    )
    total_load: int = Field(..., ge=0, description="Total delivered demand on the route.")
    remaining_capacity: int = Field(
        default=0,
        ge=0,
        description="Unused vehicle capacity remaining after serving assigned customers.",
    )
    capacity: int | None = Field(
        default=None,
        gt=0,
        description="Individual vehicle capacity (populated in heterogeneous managed fleet mode).",
    )
    total_distance: float = Field(..., ge=0.0, description="Total travel distance in instance units.")
    utilization_percentage: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Vehicle capacity utilization percentage (0-100).",
    )
    leg_distances: list[float] = Field(
        default_factory=list,
        description="Individual travel distances for each consecutive leg in ordered_stops.",
    )
    total_duration_seconds: float | None = Field(
        default=None,
        ge=0.0,
        description="Estimated total driving duration in seconds (road_network mode when available).",
    )
    leg_durations_seconds: list[float] | None = Field(
        default=None,
        description="Estimated driving durations per leg in seconds (road_network mode when available).",
    )
    geometry: list[list[float]] | None = Field(
        default=None,
        description="Ordered [latitude, longitude] polyline vertices for map display.",
    )
    geometry_source: str | None = Field(
        default=None,
        description="Source of polyline geometry: 'osrm', 'bundled_cache', or 'straight_line_fallback'.",
    )
    stop_schedules: list[StopSchedule] | None = Field(
        default=None,
        description="Per-stop VRPTW schedule timestamps when time-window optimization is used.",
    )
    route_completion_seconds: int | None = Field(
        default=None,
        ge=0,
        description="Expected return-to-depot completion time in seconds since midnight.",
    )
    total_waiting_seconds: int | None = Field(
        default=None,
        ge=0,
        description="Total vehicle waiting time before customer delivery windows open (seconds).",
    )
    total_service_seconds: int | None = Field(
        default=None,
        ge=0,
        description="Total unloading/service duration across route stops (seconds).",
    )
    powertrain: Literal["conventional", "ev"] | None = Field(
        default=None,
        description="Vehicle powertrain in managed fleet mode ('conventional' or 'ev').",
    )
    available_range_km: float | None = Field(
        default=None,
        ge=0.0,
        description="EV distance-budget range at dispatch (km; not battery physics).",
    )
    reserve_range_km: float | None = Field(
        default=None,
        ge=0.0,
        description="EV minimum reserve range preserved on return (km).",
    )
    usable_range_km: float | None = Field(
        default=None,
        ge=0.0,
        description="EV usable distance budget = available_range_km - reserve_range_km.",
    )
    projected_return_range_km: float | None = Field(
        default=None,
        description="Projected EV remaining range upon returning to home depot (km).",
    )

    @field_validator("vehicle_id", "depot_id")
    @classmethod
    def check_identifier(cls, value: str, info) -> str:
        return _validate_non_empty_id(value, info.field_name)

    @field_validator("total_distance", "utilization_percentage")
    @classmethod
    def check_finite_metric(cls, value: float, info) -> float:
        return _validate_finite_float(value, info.field_name)

    @field_validator("leg_distances")
    @classmethod
    def check_leg_distances(cls, value: list[float]) -> list[float]:
        for idx, leg in enumerate(value):
            leg_val = _validate_finite_float(leg, f"leg_distances[{idx}]")
            if leg_val < 0:
                raise ValueError(f"leg_distances[{idx}] must be non-negative, got {leg_val}.")
        return [float(leg) for leg in value]

    @field_validator("total_load", "remaining_capacity", mode="before")
    @classmethod
    def check_non_negative_int(cls, value: object, info) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{info.field_name} must be a non-negative integer, got {value!r}.")
        return value


class CandidateSolution(BaseModel):
    """Represents a complete routing solution generated by a single algorithm."""

    model_config = ConfigDict(frozen=True)

    algorithm: str = Field(..., min_length=1, description="Algorithm that generated this candidate.")
    routes: list[Route] = Field(default_factory=list, description="Active non-empty vehicle routes.")
    total_distance: float = Field(..., ge=0.0, description="Total distance in display unit.")
    total_distance_raw: int = Field(
        ...,
        ge=0,
        description="Exact total distance in integer matrix units (meters or benchmark_units).",
    )
    total_trucks: int = Field(..., ge=0, description="Number of active vehicles used.")
    total_demand: int = Field(..., ge=0, description="Total customer demand served.")
    fleet_utilization_percentage: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Average fleet capacity utilization percentage.",
    )
    distance_unit: str = Field(..., min_length=1, description="Display distance unit ('km' or 'benchmark_units').")
    customer_depot_assignments: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping from customer_id to serving depot_id.",
    )
    total_duration_seconds: float | None = Field(
        default=None,
        ge=0.0,
        description="Estimated total fleet driving duration in seconds (road_network mode when available).",
    )
    routing_source: str | None = Field(
        default=None,
        description="Distance matrix source for road_network mode ('osrm', 'bundled_cache', 'haversine_fallback').",
    )
    matrix_id: str | None = Field(
        default=None,
        description="Deterministic hash identifying the exact immutable distance matrix used to score this plan.",
    )


class ValidationResult(BaseModel):
    """Detailed independent validation report for a routing solution."""

    model_config = ConfigDict(frozen=True)

    is_valid: bool = Field(..., description="True when zero constraint violations exist.")
    errors: list[str] = Field(default_factory=list, description="Human-readable violation messages.")
    violation_count: int = Field(..., ge=0, description="Total number of violations detected.")
    missing_customers: list[str] = Field(default_factory=list)
    duplicate_customers: list[str] = Field(default_factory=list)
    unknown_customers: list[str] = Field(default_factory=list)
    overloaded_vehicles: list[str] = Field(default_factory=list)
    invalid_depot_returns: list[str] = Field(default_factory=list)
    invalid_intermediate_depots: list[str] = Field(default_factory=list)
    load_mismatches: list[str] = Field(default_factory=list)
    distance_mismatches: list[str] = Field(default_factory=list)
    duplicate_vehicle_ids: list[str] = Field(default_factory=list)
    expected_total_demand: int = Field(..., ge=0)
    actual_total_demand: int = Field(..., ge=0)


class OptimizationMetrics(BaseModel):
    """Performance and comparison metrics between baseline and selected solutions."""

    model_config = ConfigDict(frozen=True)

    baseline_distance: float = Field(..., ge=0.0)
    total_distance: float = Field(..., ge=0.0)
    distance_saved: float = Field(..., ge=0.0)
    percentage_distance_improvement: float = Field(..., ge=0.0)
    baseline_trucks: int = Field(..., ge=0)
    total_trucks: int = Field(..., ge=0)
    total_demand: int = Field(..., ge=0)
    average_fleet_utilization_percentage: float = Field(..., ge=0.0, le=100.0)
    individual_truck_utilization: dict[str, float] = Field(default_factory=dict)
    individual_route_distance: dict[str, float] = Field(default_factory=dict)
    execution_time_ms: float = Field(..., ge=0.0)
    customers_reassigned_between_depots: int = Field(..., ge=0)
    reassigned_customer_ids: list[str] = Field(default_factory=list)
    constraint_violations: int = Field(..., ge=0)
    baseline_duration_seconds: float | None = Field(default=None, ge=0.0)
    total_duration_seconds: float | None = Field(default=None, ge=0.0)
    duration_saved_seconds: float | None = Field(default=None)


class CandidateSummary(BaseModel):
    """Measured comparison summary for a single sequential optimization stage."""

    model_config = ConfigDict(frozen=True)

    algorithm: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    stage_order: int = Field(..., ge=1)
    execution_mode: str = Field(
        default="sequential",
        description="Stages run sequentially with warm-start dependencies.",
    )
    warm_started_from: str | None = Field(
        default=None,
        description="Upstream stage algorithm used as initial solution, if any.",
    )
    total_distance: float | None = Field(default=None, ge=0.0)
    total_distance_raw: int | None = Field(default=None, ge=0)
    total_trucks: int | None = Field(default=None, ge=0)
    fleet_utilization_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    distance_unit: str = Field(..., min_length=1)
    execution_time_ms: float | None = Field(default=None, ge=0.0)
    distance_improvement_pct: float | None = Field(
        default=None,
        description="Percentage distance reduction vs baseline (negative if longer).",
    )
    is_valid: bool
    violation_count: int | None = Field(default=None, ge=0)
    status: str = Field(default="VALID")
    is_selected: bool = False


class UnassignedOrder(BaseModel):
    """Order left unassigned under an explicitly permitted partial managed-fleet dispatch."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str | None = None
    demand: int = Field(..., gt=0)
    priority: DeliveryPriority
    reason: str


class PartialPlanSummary(BaseModel):
    """Summary of priority-aware partial coverage (penalty weights kept separate from physical distance)."""

    model_config = ConfigDict(frozen=True)

    served_customer_count: int = Field(..., ge=0)
    total_customer_count: int = Field(..., ge=0)
    served_demand: int = Field(..., ge=0)
    unmet_demand: int = Field(..., ge=0)
    total_demand: int = Field(..., ge=0)
    mandatory_total: int = Field(..., ge=0)
    mandatory_served: int = Field(..., ge=0)
    high_total: int = Field(..., ge=0)
    high_served: int = Field(..., ge=0)
    high_unassigned: int = Field(..., ge=0)
    standard_total: int = Field(..., ge=0)
    standard_served: int = Field(..., ge=0)
    standard_unassigned: int = Field(..., ge=0)
    unassigned_orders: list[UnassignedOrder] = Field(default_factory=list)
    solver_penalty_cost: int | None = Field(
        default=None,
        ge=0,
        description="Internal priority penalty units only — NEVER mixed into physical travel distance.",
    )
    weight_mode: Literal["hierarchical_penalty", "staged_lexicographic"]
    weight_proof: str
    coverage_is_proven_optimal: bool = False
    recovery_options: list[str] = Field(default_factory=list)


class OptimizationResult(BaseModel):
    """Complete output returned by the hybrid multi-depot CVRP optimizer."""

    model_config = ConfigDict(frozen=True)

    instance_name: str = Field(..., min_length=1)
    distance_mode: DistanceMode
    distance_unit: str = Field(..., min_length=1)
    baseline: CandidateSolution
    optimized: CandidateSolution
    metrics: OptimizationMetrics
    validation: ValidationResult
    selected_algorithm: str = Field(..., min_length=1)
    execution_time_ms: float = Field(..., ge=0.0)
    solver_status: str = Field(..., min_length=1)
    warnings: list[str] = Field(default_factory=list)
    candidate_summaries: list[dict[str, object]] = Field(default_factory=list)
    routing_source: str | None = Field(
        default=None,
        description="Source used for road_network matrix ('osrm', 'bundled_cache', 'haversine_fallback').",
    )
    source_label: str | None = Field(
        default=None,
        description="Compact user-facing cost source label ('Road network', 'Cached road network', 'Straight-line estimate', 'IFAC units').",
    )
    matrix_id: str | None = Field(
        default=None,
        description="Deterministic hash of the immutable matrix used across baseline, local search, OR-Tools, and validation.",
    )
    routing_fallback_used: bool = Field(
        default=False,
        description="True when straight-line Haversine fallback replaced unavailable road distances.",
    )
    geometry_available: bool = Field(
        default=False,
        description="True when road-following polyline geometry was attached for route display.",
    )
    geometry_source: str | None = Field(
        default=None,
        description="Source of attached route geometry ('osrm', 'bundled_cache', 'straight_line_fallback', or 'partial').",
    )
    is_partial_plan: bool = Field(
        default=False,
        description="True only when managed fleet partial dispatch was explicitly enabled and orders remain unassigned.",
    )
    partial_plan_summary: PartialPlanSummary | None = Field(
        default=None,
        description="Breakdown of served vs unassigned orders, priorities, reasons, and separated penalty metadata.",
    )


ScenarioType = Literal["vehicle_unavailable", "new_delivery"]
ScenarioStatus = Literal[
    "feasible",
    "insufficient_capacity",
    "solver_timeout",
    "no_feasible_solution_found",
]


class ScenarioResult(BaseModel):
    """Result of a stateless pre-dispatch disruption or new-delivery replanning run."""

    model_config = ConfigDict(frozen=True)

    scenario_type: ScenarioType
    scenario_status: ScenarioStatus
    original_plan: CandidateSolution
    revised_plan: CandidateSolution | None = None
    revised_instance: RoutingInstance | None = Field(
        default=None,
        description="Updated instance (includes new customer for new_delivery scenarios).",
    )
    affected_customers: list[str] = Field(default_factory=list)
    reassigned_customers: list[str] = Field(default_factory=list)
    changed_vehicle_ids: list[str] = Field(default_factory=list)
    unavailable_vehicle_id: str | None = None
    reserve_truck_depot_id: str | None = None
    new_customer_id: str | None = None
    additional_distance: float | None = None
    additional_distance_raw: int | None = None
    truck_count_change: int = 0
    utilization_change: float = 0.0
    total_demand: int = Field(..., ge=0)
    remaining_fleet_capacity: int = Field(..., ge=0)
    capacity_shortfall: int = Field(..., ge=0)
    min_additional_capacity_required: int = Field(..., ge=0)
    delivery_coverage: str
    validation_results: ValidationResult | None = None
    execution_time_ms: float = Field(..., ge=0.0)
    message: str
    warnings: list[str] = Field(default_factory=list)
    routing_source: str | None = None
    original_routing_source: str | None = None
    source_label: str | None = None
    matrix_id: str | None = None
    cost_basis_matched: bool = True
