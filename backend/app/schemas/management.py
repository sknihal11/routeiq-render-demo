"""Pydantic request and response schemas for RouteIQ 2.0 Phase 4 fleet management."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models import DeliveryPriority, DistanceMode, OptimizationResult, RoutingInstance

VehicleStatus = Literal["available", "unavailable", "maintenance"]
DeliveryStatus = Literal["pending", "assigned", "delivered"]
PowertrainType = Literal["conventional", "ev"]


def _normalize_powertrain(value: object) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "conventional"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"conventional", "ev"}:
            return norm
    raise ValueError(f"Powertrain must be 'conventional' or 'ev', got {value!r}.")


def _validate_ev_range(
    powertrain: str,
    available_range_km: float | None,
    reserve_range_km: float,
) -> None:
    if isinstance(reserve_range_km, bool) or not math.isfinite(reserve_range_km) or reserve_range_km < 0:
        raise ValueError("reserve_range_km must be a finite non-negative number.")
    if powertrain == "ev":
        if (
            available_range_km is None
            or isinstance(available_range_km, bool)
            or not math.isfinite(available_range_km)
            or available_range_km <= 0
        ):
            raise ValueError("EV vehicles require a finite positive available_range_km.")
        if reserve_range_km >= available_range_km:
            raise ValueError(
                f"EV reserve_range_km ({reserve_range_km}) must be strictly smaller than "
                f"available_range_km ({available_range_km})."
            )
    elif available_range_km is not None:
        if isinstance(available_range_km, bool) or not math.isfinite(available_range_km) or available_range_km <= 0:
            raise ValueError("available_range_km must be a finite positive number when provided.")


def _normalize_priority(value: object) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "mandatory"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"mandatory", "high", "standard"}:
            return norm
    raise ValueError(f"Priority must be 'mandatory', 'high', or 'standard', got {value!r}.")


def _check_finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}.")
    return float(value)


def _check_mode_coords(mode: DistanceMode, x: float, y: float) -> None:
    if mode == "road_network":
        if not (-90.0 <= y <= 90.0):
            raise ValueError(f"Latitude (y={y}) must be between -90 and 90 for road_network mode.")
        if not (-180.0 <= x <= 180.0):
            raise ValueError(f"Longitude (x={x}) must be between -180 and 180 for road_network mode.")


class DepotCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=160)
    x: float = Field(..., description="Longitude (road_network) or X coordinate.")
    y: float = Field(..., description="Latitude (road_network) or Y coordinate.")
    coordinate_mode: DistanceMode = "road_network"
    address: str = Field(default="", max_length=255)
    is_active: bool = True

    @field_validator("x", "y")
    @classmethod
    def check_finite_coord(cls, v: float, info) -> float:
        return _check_finite(v, f"Depot {info.field_name}")

    @model_validator(mode="after")
    def check_bounds(self) -> DepotCreate:
        _check_mode_coords(self.coordinate_mode, self.x, self.y)
        return self


class DepotUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=160)
    x: float | None = None
    y: float | None = None
    coordinate_mode: DistanceMode | None = None
    address: str | None = Field(default=None, max_length=255)
    is_active: bool | None = None

    @field_validator("x", "y")
    @classmethod
    def check_finite_coord(cls, v: float | None, info) -> float | None:
        if v is None:
            return None
        return _check_finite(v, f"Depot {info.field_name}")


class DepotResponse(BaseModel):
    id: str
    name: str
    x: float
    y: float
    coordinate_mode: DistanceMode
    address: str
    is_active: bool
    assigned_vehicle_count: int = 0
    available_vehicle_count: int = 0
    total_capacity: int = 0
    available_capacity: int = 0


class VehicleCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=64)
    vehicle_number: str = Field(..., min_length=1, max_length=64)
    vehicle_type: str = Field(default="Box Truck", min_length=1, max_length=80)
    depot_id: str = Field(..., min_length=1, max_length=64)
    capacity: int = Field(..., gt=0)
    fuel_efficiency: float = Field(default=5.0, gt=0.0, description="Fuel efficiency in km/L.")
    cost_per_km: float = Field(default=20.0, ge=0.0, description="Operating cost in INR/km.")
    availability_status: VehicleStatus = "available"
    powertrain: PowertrainType = "conventional"
    available_range_km: float | None = Field(
        default=None,
        description="Optional driving range distance budget in km (required > 0 for EV).",
    )
    reserve_range_km: float = Field(
        default=0.0,
        ge=0.0,
        description="Minimum reserve range in km kept on return (must be < available_range_km for EV).",
    )

    @field_validator("powertrain", mode="before")
    @classmethod
    def check_powertrain(cls, v: object) -> str:
        return _normalize_powertrain(v)

    @field_validator("fuel_efficiency", "cost_per_km")
    @classmethod
    def check_finite_metric(cls, v: float, info) -> float:
        return _check_finite(v, info.field_name)

    @model_validator(mode="after")
    def check_ev_limits(self) -> VehicleCreate:
        _validate_ev_range(self.powertrain, self.available_range_km, self.reserve_range_km)
        return self


class VehicleUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    vehicle_number: str | None = Field(default=None, min_length=1, max_length=64)
    vehicle_type: str | None = Field(default=None, min_length=1, max_length=80)
    depot_id: str | None = Field(default=None, min_length=1, max_length=64)
    capacity: int | None = Field(default=None, gt=0)
    fuel_efficiency: float | None = Field(default=None, gt=0.0)
    cost_per_km: float | None = Field(default=None, ge=0.0)
    availability_status: VehicleStatus | None = None
    powertrain: PowertrainType | None = None
    available_range_km: float | None = None
    reserve_range_km: float | None = Field(default=None, ge=0.0)

    @field_validator("powertrain", mode="before")
    @classmethod
    def check_powertrain(cls, v: object) -> str | None:
        if v is None:
            return None
        return _normalize_powertrain(v)

    @field_validator("fuel_efficiency", "cost_per_km")
    @classmethod
    def check_finite_metric(cls, v: float | None, info) -> float | None:
        if v is None:
            return None
        return _check_finite(v, info.field_name)


class VehicleResponse(BaseModel):
    id: str
    vehicle_number: str
    vehicle_type: str
    depot_id: str
    depot_name: str | None = None
    depot_is_active: bool = True
    coordinate_mode: DistanceMode | None = None
    capacity: int
    fuel_efficiency: float
    cost_per_km: float
    availability_status: VehicleStatus
    powertrain: PowertrainType = "conventional"
    available_range_km: float | None = None
    reserve_range_km: float = 0.0
    usable_range_km: float | None = None


class CustomerCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=160)
    x: float = Field(..., description="Longitude (road_network) or X coordinate.")
    y: float = Field(..., description="Latitude (road_network) or Y coordinate.")
    coordinate_mode: DistanceMode = "road_network"
    address: str = Field(default="", max_length=255)
    demand: int = Field(..., gt=0)
    delivery_status: DeliveryStatus = "pending"
    priority: DeliveryPriority = "mandatory"

    @field_validator("priority", mode="before")
    @classmethod
    def check_priority(cls, v: object) -> str:
        return _normalize_priority(v)

    @field_validator("x", "y")
    @classmethod
    def check_finite_coord(cls, v: float, info) -> float:
        return _check_finite(v, f"Customer {info.field_name}")

    @model_validator(mode="after")
    def check_bounds(self) -> CustomerCreate:
        _check_mode_coords(self.coordinate_mode, self.x, self.y)
        return self


class CustomerUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=160)
    x: float | None = None
    y: float | None = None
    coordinate_mode: DistanceMode | None = None
    address: str | None = Field(default=None, max_length=255)
    demand: int | None = Field(default=None, gt=0)
    delivery_status: DeliveryStatus | None = None
    priority: DeliveryPriority | None = None

    @field_validator("priority", mode="before")
    @classmethod
    def check_priority(cls, v: object) -> str | None:
        if v is None:
            return None
        return _normalize_priority(v)

    @field_validator("x", "y")
    @classmethod
    def check_finite_coord(cls, v: float | None, info) -> float | None:
        if v is None:
            return None
        return _check_finite(v, f"Customer {info.field_name}")


class CustomerResponse(BaseModel):
    id: str
    name: str
    x: float
    y: float
    coordinate_mode: DistanceMode
    address: str
    demand: int
    delivery_status: DeliveryStatus
    priority: DeliveryPriority = "mandatory"


class CustomerBulkImportResponse(BaseModel):
    imported_count: int
    skipped_count: int
    errors: list[str] = Field(default_factory=list)
    customers: list[CustomerResponse] = Field(default_factory=list)


class ManagedOptimizeRequest(BaseModel):
    coordinate_mode: DistanceMode = "road_network"
    include_statuses: list[DeliveryStatus] = Field(default_factory=lambda: ["pending"])
    depot_ids: list[str] | None = None
    vehicle_ids: list[str] | None = None
    time_limit_seconds: float = Field(default=5.0, ge=1.0, le=30.0)
    allow_straight_line_fallback: bool = False
    include_route_geometry: bool = True
    allow_partial_dispatch: bool = False


class ManagedVehicleCostBreakdown(BaseModel):
    vehicle_id: str
    vehicle_number: str
    depot_id: str
    capacity: int
    distance: float
    fuel_efficiency: float
    cost_per_km: float
    estimated_fuel_liters: float | None = None
    estimated_cost_inr: float | None = None
    powertrain: PowertrainType = "conventional"
    available_range_km: float | None = None
    reserve_range_km: float = 0.0
    usable_range_km: float | None = None
    projected_return_range_km: float | None = None


class ManagedFleetSummary(BaseModel):
    active_depots_count: int
    inactive_depots_excluded: int
    available_vehicles_count: int
    unavailable_vehicles_excluded: int
    total_available_capacity: int
    used_vehicles_count: int
    total_used_capacity: int
    customer_count: int
    total_demand: int
    estimated_total_fuel_liters: float | None = None
    estimated_total_cost_inr: float | None = None
    vehicle_capacities: dict[str, int] = Field(default_factory=dict)
    vehicle_cost_breakdown: list[ManagedVehicleCostBreakdown] = Field(default_factory=list)
    is_partial_plan: bool = False
    unassigned_count: int = 0
    unmet_demand: int = 0


class ManagedOptimizationResponse(BaseModel):
    instance: RoutingInstance
    result: OptimizationResult
    fleet_summary: ManagedFleetSummary
