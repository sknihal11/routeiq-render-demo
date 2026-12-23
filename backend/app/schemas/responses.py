"""Pydantic response schemas for RouteIQ API endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.models import DistanceMode, RoutingInstance


class HealthResponse(BaseModel):
    """Health check metadata response."""

    status: Literal["healthy"] = "healthy"
    application: str = "RouteIQ"
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    """Consistent error envelope returned across all API error responses."""

    error: str = Field(..., description="Machine-readable error code.")
    message: str = Field(..., description="Human-readable summary of the error.")
    details: list[str] = Field(
        default_factory=list,
        description="Optional specific validation or error details.",
    )


class SampleDatasetInfo(BaseModel):
    """Metadata describing a registered built-in dataset."""

    name: str = Field(..., description="Registered dataset identifier used in path parameter.")
    filename: str = Field(..., description="Source dataset filename.")
    category: Literal["sample", "benchmark"] = Field(..., description="Dataset category.")
    depot_count: int = Field(..., ge=1)
    customer_count: int = Field(..., ge=1)
    total_demand: int = Field(..., ge=1)
    recommended_vehicle_capacity: int = Field(..., ge=1)
    distance_mode: DistanceMode
    description: str = Field(..., description="Short summary of dataset characteristics.")


class SampleDatasetsListResponse(BaseModel):
    """Response wrapper listing available registered datasets."""

    datasets: list[SampleDatasetInfo]


class DatasetSummary(BaseModel):
    """Summary statistics computed for a parsed RoutingInstance."""

    name: str
    depot_count: int = Field(..., ge=1)
    customer_count: int = Field(..., ge=1)
    total_demand: int = Field(..., ge=1)
    vehicle_capacity: int = Field(..., ge=1)
    distance_mode: DistanceMode
    distance_unit: str
    theoretical_minimum_trucks: int = Field(
        ...,
        ge=1,
        description="Lower bound ceil(total_demand / vehicle_capacity); not a guaranteed truck count.",
    )
    theoretical_minimum_trucks_note: str = (
        "Lower bound only: ceil(total_demand / vehicle_capacity). "
        "Actual required trucks may be higher due to routing geometry and capacity packing."
    )


class DatasetLoadResponse(BaseModel):
    """Normalized dataset payload with summary metadata."""

    instance: RoutingInstance
    summary: DatasetSummary
    warnings: list[str] = Field(default_factory=list)


class DatasetValidationResponse(BaseModel):
    """Structured validation result returned by POST /api/datasets/validate."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    depot_count: int = Field(..., ge=0)
    customer_count: int = Field(..., ge=0)
    total_demand: int = Field(..., ge=0)
    vehicle_capacity: int | None = Field(default=None)
    theoretical_minimum_trucks: int = Field(
        ...,
        ge=0,
        description="Lower bound ceil(total_demand / vehicle_capacity) when valid, else 0.",
    )
    theoretical_minimum_trucks_note: str = (
        "Lower bound only: ceil(total_demand / vehicle_capacity). "
        "Actual required trucks may be higher due to routing geometry and capacity packing."
    )
