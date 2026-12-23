"""SQLAlchemy ORM models for persistent depots, vehicles, and customers."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SeedMeta(Base):
    """Tracks one-time demo seed execution so deletions are never recreated."""

    __tablename__ = "seed_meta"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DepotRecord(Base):
    """Persistent distribution depot."""

    __tablename__ = "depots"
    __table_args__ = (
        CheckConstraint(
            "coordinate_mode IN ('road_network', 'planar_km', 'benchmark')",
            name="ck_depots_coord_mode",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)
    coordinate_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="road_network")
    address: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    vehicles: Mapped[list[VehicleRecord]] = relationship(
        "VehicleRecord",
        back_populates="depot",
        passive_deletes=True,
    )


class VehicleRecord(Base):
    """Persistent fleet vehicle assigned to a home depot."""

    __tablename__ = "vehicles"
    __table_args__ = (
        CheckConstraint("capacity > 0", name="ck_vehicles_capacity_pos"),
        CheckConstraint("fuel_efficiency > 0", name="ck_vehicles_fuel_eff_pos"),
        CheckConstraint("cost_per_km >= 0", name="ck_vehicles_cost_nonneg"),
        CheckConstraint(
            "availability_status IN ('available', 'unavailable', 'maintenance')",
            name="ck_vehicles_status",
        ),
        CheckConstraint(
            "powertrain IN ('conventional', 'ev')",
            name="ck_vehicles_powertrain",
        ),
        CheckConstraint("reserve_range_km >= 0", name="ck_vehicles_reserve_nonneg"),
        CheckConstraint(
            "available_range_km IS NULL OR available_range_km > 0",
            name="ck_vehicles_range_pos",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    vehicle_number: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    vehicle_type: Mapped[str] = mapped_column(String(80), nullable=False, default="Box Truck")
    depot_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("depots.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    fuel_efficiency: Mapped[float] = mapped_column(Float, nullable=False, default=5.0)
    cost_per_km: Mapped[float] = mapped_column(Float, nullable=False, default=20.0)
    availability_status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="available"
    )
    powertrain: Mapped[str] = mapped_column(String(20), nullable=False, default="conventional")
    available_range_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    reserve_range_km: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    depot: Mapped[DepotRecord] = relationship("DepotRecord", back_populates="vehicles")


class CustomerRecord(Base):
    """Persistent delivery customer/order."""

    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint(
            "coordinate_mode IN ('road_network', 'planar_km', 'benchmark')",
            name="ck_customers_coord_mode",
        ),
        CheckConstraint("demand > 0", name="ck_customers_demand_pos"),
        CheckConstraint(
            "delivery_status IN ('pending', 'assigned', 'delivered')",
            name="ck_customers_status",
        ),
        CheckConstraint(
            "priority IN ('mandatory', 'high', 'standard')",
            name="ck_customers_priority",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)
    coordinate_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="road_network")
    address: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    demand: Mapped[int] = mapped_column(Integer, nullable=False)
    delivery_status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    priority: Mapped[str] = mapped_column(String(16), nullable=False, default="mandatory")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class OptimizationRunRecord(Base):
    """Persistent immutable snapshot of a completed optimization run."""

    __tablename__ = "optimization_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    dataset_name: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    planning_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="sample")
    distance_mode: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    distance_unit: Mapped[str] = mapped_column(String(24), nullable=False)
    depot_count: Mapped[int] = mapped_column(Integer, nullable=False)
    customer_count: Mapped[int] = mapped_column(Integer, nullable=False)
    vehicle_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    baseline_distance: Mapped[float] = mapped_column(Float, nullable=False)
    optimized_distance: Mapped[float] = mapped_column(Float, nullable=False)
    distance_saved: Mapped[float] = mapped_column(Float, nullable=False)
    percentage_improvement: Mapped[float] = mapped_column(Float, nullable=False)
    active_trucks: Mapped[int] = mapped_column(Integer, nullable=False)
    utilization_percentage: Mapped[float] = mapped_column(Float, nullable=False)
    selected_algorithm: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    execution_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    is_valid: Mapped[bool] = mapped_column(Boolean, nullable=False)
    violation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    input_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    result_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    fleet_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class DriverTripRecord(Base):
    """Persistent real driver execution trip linked to an immutable optimization run."""

    __tablename__ = "driver_trips"
    __table_args__ = (
        CheckConstraint(
            "status IN ('not_started', 'in_progress', 'returning', 'completed')",
            name="ck_driver_trips_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("optimization_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_name: Mapped[str] = mapped_column(String(160), nullable=False)
    vehicle_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    depot_id: Mapped[str] = mapped_column(String(64), nullable=False)
    distance_mode: Mapped[str] = mapped_column(String(24), nullable=False)
    distance_unit: Mapped[str] = mapped_column(String(24), nullable=False)
    total_distance: Mapped[float] = mapped_column(Float, nullable=False)
    initial_load: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    vehicle_capacity: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="not_started", index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    returning_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    stops: Mapped[list[DriverStopRecord]] = relationship(
        "DriverStopRecord",
        back_populates="trip",
        cascade="all, delete-orphan",
        order_by="DriverStopRecord.stop_sequence",
    )


class DriverStopRecord(Base):
    """Persistent delivery stop execution record inside a DriverTripRecord."""

    __tablename__ = "driver_stops"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'completed', 'issue')",
            name="ck_driver_stops_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    trip_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("driver_trips.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stop_sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False)
    customer_name: Mapped[str] = mapped_column(String(160), nullable=False, default="")
    address: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)
    demand: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    window_start_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    window_end_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    eta_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    issue_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    reported_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    trip: Mapped[DriverTripRecord] = relationship("DriverTripRecord", back_populates="stops")
