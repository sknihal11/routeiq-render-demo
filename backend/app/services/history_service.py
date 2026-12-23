"""Persistent optimization history storage and unit-safe business analytics service."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import OptimizationRunRecord
from app.models import OptimizationResult, RoutingInstance
from app.schemas.management import ManagedFleetSummary


def save_optimization_run(
    db: Session,
    *,
    instance: RoutingInstance,
    result: OptimizationResult,
    planning_mode: str,
    vehicle_config: dict[str, Any] | None = None,
    fleet_summary: ManagedFleetSummary | None = None,
) -> OptimizationRunRecord:
    """Persist an immutable snapshot of a completed optimization run."""
    run_id = f"RUN-{uuid.uuid4().hex[:10].upper()}"
    config_payload = vehicle_config or {
        "type": "homogeneous",
        "vehicle_capacity": instance.vehicle_capacity,
    }
    record = OptimizationRunRecord(
        id=run_id,
        created_at=datetime.now(timezone.utc),
        dataset_name=instance.name,
        planning_mode=planning_mode,
        distance_mode=result.distance_mode,
        distance_unit=result.distance_unit,
        depot_count=len(instance.depots),
        customer_count=len(instance.customers),
        vehicle_config_json=json.dumps(config_payload),
        baseline_distance=result.baseline.total_distance,
        optimized_distance=result.optimized.total_distance,
        distance_saved=result.metrics.distance_saved,
        percentage_improvement=result.metrics.percentage_distance_improvement,
        active_trucks=result.optimized.total_trucks,
        utilization_percentage=result.optimized.fleet_utilization_percentage,
        selected_algorithm=result.selected_algorithm,
        execution_time_ms=result.execution_time_ms,
        is_valid=result.validation.is_valid,
        violation_count=result.validation.violation_count,
        input_snapshot_json=instance.model_dump_json(),
        result_snapshot_json=result.model_dump_json(),
        fleet_summary_json=fleet_summary.model_dump_json() if fleet_summary is not None else None,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_optimization_runs(
    db: Session,
    *,
    search: str | None = None,
    dataset_name: str | None = None,
    algorithm: str | None = None,
    distance_mode: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[OptimizationRunRecord]:
    # List views need only scalar summaries, not every route and road polyline.
    from sqlalchemy.orm import defer
    q = db.query(OptimizationRunRecord).options(
        defer(OptimizationRunRecord.input_snapshot_json),
        defer(OptimizationRunRecord.result_snapshot_json),
        defer(OptimizationRunRecord.fleet_summary_json),
    )
    if dataset_name:
        q = q.filter(OptimizationRunRecord.dataset_name == dataset_name)
    if algorithm:
        q = q.filter(OptimizationRunRecord.selected_algorithm == algorithm)
    if distance_mode:
        q = q.filter(OptimizationRunRecord.distance_mode == distance_mode)

    rows = q.order_by(OptimizationRunRecord.created_at.desc()).all()

    if date_from:
        try:
            start_dt = datetime.fromisoformat(date_from).date()
            rows = [r for r in rows if r.created_at.date() >= start_dt]
        except ValueError:
            pass
    if date_to:
        try:
            end_dt = datetime.fromisoformat(date_to).date()
            rows = [r for r in rows if r.created_at.date() <= end_dt]
        except ValueError:
            pass
    if search and search.strip():
        needle = search.strip().lower()
        rows = [
            r
            for r in rows
            if needle in r.id.lower()
            or needle in r.dataset_name.lower()
            or needle in r.selected_algorithm.lower()
            or needle in r.planning_mode.lower()
        ]
    return rows


def serialize_run_summary(record: OptimizationRunRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "created_at": record.created_at.isoformat(),
        "dataset_name": record.dataset_name,
        "planning_mode": record.planning_mode,
        "distance_mode": record.distance_mode,
        "distance_unit": record.distance_unit,
        "depot_count": record.depot_count,
        "customer_count": record.customer_count,
        "vehicle_config": json.loads(record.vehicle_config_json or "{}"),
        "baseline_distance": record.baseline_distance,
        "optimized_distance": record.optimized_distance,
        "distance_saved": record.distance_saved,
        "percentage_improvement": record.percentage_improvement,
        "active_trucks": record.active_trucks,
        "utilization_percentage": record.utilization_percentage,
        "selected_algorithm": record.selected_algorithm,
        "execution_time_ms": record.execution_time_ms,
        "is_valid": record.is_valid,
        "violation_count": record.violation_count,
    }


def serialize_run_detail(record: OptimizationRunRecord) -> dict[str, Any]:
    return {
        **serialize_run_summary(record),
        "input_snapshot": json.loads(record.input_snapshot_json),
        "result_snapshot": json.loads(record.result_snapshot_json),
        "fleet_summary": json.loads(record.fleet_summary_json) if record.fleet_summary_json else None,
    }


def compute_business_analytics(
    runs: list[OptimizationRunRecord],
    *,
    distance_unit: str = "km",
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Aggregate ONLY runs sharing compatible units (never mixes km and benchmark_units)."""
    scoped = [r for r in runs if not dataset_name or r.dataset_name == dataset_name]
    compatible = [r for r in scoped if r.distance_unit == distance_unit]
    excluded = len(scoped) - len(compatible)

    # Order chronologically for trend charts.
    chronological = sorted(compatible, key=lambda r: r.created_at)
    total_runs = len(chronological)
    avg_pct = (
        round(sum(r.percentage_improvement for r in chronological) / total_runs, 2)
        if total_runs
        else 0.0
    )
    algo_freq = dict(Counter(r.selected_algorithm for r in chronological))

    datasets_available = sorted({r.dataset_name for r in runs})

    return {
        "compatible_unit": distance_unit,
        "dataset_filter": dataset_name,
        "datasets_available": datasets_available,
        "total_runs": total_runs,
        "incompatible_runs_excluded": excluded,
        "avg_percentage_savings": avg_pct,
        "algorithm_frequency": algo_freq,
        "runtime_trend": [
            {
                "run_id": r.id,
                "created_at": r.created_at.isoformat(),
                "dataset_name": r.dataset_name,
                "execution_time_ms": r.execution_time_ms,
                "customer_count": r.customer_count,
            }
            for r in chronological[-20:]
        ],
        "distance_reduction_series": [
            {
                "run_id": r.id,
                "created_at": r.created_at.isoformat(),
                "dataset_name": r.dataset_name,
                "baseline_distance": r.baseline_distance,
                "optimized_distance": r.optimized_distance,
                "distance_saved": r.distance_saved,
                "percentage_improvement": r.percentage_improvement,
                "distance_unit": r.distance_unit,
            }
            for r in chronological[-20:]
        ],
        "utilization_trend": [
            {
                "run_id": r.id,
                "created_at": r.created_at.isoformat(),
                "dataset_name": r.dataset_name,
                "utilization_percentage": r.utilization_percentage,
                "active_trucks": r.active_trucks,
            }
            for r in chronological[-20:]
        ],
        "comparative_rows": [serialize_run_summary(r) for r in reversed(chronological[-30:])],
        "disclaimer": (
            "Aggregates evaluated optimization runs sharing compatible distance units only. "
            "Repeated test runs do not represent actual operational business savings."
        ),
    }


def matching_runs(db: Session, instance: RoutingInstance):
    """Find verified snapshots for this input without trusting client-supplied fleet data."""
    rows = db.query(OptimizationRunRecord).filter_by(
        dataset_name=instance.name, distance_mode=instance.distance_mode, is_valid=True
    ).order_by(OptimizationRunRecord.created_at.desc())
    for row in rows.yield_per(10):
        if RoutingInstance.model_validate_json(row.input_snapshot_json) == instance:
            yield row, OptimizationResult.model_validate_json(row.result_snapshot_json)
