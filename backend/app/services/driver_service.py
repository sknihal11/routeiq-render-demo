"""Persistent driver trip execution, dispatcher aggregation, and non-destructive demo loading."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import (
    CustomerRecord,
    DepotRecord,
    DriverStopRecord,
    DriverTripRecord,
    OptimizationRunRecord,
    VehicleRecord,
)
from app.db.seed import DEMO_CSV_PATH, DEMO_VEHICLES
from app.models import OptimizationResult, RoutingInstance
from app.services.dataset_parser import parse_csv_file
from app.services.history_service import save_optimization_run
from app.services.optimization_solver import solve_instance
from app.services.road_distance_service import attach_route_geometries, resolve_road_distance_matrix
from app.utils.errors import ApiError


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _valid_geo_coord(x: float, y: float) -> bool:
    return (-180.0 <= x <= 180.0) and (-90.0 <= y <= 90.0)


def list_driver_plans(db: Session) -> list[dict[str, Any]]:
    """Return saved optimization runs with assigned vehicles eligible for Driver View."""
    rows = db.query(OptimizationRunRecord).order_by(OptimizationRunRecord.created_at.desc()).all()
    plans: list[dict[str, Any]] = []
    for row in rows:
        try:
            result = json.loads(row.result_snapshot_json)
            routes = result.get("optimized", {}).get("routes", [])
        except (json.JSONDecodeError, TypeError):
            continue
        if not routes:
            continue
        plans.append(
            {
                "run_id": row.id,
                "created_at": row.created_at.isoformat(),
                "dataset_name": row.dataset_name,
                "planning_mode": row.planning_mode,
                "distance_mode": row.distance_mode,
                "distance_unit": row.distance_unit,
                "optimized_distance": row.optimized_distance,
                "vehicles": [
                    {
                        "vehicle_id": rt.get("vehicle_id"),
                        "depot_id": rt.get("depot_id"),
                        "stop_count": max(0, len(rt.get("ordered_stops", [])) - 2),
                        "total_load": rt.get("total_load", 0),
                        "total_distance": rt.get("total_distance", 0.0),
                    }
                    for rt in routes
                ],
            }
        )
    return plans


def create_or_get_trip(db: Session, *, run_id: str, vehicle_id: str) -> DriverTripRecord:
    """Create or resume a persisted driver trip from an immutable optimization run."""
    run = db.get(OptimizationRunRecord, run_id)
    if run is None:
        raise ApiError(
            status_code=404,
            error="RUN_NOT_FOUND",
            message=f"Optimization run '{run_id}' was not found.",
        )

    existing = (
        db.query(DriverTripRecord)
        .filter(DriverTripRecord.run_id == run_id, DriverTripRecord.vehicle_id == vehicle_id)
        .first()
    )
    if existing is not None:
        return existing

    input_data = json.loads(run.input_snapshot_json)
    result_data = json.loads(run.result_snapshot_json)
    routes = result_data.get("optimized", {}).get("routes", [])
    target_route = next((rt for rt in routes if rt.get("vehicle_id") == vehicle_id), None)
    if target_route is None:
        raise ApiError(
            status_code=404,
            error="VEHICLE_ROUTE_NOT_FOUND",
            message=f"Vehicle '{vehicle_id}' is not assigned to a route in run '{run_id}'.",
        )

    customers_by_id = {c["id"]: c for c in input_data.get("customers", [])}
    schedules = target_route.get("stop_schedules") or []
    schedule_by_stop: dict[str, dict[str, Any]] = {}
    for sch in schedules:
        if sch.get("role") == "delivery":
            schedule_by_stop[sch["stop_id"]] = sch

    # Look up persisted addresses ONLY when the DB record matches planning mode or exact coords,
    # preventing Bengaluru demo addresses from leaking onto planar_km/benchmark sample IDs (e.g. C1..C10).
    customer_ids = [
        sid for sid in target_route.get("ordered_stops", [])[1:-1] if sid in customers_by_id
    ]
    db_addresses: dict[str, str] = {}
    if customer_ids:
        for crec in db.query(CustomerRecord).filter(CustomerRecord.id.in_(customer_ids)).all():
            snap_c = customers_by_id[crec.id]
            same_coords = (
                abs(float(crec.x) - float(snap_c["x"])) < 1e-4
                and abs(float(crec.y) - float(snap_c["y"])) < 1e-4
            )
            if run.planning_mode == "managed_fleet" or (
                crec.coordinate_mode == run.distance_mode and same_coords
            ):
                db_addresses[crec.id] = crec.address

    trip_id = f"TRIP-{uuid.uuid4().hex[:10].upper()}"
    trip = DriverTripRecord(
        id=trip_id,
        run_id=run_id,
        dataset_name=run.dataset_name,
        vehicle_id=vehicle_id,
        depot_id=target_route["depot_id"],
        distance_mode=run.distance_mode,
        distance_unit=run.distance_unit,
        total_distance=float(target_route.get("total_distance", 0.0)),
        initial_load=int(target_route.get("total_load", 0)),
        vehicle_capacity=int(target_route.get("capacity") or input_data.get("vehicle_capacity", 1)),
        status="not_started",
    )
    db.add(trip)
    db.flush()

    for seq, stop_id in enumerate(customer_ids, start=1):
        c = customers_by_id[stop_id]
        sch = schedule_by_stop.get(stop_id)
        db.add(
            DriverStopRecord(
                id=f"{trip_id}-S{seq:03d}",
                trip_id=trip_id,
                stop_sequence=seq,
                customer_id=stop_id,
                customer_name=c.get("name") or stop_id,
                address=db_addresses.get(stop_id) or (
                    f"{c.get('name')}, Bengaluru (Synthetic demo)"
                    if run.distance_mode == "road_network" and c.get("name")
                    else ""
                ),
                x=float(c["x"]),
                y=float(c["y"]),
                demand=int(c["demand"]),
                window_start_seconds=sch.get("window_start_seconds") if sch else (
                    int(c["delivery_window_start"]) * 60
                    if c.get("delivery_window_start") is not None
                    else None
                ),
                window_end_seconds=sch.get("window_end_seconds") if sch else (
                    int(c["delivery_window_end"]) * 60
                    if c.get("delivery_window_end") is not None
                    else None
                ),
                eta_seconds=sch.get("arrival_seconds") if sch else None,
                status="pending",
                issue_note="",
            )
        )

    db.commit()
    db.refresh(trip)
    return trip


def _get_trip_or_404(db: Session, trip_id: str) -> DriverTripRecord:
    trip = db.get(DriverTripRecord, trip_id)
    if trip is None:
        raise ApiError(
            status_code=404,
            error="TRIP_NOT_FOUND",
            message=f"Driver trip '{trip_id}' was not found.",
        )
    return trip


def start_trip(db: Session, trip_id: str) -> DriverTripRecord:
    trip = _get_trip_or_404(db, trip_id)
    if trip.status == "completed":
        raise ApiError(
            status_code=400,
            error="TRIP_ALREADY_COMPLETED",
            message="This trip has already been completed and cannot be restarted.",
        )
    if trip.status == "not_started":
        trip.status = "in_progress"
        trip.started_at = _utcnow()
        db.commit()
        db.refresh(trip)
    return trip


def mark_stop_completed(db: Session, trip_id: str, stop_id: str) -> DriverTripRecord:
    trip = _get_trip_or_404(db, trip_id)
    if trip.status == "not_started":
        raise ApiError(
            status_code=400,
            error="TRIP_NOT_STARTED",
            message="Start the trip before marking deliveries completed.",
        )
    if trip.status == "completed":
        raise ApiError(
            status_code=400,
            error="TRIP_ALREADY_COMPLETED",
            message="Cannot update deliveries after the trip is completed.",
        )
    stop = next((s for s in trip.stops if s.id == stop_id), None)
    if stop is None:
        raise ApiError(
            status_code=404,
            error="STOP_NOT_FOUND",
            message=f"Delivery stop '{stop_id}' does not belong to trip '{trip_id}'.",
        )
    if stop.status == "completed":
        raise ApiError(
            status_code=409,
            error="STOP_ALREADY_COMPLETED",
            message=f"Delivery '{stop.customer_id}' is already completed and cannot be counted twice.",
        )
    stop.status = "completed"
    stop.completed_at = _utcnow()
    trip.updated_at = _utcnow()
    db.commit()
    db.refresh(trip)
    return trip


def report_stop_issue(db: Session, trip_id: str, stop_id: str, note: str) -> DriverTripRecord:
    cleaned = note.strip()
    if not cleaned:
        raise ApiError(
            status_code=400,
            error="ISSUE_NOTE_REQUIRED",
            message="Please enter a brief description of the delivery issue.",
        )
    trip = _get_trip_or_404(db, trip_id)
    if trip.status == "not_started":
        raise ApiError(
            status_code=400,
            error="TRIP_NOT_STARTED",
            message="Start the trip before reporting a delivery issue.",
        )
    if trip.status == "completed":
        raise ApiError(
            status_code=400,
            error="TRIP_ALREADY_COMPLETED",
            message="Cannot report issues after the trip is completed.",
        )
    stop = next((s for s in trip.stops if s.id == stop_id), None)
    if stop is None:
        raise ApiError(
            status_code=404,
            error="STOP_NOT_FOUND",
            message=f"Delivery stop '{stop_id}' does not belong to trip '{trip_id}'.",
        )
    if stop.status == "completed":
        raise ApiError(
            status_code=409,
            error="STOP_ALREADY_COMPLETED",
            message=f"Delivery '{stop.customer_id}' is already completed.",
        )
    stop.status = "issue"
    stop.issue_note = cleaned[:500]
    stop.reported_at = _utcnow()
    trip.updated_at = _utcnow()
    db.commit()
    db.refresh(trip)
    return trip


def return_to_depot(db: Session, trip_id: str) -> DriverTripRecord:
    trip = _get_trip_or_404(db, trip_id)
    if trip.status == "not_started":
        raise ApiError(
            status_code=400,
            error="TRIP_NOT_STARTED",
            message="Start the trip before returning to the depot.",
        )
    if trip.status == "completed":
        raise ApiError(
            status_code=400,
            error="TRIP_ALREADY_COMPLETED",
            message="This trip is already completed.",
        )
    trip.status = "returning"
    trip.returning_at = _utcnow()
    trip.updated_at = _utcnow()
    db.commit()
    db.refresh(trip)
    return trip


def complete_trip(db: Session, trip_id: str) -> DriverTripRecord:
    trip = _get_trip_or_404(db, trip_id)
    if trip.status == "not_started":
        raise ApiError(
            status_code=400,
            error="TRIP_NOT_STARTED",
            message="Start the trip before completing it.",
        )
    if trip.status == "completed":
        raise ApiError(
            status_code=400,
            error="TRIP_ALREADY_COMPLETED",
            message="This trip is already completed.",
        )
    pending_stops = [s.customer_id for s in trip.stops if s.status == "pending"]
    if pending_stops:
        raise ApiError(
            status_code=400,
            error="PENDING_STOPS_REMAIN",
            message=(
                f"Cannot complete trip while {len(pending_stops)} pending delivery stop(s) remain "
                f"({', '.join(pending_stops[:5])}). Mark each completed or report an issue first."
            ),
        )
    trip.status = "completed"
    trip.completed_at = _utcnow()
    trip.updated_at = _utcnow()
    db.commit()
    db.refresh(trip)
    return trip


def serialize_trip(db: Session, trip: DriverTripRecord, *, include_map: bool = True) -> dict[str, Any]:
    stops = sorted(trip.stops, key=lambda s: s.stop_sequence)
    total = len(stops)
    completed_count = sum(1 for s in stops if s.status == "completed")
    issue_count = sum(1 for s in stops if s.status == "issue")
    pending_count = sum(1 for s in stops if s.status == "pending")
    delivered_demand = sum(s.demand for s in stops if s.status == "completed")
    current_load = max(0, trip.initial_load - delivered_demand)
    completion_pct = round((completed_count / total) * 100.0, 1) if total > 0 else 0.0
    next_stop_rec = next((s for s in stops if s.status == "pending"), None)

    is_geo = trip.distance_mode == "road_network"
    depot_info: dict[str, Any] | None = None
    route_geometry: list[list[float]] | None = None
    if include_map:
        run = db.get(OptimizationRunRecord, trip.run_id)
        if run is not None:
            input_data = json.loads(run.input_snapshot_json)
            depot_obj = next(
                (d for d in input_data.get("depots", []) if d["id"] == trip.depot_id),
                None,
            )
            if depot_obj is not None:
                depot_info = {
                    "id": depot_obj["id"],
                    "name": depot_obj.get("name") or depot_obj["id"],
                    "x": float(depot_obj["x"]),
                    "y": float(depot_obj["y"]),
                }
            result_data = json.loads(run.result_snapshot_json)
            rt = next(
                (
                    r
                    for r in result_data.get("optimized", {}).get("routes", [])
                    if r.get("vehicle_id") == trip.vehicle_id
                ),
                None,
            )
            if rt and rt.get("geometry"):
                route_geometry = rt["geometry"]

    def _ser_stop(s: DriverStopRecord) -> dict[str, Any]:
        nav_url = (
            f"https://www.google.com/maps/dir/?api=1&destination={s.y:.6f},{s.x:.6f}"
            if is_geo and _valid_geo_coord(s.x, s.y)
            else None
        )
        return {
            "id": s.id,
            "stop_sequence": s.stop_sequence,
            "customer_id": s.customer_id,
            "customer_name": s.customer_name,
            "address": s.address,
            "x": s.x,
            "y": s.y,
            "demand": s.demand,
            "window_start_seconds": s.window_start_seconds,
            "window_end_seconds": s.window_end_seconds,
            "eta_seconds": s.eta_seconds,
            "status": s.status,
            "issue_note": s.issue_note,
            "completed_at": s.completed_at.isoformat() if s.completed_at else None,
            "reported_at": s.reported_at.isoformat() if s.reported_at else None,
            "navigation_url": nav_url,
        }

    return {
        "id": trip.id,
        "run_id": trip.run_id,
        "dataset_name": trip.dataset_name,
        "vehicle_id": trip.vehicle_id,
        "depot_id": trip.depot_id,
        "depot": depot_info,
        "distance_mode": trip.distance_mode,
        "distance_unit": trip.distance_unit,
        "total_distance": trip.total_distance,
        "initial_load": trip.initial_load,
        "current_load": current_load,
        "vehicle_capacity": trip.vehicle_capacity,
        "status": trip.status,
        "total_assigned_customers": total,
        "completed_count": completed_count,
        "pending_count": pending_count,
        "issue_count": issue_count,
        "remaining_deliveries": total - completed_count,
        "completion_percentage": completion_pct,
        "external_nav_supported": is_geo,
        "next_stop": _ser_stop(next_stop_rec) if next_stop_rec is not None else None,
        "stops": [_ser_stop(s) for s in stops],
        "route_geometry": route_geometry,
        "started_at": trip.started_at.isoformat() if trip.started_at else None,
        "returning_at": trip.returning_at.isoformat() if trip.returning_at else None,
        "completed_at": trip.completed_at.isoformat() if trip.completed_at else None,
        "updated_at": trip.updated_at.isoformat() if trip.updated_at else None,
    }


def get_dispatcher_summary(db: Session) -> dict[str, Any]:
    """Aggregate real driver execution status for dispatcher visibility (not live GPS)."""
    trips = db.query(DriverTripRecord).order_by(DriverTripRecord.updated_at.desc()).all()
    serialized = [serialize_trip(db, t, include_map=False) for t in trips]
    reported_issues: list[dict[str, Any]] = []
    for t in serialized:
        for s in t["stops"]:
            if s["status"] == "issue":
                reported_issues.append(
                    {
                        "trip_id": t["id"],
                        "vehicle_id": t["vehicle_id"],
                        "dataset_name": t["dataset_name"],
                        "customer_id": s["customer_id"],
                        "customer_name": s["customer_name"],
                        "note": s["issue_note"],
                        "reported_at": s["reported_at"],
                    }
                )
    return {
        "total_trips": len(serialized),
        "not_started_trips": sum(1 for t in serialized if t["status"] == "not_started"),
        "started_trips": sum(1 for t in serialized if t["status"] == "in_progress"),
        "returning_trips": sum(1 for t in serialized if t["status"] == "returning"),
        "completed_trips": sum(1 for t in serialized if t["status"] == "completed"),
        "total_completed_stops": sum(t["completed_count"] for t in serialized),
        "total_pending_deliveries": sum(t["pending_count"] for t in serialized),
        "total_reported_issues": sum(t["issue_count"] for t in serialized),
        "reported_issues": reported_issues,
        "trips": serialized,
        "tracking_note": "Manual driver status updates stored in SQLite (not live GPS tracking).",
    }


def load_demo_data_non_destructive(db: Session) -> dict[str, Any]:
    """Add missing synthetic Bengaluru demo rows & one cached demo optimization run without overwriting existing records."""
    depots_added = 0
    vehicles_added = 0
    customers_added = 0
    run_created = False
    run_id: str | None = None

    if DEMO_CSV_PATH.is_file():
        instance: RoutingInstance = parse_csv_file(DEMO_CSV_PATH, vehicle_capacity=100)
        for depot in instance.depots:
            if db.get(DepotRecord, depot.id) is None:
                db.add(
                    DepotRecord(
                        id=depot.id,
                        name=depot.name or depot.id,
                        x=depot.x,
                        y=depot.y,
                        coordinate_mode="road_network",
                        address=f"{depot.name or depot.id}, Bengaluru (Synthetic demo)",
                        is_active=True,
                    )
                )
                depots_added += 1
        db.flush()

        for v in DEMO_VEHICLES:
            if (
                db.get(VehicleRecord, str(v["id"])) is None
                and db.query(VehicleRecord)
                .filter(VehicleRecord.vehicle_number == str(v["vehicle_number"]))
                .first()
                is None
                and db.get(DepotRecord, str(v["depot_id"])) is not None
            ):
                db.add(VehicleRecord(**v))
                vehicles_added += 1

        for customer in instance.customers:
            if db.get(CustomerRecord, customer.id) is None:
                db.add(
                    CustomerRecord(
                        id=customer.id,
                        name=customer.name or customer.id,
                        x=customer.x,
                        y=customer.y,
                        coordinate_mode="road_network",
                        address=f"{customer.name or customer.id}, Bengaluru (Synthetic demo)",
                        demand=customer.demand,
                        delivery_status="pending",
                    )
                )
                customers_added += 1
        db.commit()

        existing_demo_run = (
            db.query(OptimizationRunRecord)
            .filter(
                OptimizationRunRecord.dataset_name == instance.name,
                OptimizationRunRecord.distance_mode == "road_network",
            )
            .order_by(OptimizationRunRecord.created_at.desc())
            .first()
        )
        if existing_demo_run is not None:
            run_id = existing_demo_run.id
        else:
            dm = resolve_road_distance_matrix(instance, allow_straight_line_fallback=True)
            result: OptimizationResult = solve_instance(instance, time_limit_seconds=3.0, dm=dm)
            result = attach_route_geometries(instance, result)
            saved = save_optimization_run(
                db,
                instance=instance,
                result=result,
                planning_mode="demo_seed",
            )
            run_id = saved.id
            run_created = True

    return {
        "depots_added": depots_added,
        "vehicles_added": vehicles_added,
        "customers_added": customers_added,
        "optimization_run_created": run_created,
        "run_id": run_id,
        "message": (
            f"Demo data ready (added {depots_added} depot(s), {vehicles_added} vehicle(s), "
            f"{customers_added} order(s)"
            f"{', created 1 Bengaluru demo optimization run' if run_created else ', kept existing demo run'}). "
            "No existing user records were overwritten."
        ),
    }
