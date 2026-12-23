"""Persistent CRUD APIs for depots, vehicles, customers, and managed-fleet optimization."""

from __future__ import annotations

import csv
import io
import math

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import CustomerRecord, DepotRecord, VehicleRecord
from app.models import Customer, Depot, DistanceMode, RoutingInstance
from app.schemas.management import (
    CustomerBulkImportResponse,
    CustomerCreate,
    CustomerResponse,
    CustomerUpdate,
    DepotCreate,
    DepotResponse,
    DepotUpdate,
    ManagedOptimizationResponse,
    ManagedOptimizeRequest,
    VehicleCreate,
    VehicleResponse,
    VehicleUpdate,
)
from app.schemas.responses import ErrorResponse
from app.services.distance_matrix import build_distance_matrix
from app.services.history_service import save_optimization_run
from app.services.managed_fleet_solver import (
    ManagedFleetError,
    ManagedVehicleSpec,
    solve_managed_fleet,
)
from app.services.partial_dispatch_service import solve_managed_fleet_partial
from app.services.road_distance_service import (
    RoadRoutingError,
    attach_route_geometries,
    resolve_road_distance_matrix,
)
from app.utils.errors import ApiError

router = APIRouter(tags=["Fleet Management"])


def _validate_mode_bounds(mode: str, x: float, y: float, label: str) -> None:
    if not math.isfinite(x) or not math.isfinite(y):
        raise ApiError(
            status_code=400,
            error="INVALID_COORDINATES",
            message=f"{label} coordinates must be finite numbers.",
        )
    if mode == "road_network":
        if not (-90.0 <= y <= 90.0):
            raise ApiError(
                status_code=400,
                error="INVALID_COORDINATES",
                message=f"{label} latitude ({y}) must be between -90 and 90.",
            )
        if not (-180.0 <= x <= 180.0):
            raise ApiError(
                status_code=400,
                error="INVALID_COORDINATES",
                message=f"{label} longitude ({x}) must be between -180 and 180.",
            )


def _depot_to_response(depot: DepotRecord, vehicles: list[VehicleRecord]) -> DepotResponse:
    assigned = [v for v in vehicles if v.depot_id == depot.id]
    available = [v for v in assigned if v.availability_status == "available"]
    return DepotResponse(
        id=depot.id,
        name=depot.name,
        x=depot.x,
        y=depot.y,
        coordinate_mode=depot.coordinate_mode,  # type: ignore[arg-type]
        address=depot.address,
        is_active=depot.is_active,
        assigned_vehicle_count=len(assigned),
        available_vehicle_count=len(available),
        total_capacity=sum(v.capacity for v in assigned),
        available_capacity=sum(v.capacity for v in available),
    )


def _vehicle_to_response(vehicle: VehicleRecord, depot: DepotRecord | None) -> VehicleResponse:
    return VehicleResponse(
        id=vehicle.id,
        vehicle_number=vehicle.vehicle_number,
        vehicle_type=vehicle.vehicle_type,
        depot_id=vehicle.depot_id,
        depot_name=depot.name if depot else None,
        depot_is_active=depot.is_active if depot else False,
        coordinate_mode=depot.coordinate_mode if depot else None,  # type: ignore[arg-type]
        capacity=vehicle.capacity,
        fuel_efficiency=vehicle.fuel_efficiency,
        cost_per_km=vehicle.cost_per_km,
        availability_status=vehicle.availability_status,  # type: ignore[arg-type]
        powertrain=getattr(vehicle, "powertrain", "conventional"),  # type: ignore[arg-type]
        available_range_km=getattr(vehicle, "available_range_km", None),
        reserve_range_km=float(getattr(vehicle, "reserve_range_km", 0.0) or 0.0),
        usable_range_km=(
            round(float(vehicle.available_range_km) - float(vehicle.reserve_range_km or 0.0), 3)
            if getattr(vehicle, "powertrain", "conventional") == "ev"
            and getattr(vehicle, "available_range_km", None) is not None
            else None
        ),
    )


def _customer_to_response(customer: CustomerRecord) -> CustomerResponse:
    return CustomerResponse(
        id=customer.id,
        name=customer.name,
        x=customer.x,
        y=customer.y,
        coordinate_mode=customer.coordinate_mode,  # type: ignore[arg-type]
        address=customer.address,
        demand=customer.demand,
        delivery_status=customer.delivery_status,  # type: ignore[arg-type]
        priority=getattr(customer, "priority", "mandatory"),  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# DEPOTS CRUD
# ---------------------------------------------------------------------------

@router.get("/depots", response_model=list[DepotResponse])
def list_depots(
    active_only: bool = Query(default=False),
    coordinate_mode: DistanceMode | None = Query(default=None),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[DepotResponse]:
    q = db.query(DepotRecord)
    if active_only:
        q = q.filter(DepotRecord.is_active.is_(True))
    if coordinate_mode:
        q = q.filter(DepotRecord.coordinate_mode == coordinate_mode)
    depots = q.order_by(DepotRecord.id).all()
    if search and search.strip():
        needle = search.strip().lower()
        depots = [
            d for d in depots
            if needle in d.id.lower() or needle in d.name.lower() or needle in d.address.lower()
        ]
    vehicles = db.query(VehicleRecord).all()
    return [_depot_to_response(d, vehicles) for d in depots]


@router.get("/depots/{depot_id}", response_model=DepotResponse, responses={404: {"model": ErrorResponse}})
def get_depot(depot_id: str, db: Session = Depends(get_db)) -> DepotResponse:
    depot = db.get(DepotRecord, depot_id)
    if depot is None:
        raise ApiError(status_code=404, error="DEPOT_NOT_FOUND", message=f"Depot '{depot_id}' not found.")
    vehicles = db.query(VehicleRecord).filter(VehicleRecord.depot_id == depot_id).all()
    return _depot_to_response(depot, vehicles)


@router.post("/depots", response_model=DepotResponse, status_code=201, responses={409: {"model": ErrorResponse}})
def create_depot(payload: DepotCreate, db: Session = Depends(get_db)) -> DepotResponse:
    if db.get(DepotRecord, payload.id) is not None or db.get(CustomerRecord, payload.id) is not None:
        raise ApiError(
            status_code=409,
            error="DUPLICATE_ID",
            message=f"Node ID '{payload.id}' already exists in depots or customers.",
        )
    depot = DepotRecord(
        id=payload.id,
        name=payload.name,
        x=payload.x,
        y=payload.y,
        coordinate_mode=payload.coordinate_mode,
        address=payload.address,
        is_active=payload.is_active,
    )
    db.add(depot)
    db.commit()
    db.refresh(depot)
    return _depot_to_response(depot, [])


@router.put("/depots/{depot_id}", response_model=DepotResponse, responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def update_depot(depot_id: str, payload: DepotUpdate, db: Session = Depends(get_db)) -> DepotResponse:
    depot = db.get(DepotRecord, depot_id)
    if depot is None:
        raise ApiError(status_code=404, error="DEPOT_NOT_FOUND", message=f"Depot '{depot_id}' not found.")

    next_mode = payload.coordinate_mode or depot.coordinate_mode
    next_x = payload.x if payload.x is not None else depot.x
    next_y = payload.y if payload.y is not None else depot.y
    _validate_mode_bounds(next_mode, next_x, next_y, f"Depot '{depot_id}'")

    vehicles = db.query(VehicleRecord).filter(VehicleRecord.depot_id == depot_id).all()
    if payload.coordinate_mode and payload.coordinate_mode != depot.coordinate_mode and vehicles:
        raise ApiError(
            status_code=409,
            error="INCOMPATIBLE_COORDINATE_MODE",
            message=(
                f"Cannot change coordinate_mode of depot '{depot_id}' while "
                f"{len(vehicles)} vehicle(s) are assigned to it."
            ),
        )

    if payload.name is not None:
        depot.name = payload.name
    depot.x = next_x
    depot.y = next_y
    depot.coordinate_mode = next_mode
    if payload.address is not None:
        depot.address = payload.address
    if payload.is_active is not None:
        depot.is_active = payload.is_active
    db.commit()
    db.refresh(depot)
    return _depot_to_response(depot, vehicles)


@router.delete("/depots/{depot_id}", status_code=204, responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def delete_depot(depot_id: str, db: Session = Depends(get_db)) -> None:
    depot = db.get(DepotRecord, depot_id)
    if depot is None:
        raise ApiError(status_code=404, error="DEPOT_NOT_FOUND", message=f"Depot '{depot_id}' not found.")
    assigned = db.query(VehicleRecord).filter(VehicleRecord.depot_id == depot_id).all()
    if assigned:
        nums = ", ".join(v.vehicle_number for v in assigned[:6])
        raise ApiError(
            status_code=409,
            error="DEPOT_IN_USE",
            message=(
                f"Cannot delete depot '{depot_id}': {len(assigned)} vehicle(s) are assigned to it "
                f"({nums}). Reassign or delete those vehicles first."
            ),
            details=[v.vehicle_number for v in assigned],
        )
    db.delete(depot)
    db.commit()


# ---------------------------------------------------------------------------
# VEHICLES CRUD
# ---------------------------------------------------------------------------

@router.get("/vehicles", response_model=list[VehicleResponse])
def list_vehicles(
    depot_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[VehicleResponse]:
    q = db.query(VehicleRecord)
    if depot_id:
        q = q.filter(VehicleRecord.depot_id == depot_id)
    if status:
        q = q.filter(VehicleRecord.availability_status == status)
    vehicles = q.order_by(VehicleRecord.vehicle_number).all()
    depots = {d.id: d for d in db.query(DepotRecord).all()}
    if search and search.strip():
        needle = search.strip().lower()
        vehicles = [
            v for v in vehicles
            if needle in v.id.lower()
            or needle in v.vehicle_number.lower()
            or needle in v.vehicle_type.lower()
            or needle in (depots.get(v.depot_id).name.lower() if depots.get(v.depot_id) else "")
        ]
    return [_vehicle_to_response(v, depots.get(v.depot_id)) for v in vehicles]


@router.get("/vehicles/{vehicle_id}", response_model=VehicleResponse, responses={404: {"model": ErrorResponse}})
def get_vehicle(vehicle_id: str, db: Session = Depends(get_db)) -> VehicleResponse:
    vehicle = db.get(VehicleRecord, vehicle_id)
    if vehicle is None:
        raise ApiError(status_code=404, error="VEHICLE_NOT_FOUND", message=f"Vehicle '{vehicle_id}' not found.")
    return _vehicle_to_response(vehicle, db.get(DepotRecord, vehicle.depot_id))


@router.post("/vehicles", response_model=VehicleResponse, status_code=201, responses={400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def create_vehicle(payload: VehicleCreate, db: Session = Depends(get_db)) -> VehicleResponse:
    if db.get(VehicleRecord, payload.id) is not None:
        raise ApiError(status_code=409, error="DUPLICATE_ID", message=f"Vehicle ID '{payload.id}' already exists.")
    if db.query(VehicleRecord).filter(VehicleRecord.vehicle_number == payload.vehicle_number).first() is not None:
        raise ApiError(
            status_code=409,
            error="DUPLICATE_VEHICLE_NUMBER",
            message=f"Vehicle number '{payload.vehicle_number}' already exists.",
        )
    depot = db.get(DepotRecord, payload.depot_id)
    if depot is None:
        raise ApiError(
            status_code=400,
            error="MISSING_DEPOT_REFERENCE",
            message=f"Assigned depot '{payload.depot_id}' does not exist.",
        )
    vehicle = VehicleRecord(
        id=payload.id,
        vehicle_number=payload.vehicle_number,
        vehicle_type=payload.vehicle_type,
        depot_id=payload.depot_id,
        capacity=payload.capacity,
        fuel_efficiency=payload.fuel_efficiency,
        cost_per_km=payload.cost_per_km,
        availability_status=payload.availability_status,
        powertrain=payload.powertrain,
        available_range_km=payload.available_range_km,
        reserve_range_km=payload.reserve_range_km,
    )
    db.add(vehicle)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ApiError(status_code=409, error="CONSTRAINT_VIOLATION", message="Vehicle violates a database constraint.") from exc
    db.refresh(vehicle)
    return _vehicle_to_response(vehicle, depot)


@router.put("/vehicles/{vehicle_id}", response_model=VehicleResponse, responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def update_vehicle(vehicle_id: str, payload: VehicleUpdate, db: Session = Depends(get_db)) -> VehicleResponse:
    vehicle = db.get(VehicleRecord, vehicle_id)
    if vehicle is None:
        raise ApiError(status_code=404, error="VEHICLE_NOT_FOUND", message=f"Vehicle '{vehicle_id}' not found.")

    if payload.vehicle_number is not None and payload.vehicle_number != vehicle.vehicle_number:
        conflict = db.query(VehicleRecord).filter(VehicleRecord.vehicle_number == payload.vehicle_number).first()
        if conflict is not None:
            raise ApiError(
                status_code=409,
                error="DUPLICATE_VEHICLE_NUMBER",
                message=f"Vehicle number '{payload.vehicle_number}' already exists.",
            )
        vehicle.vehicle_number = payload.vehicle_number

    depot = db.get(DepotRecord, payload.depot_id or vehicle.depot_id)
    if payload.depot_id is not None:
        if depot is None:
            raise ApiError(
                status_code=400,
                error="MISSING_DEPOT_REFERENCE",
                message=f"Assigned depot '{payload.depot_id}' does not exist.",
            )
        vehicle.depot_id = payload.depot_id

    if payload.vehicle_type is not None:
        vehicle.vehicle_type = payload.vehicle_type
    if payload.capacity is not None:
        vehicle.capacity = payload.capacity
    if payload.fuel_efficiency is not None:
        vehicle.fuel_efficiency = payload.fuel_efficiency
    if payload.cost_per_km is not None:
        vehicle.cost_per_km = payload.cost_per_km
    if payload.availability_status is not None:
        vehicle.availability_status = payload.availability_status
    next_pt = payload.powertrain if payload.powertrain is not None else getattr(vehicle, "powertrain", "conventional")
    next_avail = payload.available_range_km if payload.available_range_km is not None else getattr(vehicle, "available_range_km", None)
    next_res = payload.reserve_range_km if payload.reserve_range_km is not None else float(getattr(vehicle, "reserve_range_km", 0.0) or 0.0)
    if next_pt == "ev":
        if next_avail is None or not math.isfinite(next_avail) or next_avail <= 0:
            raise ApiError(status_code=400, error="INVALID_EV_RANGE", message="EV vehicles require finite positive available_range_km.")
        if not math.isfinite(next_res) or next_res < 0 or next_res >= next_avail:
            raise ApiError(status_code=400, error="INVALID_EV_RANGE", message="EV reserve_range_km must be >= 0 and strictly less than available_range_km.")
    vehicle.powertrain = next_pt
    vehicle.available_range_km = next_avail
    vehicle.reserve_range_km = next_res

    db.commit()
    db.refresh(vehicle)
    return _vehicle_to_response(vehicle, depot)


@router.delete("/vehicles/{vehicle_id}", status_code=204, responses={404: {"model": ErrorResponse}})
def delete_vehicle(vehicle_id: str, db: Session = Depends(get_db)) -> None:
    vehicle = db.get(VehicleRecord, vehicle_id)
    if vehicle is None:
        raise ApiError(status_code=404, error="VEHICLE_NOT_FOUND", message=f"Vehicle '{vehicle_id}' not found.")
    db.delete(vehicle)
    db.commit()


# ---------------------------------------------------------------------------
# CUSTOMERS CRUD & BULK CSV IMPORT
# ---------------------------------------------------------------------------

@router.get("/customers", response_model=list[CustomerResponse])
def list_customers(
    status: str | None = Query(default=None),
    coordinate_mode: DistanceMode | None = Query(default=None),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[CustomerResponse]:
    q = db.query(CustomerRecord)
    if status:
        q = q.filter(CustomerRecord.delivery_status == status)
    if coordinate_mode:
        q = q.filter(CustomerRecord.coordinate_mode == coordinate_mode)
    customers = q.order_by(CustomerRecord.id).all()
    if search and search.strip():
        needle = search.strip().lower()
        customers = [
            c for c in customers
            if needle in c.id.lower() or needle in c.name.lower() or needle in c.address.lower()
        ]
    return [_customer_to_response(c) for c in customers]


@router.get("/customers/{customer_id}", response_model=CustomerResponse, responses={404: {"model": ErrorResponse}})
def get_customer(customer_id: str, db: Session = Depends(get_db)) -> CustomerResponse:
    customer = db.get(CustomerRecord, customer_id)
    if customer is None:
        raise ApiError(status_code=404, error="CUSTOMER_NOT_FOUND", message=f"Customer '{customer_id}' not found.")
    return _customer_to_response(customer)


@router.post("/customers", response_model=CustomerResponse, status_code=201, responses={409: {"model": ErrorResponse}})
def create_customer(payload: CustomerCreate, db: Session = Depends(get_db)) -> CustomerResponse:
    if db.get(CustomerRecord, payload.id) is not None or db.get(DepotRecord, payload.id) is not None:
        raise ApiError(
            status_code=409,
            error="DUPLICATE_ID",
            message=f"Node ID '{payload.id}' already exists in customers or depots.",
        )
    customer = CustomerRecord(
        id=payload.id,
        name=payload.name,
        x=payload.x,
        y=payload.y,
        coordinate_mode=payload.coordinate_mode,
        address=payload.address,
        demand=payload.demand,
        delivery_status=payload.delivery_status,
        priority=payload.priority,
    )
    db.add(customer)
    db.commit()
    db.refresh(customer)
    return _customer_to_response(customer)


@router.put("/customers/{customer_id}", response_model=CustomerResponse, responses={404: {"model": ErrorResponse}})
def update_customer(customer_id: str, payload: CustomerUpdate, db: Session = Depends(get_db)) -> CustomerResponse:
    customer = db.get(CustomerRecord, customer_id)
    if customer is None:
        raise ApiError(status_code=404, error="CUSTOMER_NOT_FOUND", message=f"Customer '{customer_id}' not found.")

    next_mode = payload.coordinate_mode or customer.coordinate_mode
    next_x = payload.x if payload.x is not None else customer.x
    next_y = payload.y if payload.y is not None else customer.y
    _validate_mode_bounds(next_mode, next_x, next_y, f"Customer '{customer_id}'")

    if payload.name is not None:
        customer.name = payload.name
    customer.x = next_x
    customer.y = next_y
    customer.coordinate_mode = next_mode
    if payload.address is not None:
        customer.address = payload.address
    if payload.demand is not None:
        customer.demand = payload.demand
    if payload.delivery_status is not None:
        customer.delivery_status = payload.delivery_status
    if payload.priority is not None:
        customer.priority = payload.priority
    db.commit()
    db.refresh(customer)
    return _customer_to_response(customer)


@router.delete("/customers/{customer_id}", status_code=204, responses={404: {"model": ErrorResponse}})
def delete_customer(customer_id: str, db: Session = Depends(get_db)) -> None:
    customer = db.get(CustomerRecord, customer_id)
    if customer is None:
        raise ApiError(status_code=404, error="CUSTOMER_NOT_FOUND", message=f"Customer '{customer_id}' not found.")
    db.delete(customer)
    db.commit()


@router.post("/customers/import", response_model=CustomerBulkImportResponse)
def import_customers_csv(
    file: UploadFile = File(...),
    coordinate_mode: DistanceMode | None = Form(default=None),
    db: Session = Depends(get_db),
) -> CustomerBulkImportResponse:
    """Bulk import customer deliveries from CSV (supports lat/lon or x/y headers)."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        raise ApiError(status_code=400, error="UNSUPPORTED_FILE_FORMAT", message="Bulk customer import requires a .csv file.")
    raw = file.file.read(5 * 1024 * 1024 + 1)
    if len(raw) > 5 * 1024 * 1024:
        raise ApiError(status_code=413, error="FILE_TOO_LARGE", message="CSV file exceeds 5 MB limit.")
    try:
        text = raw.decode("utf-8").lstrip("\ufeff")
    except UnicodeDecodeError as exc:
        raise ApiError(status_code=400, error="INVALID_ENCODING", message="CSV file must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ApiError(status_code=400, error="EMPTY_FILE", message="CSV file is empty or missing headers.")

    headers = {h.strip().lower() for h in reader.fieldnames if h}
    is_geo = "latitude" in headers and "longitude" in headers
    is_cart = "x" in headers and "y" in headers
    if not is_geo and not is_cart:
        raise ApiError(
            status_code=400,
            error="MISSING_COLUMNS",
            message="CSV must include either (latitude, longitude) or (x, y) columns plus id and demand.",
        )

    mode: DistanceMode = coordinate_mode or ("road_network" if is_geo else "planar_km")
    if is_geo and mode != "road_network":
        raise ApiError(status_code=400, error="INCOMPATIBLE_COORDINATE_MODE", message="latitude/longitude CSV requires road_network mode.")
    if is_cart and mode == "road_network":
        raise ApiError(status_code=400, error="INCOMPATIBLE_COORDINATE_MODE", message="x/y CSV cannot be imported as road_network coordinates.")

    existing_ids = {r[0] for r in db.query(CustomerRecord.id).all()} | {r[0] for r in db.query(DepotRecord.id).all()}
    imported: list[CustomerRecord] = []
    errors: list[str] = []
    skipped = 0

    for line_no, row in enumerate(reader, start=2):
        norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        kind = norm.get("kind", "customer").lower()
        if kind and kind != "customer":
            continue
        cid = norm.get("id", "")
        if not cid:
            errors.append(f"Row {line_no}: missing customer id.")
            skipped += 1
            continue
        if cid in existing_ids:
            errors.append(f"Row {line_no}: duplicate ID '{cid}' skipped.")
            skipped += 1
            continue
        try:
            x_val = float(norm["longitude"] if is_geo else norm["x"])
            y_val = float(norm["latitude"] if is_geo else norm["y"])
            demand_val = int(norm["demand"])
            if demand_val <= 0:
                raise ValueError("demand must be positive")
            if not math.isfinite(x_val) or not math.isfinite(y_val):
                raise ValueError("coordinates must be finite")
            if mode == "road_network" and (not (-90 <= y_val <= 90) or not (-180 <= x_val <= 180)):
                raise ValueError("latitude/longitude out of bounds")
        except (KeyError, ValueError) as exc:
            errors.append(f"Row {line_no} ({cid}): {exc}")
            skipped += 1
            continue

        raw_priority = (norm.get("priority") or "").strip().lower()
        if not raw_priority:
            prio_val = "mandatory"
        elif raw_priority in {"mandatory", "high", "standard"}:
            prio_val = raw_priority
        else:
            errors.append(
                f"Row {line_no} ({cid}): invalid priority '{norm.get('priority')}'; expected mandatory, high, or standard."
            )
            skipped += 1
            continue

        rec = CustomerRecord(
            id=cid,
            name=norm.get("name") or cid,
            x=x_val,
            y=y_val,
            coordinate_mode=mode,
            address=norm.get("address") or "",
            demand=demand_val,
            delivery_status=norm.get("delivery_status") if norm.get("delivery_status") in {"pending", "assigned", "delivered"} else "pending",
            priority=prio_val,
        )
        db.add(rec)
        existing_ids.add(cid)
        imported.append(rec)

    if imported:
        db.commit()
        for rec in imported:
            db.refresh(rec)

    return CustomerBulkImportResponse(
        imported_count=len(imported),
        skipped_count=skipped,
        errors=errors,
        customers=[_customer_to_response(c) for c in imported],
    )


# ---------------------------------------------------------------------------
# MANAGED FLEET OPTIMIZATION (HETEROGENEOUS CAPACITIES)
# ---------------------------------------------------------------------------

@router.post(
    "/managed/optimize",
    response_model=ManagedOptimizationResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
    summary="Optimize deliveries using persistent depots, available vehicles, and heterogeneous capacities",
)
def optimize_managed_fleet(
    request: ManagedOptimizeRequest,
    db: Session = Depends(get_db),
) -> ManagedOptimizationResponse:
    if request.coordinate_mode == "benchmark" and request.allow_partial_dispatch:
        raise ApiError(
            status_code=400,
            error="PARTIAL_DISPATCH_DISABLED_IN_BENCHMARK",
            message="Partial dispatch and dropped visits are prohibited in IFAC benchmark mode.",
        )

    all_depots = db.query(DepotRecord).all()
    all_vehicles = db.query(VehicleRecord).all()
    all_customers = db.query(CustomerRecord).all()

    depot_id_filter = set(request.depot_ids) if request.depot_ids else None
    vehicle_id_filter = set(request.vehicle_ids) if request.vehicle_ids else None
    status_filter = set(request.include_statuses or ["pending"])

    mode_depots = [
        d for d in all_depots
        if d.coordinate_mode == request.coordinate_mode
        and (depot_id_filter is None or d.id in depot_id_filter)
    ]
    active_depots = [d for d in mode_depots if d.is_active]
    inactive_depots_excluded = len(mode_depots) - len(active_depots)
    active_depot_ids = {d.id for d in active_depots}

    selected_customers = [
        c for c in all_customers
        if c.delivery_status in status_filter
    ]
    incompatible_customers = [c.id for c in selected_customers if c.coordinate_mode != request.coordinate_mode]
    if incompatible_customers:
        raise ApiError(
            status_code=400,
            error="INCOMPATIBLE_COORDINATE_MODE",
            message=(
                f"Selected customer deliveries mix coordinate modes; expected '{request.coordinate_mode}'. "
                f"Incompatible IDs: {', '.join(incompatible_customers[:8])}."
            ),
            details=incompatible_customers,
        )

    candidate_vehicles = [
        v for v in all_vehicles
        if vehicle_id_filter is None or v.id in vehicle_id_filter
    ]
    available_vehicles = [
        v for v in candidate_vehicles
        if v.availability_status == "available" and v.depot_id in active_depot_ids
    ]
    unavailable_excluded = len(candidate_vehicles) - len(available_vehicles)

    if not active_depots:
        raise ApiError(
            status_code=422,
            error="NO_ACTIVE_DEPOTS",
            message=f"No active depots exist for coordinate mode '{request.coordinate_mode}'.",
        )
    if not selected_customers:
        raise ApiError(
            status_code=422,
            error="NO_CUSTOMERS",
            message=f"No customers match status filter {sorted(status_filter)}.",
        )
    if not available_vehicles:
        raise ApiError(
            status_code=422,
            error="NO_AVAILABLE_VEHICLES",
            message="No available vehicles are assigned to active depots. Update fleet availability first.",
        )

    max_cap = max(v.capacity for v in available_vehicles)
    total_cap = sum(v.capacity for v in available_vehicles)
    all_domain_customers = [
        Customer(
            id=c.id,
            name=c.name,
            x=c.x,
            y=c.y,
            demand=c.demand,
            priority=getattr(c, "priority", "mandatory"),  # type: ignore[arg-type]
        )
        for c in selected_customers
    ]

    oversized_mandatory = [c.id for c in all_domain_customers if c.demand > max_cap and c.priority == "mandatory"]
    oversized_optional = [c for c in all_domain_customers if c.demand > max_cap and c.priority != "mandatory"]
    oversized_any = [c.id for c in all_domain_customers if c.demand > max_cap]

    if not request.allow_partial_dispatch and oversized_any:
        raise ApiError(
            status_code=422,
            error="CUSTOMER_EXCEEDS_MAX_VEHICLE_CAPACITY",
            message=(
                f"Customer delivery demand exceeds maximum available vehicle capacity ({max_cap}): "
                f"{', '.join(oversized_any[:6])}."
            ),
            details=oversized_any,
        )
    if request.allow_partial_dispatch and oversized_mandatory:
        raise ApiError(
            status_code=422,
            error="MANDATORY_ORDER_EXCEEDS_CAPACITY",
            message=(
                f"Mandatory delivery demand exceeds maximum available vehicle capacity ({max_cap}): "
                f"{', '.join(oversized_mandatory[:6])}. Mandatory orders cannot be dropped."
            ),
            details=oversized_mandatory,
        )

    routable_customers = (
        [c for c in all_domain_customers if c.demand <= max_cap]
        if request.allow_partial_dispatch
        else all_domain_customers
    )
    if not routable_customers:
        raise ApiError(
            status_code=422,
            error="NO_ROUTABLE_CUSTOMERS",
            message=f"All selected deliveries exceed maximum available vehicle capacity ({max_cap}).",
            details=[c.id for c in oversized_optional],
        )

    instance = RoutingInstance(
        name=f"managed_fleet_{request.coordinate_mode}",
        depots=[
            Depot(id=d.id, name=d.name, x=d.x, y=d.y, demand=0)
            for d in active_depots
        ],
        customers=routable_customers,
        vehicle_capacity=max_cap,
        distance_mode=request.coordinate_mode,
    )

    fleet_specs = [
        ManagedVehicleSpec(
            id=v.id,
            vehicle_number=v.vehicle_number,
            depot_id=v.depot_id,
            capacity=v.capacity,
            fuel_efficiency=v.fuel_efficiency,
            cost_per_km=v.cost_per_km,
            powertrain=getattr(v, "powertrain", "conventional"),
            available_range_km=getattr(v, "available_range_km", None),
            reserve_range_km=float(getattr(v, "reserve_range_km", 0.0) or 0.0),
        )
        for v in available_vehicles
    ]

    try:
        dm = (
            resolve_road_distance_matrix(
                instance,
                allow_straight_line_fallback=request.allow_straight_line_fallback,
            )
            if request.coordinate_mode == "road_network"
            else build_distance_matrix(instance)
        )
        used_partial = False
        total_demand_all = sum(c.demand for c in all_domain_customers)

        if not request.allow_partial_dispatch:
            result, fleet_summary = solve_managed_fleet(
                instance=instance,
                fleet=fleet_specs,
                dm=dm,
                inactive_depots_excluded=inactive_depots_excluded,
                unavailable_vehicles_excluded=unavailable_excluded,
                time_limit_seconds=request.time_limit_seconds,
            )
        elif not oversized_optional and total_demand_all <= total_cap:
            try:
                result, fleet_summary = solve_managed_fleet(
                    instance=instance,
                    fleet=fleet_specs,
                    dm=dm,
                    inactive_depots_excluded=inactive_depots_excluded,
                    unavailable_vehicles_excluded=unavailable_excluded,
                    time_limit_seconds=request.time_limit_seconds,
                )
            except ManagedFleetError as strict_exc:
                if strict_exc.code not in {"NO_FEASIBLE_SOLUTION_FOUND", "SOLVER_TIMEOUT", "INSUFFICIENT_FLEET_CAPACITY"}:
                    raise
                strict_warning = (
                    f"Full-coverage attempt did not succeed ({strict_exc.code}): {strict_exc.message} "
                    "Proceeding with opted-in priority-aware partial dispatch."
                )
                used_partial = True
                result, fleet_summary = solve_managed_fleet_partial(
                    all_original_customers=all_domain_customers,
                    routable_instance=instance,
                    oversized_optional_customers=oversized_optional,
                    fleet=fleet_specs,
                    dm=dm,
                    inactive_depots_excluded=inactive_depots_excluded,
                    unavailable_vehicles_excluded=unavailable_excluded,
                    time_limit_seconds=request.time_limit_seconds,
                )
                result = result.model_copy(update={"warnings": [strict_warning, *result.warnings]})
        else:
            used_partial = True
            result, fleet_summary = solve_managed_fleet_partial(
                all_original_customers=all_domain_customers,
                routable_instance=instance,
                oversized_optional_customers=oversized_optional,
                fleet=fleet_specs,
                dm=dm,
                inactive_depots_excluded=inactive_depots_excluded,
                unavailable_vehicles_excluded=unavailable_excluded,
                time_limit_seconds=request.time_limit_seconds,
            )

        if request.coordinate_mode == "road_network" and request.include_route_geometry:
            result = attach_route_geometries(instance, result)
        save_optimization_run(
            db,
            instance=instance,
            result=result,
            planning_mode="managed_fleet_partial" if used_partial else "managed_fleet",
            vehicle_config={
                "type": "heterogeneous",
                "allow_partial_dispatch": request.allow_partial_dispatch,
                "is_partial_plan": used_partial,
                "vehicles": [
                    {
                        "vehicle_number": v.vehicle_number,
                        "depot_id": v.depot_id,
                        "capacity": v.capacity,
                        "fuel_efficiency": v.fuel_efficiency,
                        "cost_per_km": v.cost_per_km,
                        "powertrain": getattr(v, "powertrain", "conventional"),
                        "available_range_km": getattr(v, "available_range_km", None),
                        "reserve_range_km": float(getattr(v, "reserve_range_km", 0.0) or 0.0),
                    }
                    for v in available_vehicles
                ],
            },
            fleet_summary=fleet_summary,
        )
    except RoadRoutingError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
            details=exc.details,
        ) from exc
    except ManagedFleetError as exc:
        raise ApiError(
            status_code=exc.status_code,
            error=exc.code,
            message=exc.message,
            details=exc.details,
        ) from exc

    return ManagedOptimizationResponse(
        instance=instance,
        result=result,
        fleet_summary=fleet_summary,
    )
