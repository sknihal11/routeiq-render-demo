"""Stateless in-memory runner for versioned local demo scenario presets (never writes SQLite)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models import Customer, Depot, OptimizationResult, RoutingInstance
from app.schemas.management import ManagedFleetSummary
from app.schemas.phase6 import (
    SimulationDisruptionRequest,
    SimulationDisruptionResponse,
    SimulationVehicleSnapshot,
)
from app.services.distance_matrix import build_distance_matrix
from app.services.dynamic_reroute_service import DynamicRerouteError, run_simulation_disruption
from app.services.managed_fleet_solver import (
    ManagedFleetError,
    ManagedVehicleSpec,
    ev_usable_range_km,
    ev_usable_range_meters,
    solve_managed_fleet,
)
from app.services.network_disruption_service import run_network_disruption
from app.services.partial_dispatch_service import solve_managed_fleet_partial
from app.services.time_window_service import solve_with_time_windows

REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_FIXTURES_DIR = REPO_ROOT / "datasets" / "demo_scenarios"
ALLOWED_SCENARIO_IDS = ("disaster_relief", "ecommerce_rush", "green_logistics")

ScenarioPresetId = Literal["disaster_relief", "ecommerce_rush", "green_logistics"]
EcommerceEventType = Literal["none", "blocked_connection", "traffic_delay", "customer_cancellation"]


class DemoScenarioSummary(BaseModel):
    schema_version: str
    scenario_id: ScenarioPresetId
    title: str
    tagline: str
    description: str
    synthetic: bool = True
    distance_mode: str
    offline_ready: bool = True
    depot_count: int
    customer_count: int
    total_demand: int
    reproducible_event: dict[str, Any]


class DemoScenarioRunRequest(BaseModel):
    scenario_id: ScenarioPresetId
    # Disaster relief controls
    allow_partial_dispatch: bool = False
    include_reserve_vehicle: bool = False
    reserve_depot_id: str | None = None
    # E-commerce rush controls
    event_type: EcommerceEventType = "none"
    block_reverse_direction: bool = True
    delay_minutes: float = Field(default=45.0, gt=0.0, le=240.0)
    # Green logistics controls
    ev_only: bool = False
    time_limit_seconds: float = Field(default=3.0, ge=0.5, le=15.0)


class EvRoundTripCheck(BaseModel):
    customer_id: str
    customer_name: str | None = None
    demand: int
    outbound_km: float
    return_km: float
    round_trip_km: float
    ev_usable_km: float
    ev_delta_km: float
    fits_ev_outbound: bool
    fits_ev_round_trip: bool


class RuntimeSelectedEvent(BaseModel):
    event_type: EcommerceEventType
    vehicle_id: str
    from_id: str
    to_id: str
    cancelled_customer_id: str | None = None
    block_reverse_direction: bool = False
    delay_minutes: float | None = None
    selection_basis: str


class DemoScenarioRunResponse(BaseModel):
    schema_version: str
    scenario_id: ScenarioPresetId
    title: str
    synthetic: bool = True
    offline_ready: bool = True
    isolated_session: bool = True
    outcome: Literal[
        "feasible",
        "partial_plan",
        "capacity_shortfall",
        "ev_range_infeasible",
        "disruption_infeasible",
    ]
    message: str
    instance: RoutingInstance
    result: OptimizationResult | None = None
    fleet_summary: ManagedFleetSummary | None = None
    shortfall_units: int = 0
    total_capacity: int = 0
    total_demand: int = 0
    reserve_vehicle_added: bool = False
    reserve_depot_id: str | None = None
    fleet_specs_display: list[dict[str, Any]] = Field(default_factory=list)
    ev_round_trip_checks: list[EvRoundTripCheck] = Field(default_factory=list)
    selected_event: RuntimeSelectedEvent | None = None
    disruption_response: SimulationDisruptionResponse | None = None
    warnings: list[str] = Field(default_factory=list)


def _load_fixture(scenario_id: str) -> dict[str, Any]:
    if scenario_id not in ALLOWED_SCENARIO_IDS:
        raise KeyError(f"Unknown demo scenario '{scenario_id}'.")
    path = DEMO_FIXTURES_DIR / f"{scenario_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Demo fixture missing: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("synthetic", False):
        raise ValueError(f"Demo fixture '{scenario_id}' must explicitly set synthetic=true.")
    return data


def list_demo_scenarios() -> list[DemoScenarioSummary]:
    items: list[DemoScenarioSummary] = []
    for sid in ALLOWED_SCENARIO_IDS:
        fx = _load_fixture(sid)
        customers = fx.get("customers", [])
        items.append(
            DemoScenarioSummary(
                schema_version=str(fx["schema_version"]),
                scenario_id=sid,  # type: ignore[arg-type]
                title=str(fx["title"]),
                tagline=str(fx["tagline"]),
                description=str(fx["description"]),
                synthetic=True,
                distance_mode=str(fx["distance_mode"]),
                offline_ready=bool(fx.get("offline_ready", True)),
                depot_count=len(fx.get("depots", [])),
                customer_count=len(customers),
                total_demand=sum(int(c["demand"]) for c in customers),
                reproducible_event=dict(fx.get("reproducible_event", {})),
            )
        )
    return items


def _build_vehicle_spec(raw: dict[str, Any], *, depot_override: str | None = None) -> ManagedVehicleSpec:
    return ManagedVehicleSpec(
        id=str(raw["id"]),
        vehicle_number=str(raw["vehicle_number"]),
        depot_id=depot_override or str(raw["depot_id"]),
        capacity=int(raw["capacity"]),
        fuel_efficiency=float(raw["fuel_efficiency"]),
        cost_per_km=float(raw["cost_per_km"]),
        powertrain=str(raw.get("powertrain", "conventional")),
        available_range_km=(
            float(raw["available_range_km"]) if raw.get("available_range_km") is not None else None
        ),
        reserve_range_km=float(raw.get("reserve_range_km", 0.0)),
    )


def _spec_display(spec: ManagedVehicleSpec) -> dict[str, Any]:
    return {
        "id": spec.id,
        "vehicle_number": spec.vehicle_number,
        "depot_id": spec.depot_id,
        "capacity": spec.capacity,
        "powertrain": spec.powertrain,
        "fuel_efficiency": spec.fuel_efficiency,
        "cost_per_km": spec.cost_per_km,
        "available_range_km": spec.available_range_km,
        "reserve_range_km": spec.reserve_range_km,
        "usable_range_km": ev_usable_range_km(spec),
    }


def _build_depots(fx: dict[str, Any]) -> list[Depot]:
    return [
        Depot(
            id=str(d["id"]),
            name=d.get("name"),
            x=float(d["x"]),
            y=float(d["y"]),
            operating_hours_start=d.get("operating_hours_start"),
            operating_hours_end=d.get("operating_hours_end"),
        )
        for d in fx["depots"]
    ]


def _build_customers(fx: dict[str, Any]) -> list[Customer]:
    return [
        Customer(
            id=str(c["id"]),
            name=c.get("name"),
            x=float(c["x"]),
            y=float(c["y"]),
            demand=int(c["demand"]),
            priority=str(c.get("priority", "mandatory")),  # type: ignore[arg-type]
            delivery_window_start=c.get("delivery_window_start"),
            delivery_window_end=c.get("delivery_window_end"),
            service_duration_minutes=int(c.get("service_duration_minutes", 0)),
        )
        for c in fx["customers"]
    ]


def _run_disaster_relief(fx: dict[str, Any], req: DemoScenarioRunRequest) -> DemoScenarioRunResponse:
    depots = _build_depots(fx)
    customers = _build_customers(fx)
    valid_depot_ids = {d.id for d in depots}
    fleet = [_build_vehicle_spec(v) for v in fx["vehicles"]]
    reserve_depot = None
    if req.include_reserve_vehicle:
        raw_res = fx["reserve_vehicle"]
        chosen = req.reserve_depot_id or str(raw_res["depot_id"])
        if chosen not in valid_depot_ids:
            chosen = str(raw_res["depot_id"])
        reserve_depot = chosen
        fleet.append(_build_vehicle_spec(raw_res, depot_override=chosen))

    total_cap = sum(v.capacity for v in fleet)
    total_demand = sum(c.demand for c in customers)
    inst = RoutingInstance(
        name="demo_disaster_relief",
        depots=depots,
        customers=customers,
        vehicle_capacity=max(v.capacity for v in fleet),
        distance_mode="planar_km",
    )
    dm = build_distance_matrix(inst)
    fleet_disp = [_spec_display(v) for v in fleet]

    try:
        result, summary = solve_managed_fleet(
            instance=inst,
            fleet=fleet,
            dm=dm,
            time_limit_seconds=req.time_limit_seconds,
        )
        return DemoScenarioRunResponse(
            schema_version=str(fx["schema_version"]),
            scenario_id="disaster_relief",
            title=str(fx["title"]),
            outcome="feasible",
            message=(
                f"Full coverage achieved: {total_demand}/{total_demand} units served across "
                f"{result.optimized.total_trucks} truck(s) (capacity {total_cap} units"
                + (f", includes 2-unit reserve at {reserve_depot}" if req.include_reserve_vehicle else "")
                + ")."
            ),
            instance=inst,
            result=result,
            fleet_summary=summary,
            shortfall_units=0,
            total_capacity=total_cap,
            total_demand=total_demand,
            reserve_vehicle_added=req.include_reserve_vehicle,
            reserve_depot_id=reserve_depot,
            fleet_specs_display=fleet_disp,
            warnings=["Synthetic offline demo preset (planar_km). Your persistent managed fleet was not modified."],
        )
    except ManagedFleetError as exc:
        if exc.code == "INSUFFICIENT_FLEET_CAPACITY":
            shortfall = max(0, total_demand - total_cap)
            if not req.allow_partial_dispatch:
                return DemoScenarioRunResponse(
                    schema_version=str(fx["schema_version"]),
                    scenario_id="disaster_relief",
                    title=str(fx["title"]),
                    outcome="capacity_shortfall",
                    message=exc.message,
                    instance=inst,
                    shortfall_units=shortfall,
                    total_capacity=total_cap,
                    total_demand=total_demand,
                    reserve_vehicle_added=req.include_reserve_vehicle,
                    reserve_depot_id=reserve_depot,
                    fleet_specs_display=fleet_disp,
                    warnings=[
                        "Strict full coverage rejected the 12 vs 10 capacity shortfall.",
                        "Enable partial dispatch explicitly to inspect prioritized partial service, or add the 2-unit reserve vehicle for full coverage.",
                    ],
                )
            p_res, p_sum = solve_managed_fleet_partial(
                routable_instance=inst,
                all_original_customers=customers,
                oversized_optional_customers=[],
                fleet=fleet,
                dm=dm,
                time_limit_seconds=req.time_limit_seconds,
            )
            ps = p_res.partial_plan_summary
            unassigned_str = ", ".join(o.id for o in (ps.unassigned_orders if ps else [])) or "none"
            return DemoScenarioRunResponse(
                schema_version=str(fx["schema_version"]),
                scenario_id="disaster_relief",
                title=str(fx["title"]),
                outcome="partial_plan",
                message=(
                    f"Partial plan generated: serving {ps.served_customer_count if ps else 0}/"
                    f"{ps.total_customer_count if ps else len(customers)} orders "
                    f"(unassigned: {unassigned_str}, unmet demand: {ps.unmet_demand if ps else shortfall}). "
                    "Add the 2-unit reserve truck before dispatch for full coverage."
                ),
                instance=inst,
                result=p_res,
                fleet_summary=p_sum,
                shortfall_units=shortfall,
                total_capacity=total_cap,
                total_demand=total_demand,
                reserve_vehicle_added=req.include_reserve_vehicle,
                reserve_depot_id=reserve_depot,
                fleet_specs_display=fleet_disp,
                warnings=[
                    "Synthetic offline demo preset (planar_km). Your persistent managed fleet was not modified.",
                    "Partial dispatch is shown explicitly; omitted deliveries are never hidden or counted as savings.",
                ],
            )
        raise


def _pick_runtime_leg(result: OptimizationResult) -> tuple[str, str, str, str]:
    """Select an actual non-depot directed customer-to-customer leg from the solved route at runtime."""
    depot_ids = {r.depot_id for r in result.optimized.routes}
    candidates = sorted(
        result.optimized.routes,
        key=lambda r: (len(r.ordered_stops), r.vehicle_id),
        reverse=True,
    )
    for rt in candidates:
        inner = [s for s in rt.ordered_stops[1:-1] if s not in depot_ids]
        if len(inner) >= 2:
            # Prefer a middle directed customer-to-customer leg so alternate routes exist.
            return (
                rt.vehicle_id,
                inner[0],
                inner[1],
                f"Selected directed leg '{inner[0]} -> {inner[1]}' from solved route {rt.vehicle_id} ({len(inner)} stops).",
            )
    for rt in candidates:
        if len(rt.ordered_stops) >= 3:
            return (
                rt.vehicle_id,
                rt.ordered_stops[1],
                rt.ordered_stops[2],
                f"Selected directed leg '{rt.ordered_stops[1]} -> {rt.ordered_stops[2]}' from solved route {rt.vehicle_id}.",
            )
    raise ValueError("Solved E-commerce Rush routes contain no selectable future leg.")


def _run_ecommerce_rush(fx: dict[str, Any], req: DemoScenarioRunRequest) -> DemoScenarioRunResponse:
    depots = _build_depots(fx)
    customers = _build_customers(fx)
    inst = RoutingInstance(
        name="demo_ecommerce_rush",
        depots=depots,
        customers=customers,
        vehicle_capacity=int(fx["vehicle_capacity"]),
        distance_mode="planar_km",
        dispatch_start_minutes=int(fx.get("dispatch_start_minutes", 480)),
    )
    dm = build_distance_matrix(inst)
    speed = float(fx.get("assumed_speed_kmh", 40.0))
    base_result = solve_with_time_windows(
        inst,
        dm=dm,
        assumed_speed_kmh=speed,
        dispatch_start_minutes=inst.dispatch_start_minutes,
        time_limit_seconds=req.time_limit_seconds,
    )

    veh_id, from_id, to_id, basis = _pick_runtime_leg(base_result)
    selected_event: RuntimeSelectedEvent | None = None
    disruption_res: SimulationDisruptionResponse | None = None
    outcome: Literal["feasible", "disruption_infeasible"] = "feasible"
    message = (
        f"Solved {len(customers)} time-windowed orders across {base_result.optimized.total_trucks} routes "
        f"({base_result.optimized.total_distance:.3f} km total). Runtime target leg ready: {from_id} → {to_id} ({veh_id})."
    )
    warnings = [
        "Synthetic offline demo preset (planar_km, 40 km/h constant speed assumption — not live traffic).",
        "Your persistent managed fleet and history were not modified.",
    ]

    if req.event_type != "none":
        depot_map = {d.id: d for d in depots}
        origin_sec = (inst.dispatch_start_minutes or 480) * 60
        veh_snaps = [
            SimulationVehicleSnapshot(
                vehicle_id=rt.vehicle_id,
                depot_id=rt.depot_id,
                capacity=rt.capacity or inst.vehicle_capacity,
                current_x=depot_map[rt.depot_id].x,
                current_y=depot_map[rt.depot_id].y,
                status="at_depot",
                completed_customer_ids=[],
                pending_customer_ids=list(rt.ordered_stops[1:-1]),
                remaining_load=rt.total_load,
                previous_remaining_distance_km=rt.total_distance,
                departure_depot_id=rt.depot_id,
                route_departure_seconds=(
                    rt.stop_schedules[0].departure_seconds
                    if rt.stop_schedules
                    else origin_sec
                ),
            )
            for rt in base_result.optimized.routes
        ]

        if req.event_type == "customer_cancellation":
            selected_event = RuntimeSelectedEvent(
                event_type="customer_cancellation",
                vehicle_id=veh_id,
                from_id=from_id,
                to_id=to_id,
                cancelled_customer_id=to_id,
                selection_basis=f"Fallback cancellation workflow targeting pending stop '{to_id}' on {veh_id}.",
            )
            disruption_res = run_simulation_disruption(
                SimulationDisruptionRequest(
                    instance=inst,
                    disruption_type="customer_cancellation",
                    elapsed_seconds=0.0,
                    cancelled_customer_id=to_id,
                    schedule_origin_seconds=origin_sec,
                    assumed_speed_kmh=speed,
                    time_limit_seconds=req.time_limit_seconds,
                    vehicles=veh_snaps,
                    require_complete_snapshot=True,
                )
            )
        elif req.event_type == "blocked_connection":
            selected_event = RuntimeSelectedEvent(
                event_type="blocked_connection",
                vehicle_id=veh_id,
                from_id=from_id,
                to_id=to_id,
                block_reverse_direction=req.block_reverse_direction,
                selection_basis=basis,
            )
            disruption_res = run_network_disruption(
                SimulationDisruptionRequest(
                    instance=inst,
                    disruption_type="blocked_connection",
                    elapsed_seconds=0.0,
                    blocked_from_id=from_id,
                    blocked_to_id=to_id,
                    block_reverse_direction=req.block_reverse_direction,
                    schedule_origin_seconds=origin_sec,
                    assumed_speed_kmh=speed,
                    time_limit_seconds=req.time_limit_seconds,
                    vehicles=veh_snaps,
                    require_complete_snapshot=True,
                )
            )
        else:  # traffic_delay
            selected_event = RuntimeSelectedEvent(
                event_type="traffic_delay",
                vehicle_id=veh_id,
                from_id=from_id,
                to_id=to_id,
                delay_minutes=req.delay_minutes,
                selection_basis=basis,
            )
            disruption_res = run_network_disruption(
                SimulationDisruptionRequest(
                    instance=inst,
                    disruption_type="traffic_delay",
                    elapsed_seconds=0.0,
                    delay_from_id=from_id,
                    delay_to_id=to_id,
                    delay_reverse_direction=False,
                    delay_minutes=req.delay_minutes,
                    schedule_origin_seconds=origin_sec,
                    assumed_speed_kmh=speed,
                    time_limit_seconds=req.time_limit_seconds,
                    vehicles=veh_snaps,
                    require_complete_snapshot=True,
                )
            )

        if disruption_res is not None:
            if disruption_res.feasibility_status != "feasible":
                outcome = "disruption_infeasible"
            message = disruption_res.message

    return DemoScenarioRunResponse(
        schema_version=str(fx["schema_version"]),
        scenario_id="ecommerce_rush",
        title=str(fx["title"]),
        outcome=outcome,
        message=message,
        instance=inst,
        result=base_result,
        total_capacity=inst.vehicle_capacity * base_result.optimized.total_trucks,
        total_demand=sum(c.demand for c in customers),
        selected_event=selected_event,
        disruption_response=disruption_res,
        warnings=warnings,
    )


def _run_green_logistics(fx: dict[str, Any], req: DemoScenarioRunRequest) -> DemoScenarioRunResponse:
    depots = _build_depots(fx)
    all_customers = _build_customers(fx)
    all_specs = [_build_vehicle_spec(v) for v in fx["vehicles"]]
    ev_spec = next(v for v in all_specs if v.powertrain == "ev")
    fleet = [ev_spec] if req.ev_only else all_specs
    # When testing EV-only feasibility, evaluate the 8 km order (demand 6 <= EV cap 10)
    # so the failure is strictly the 16 km round-trip range violation, not capacity shortfall.
    customers = (
        [c for c in all_customers if c.id == "GL-C-FAR"]
        if req.ev_only
        else all_customers
    )

    inst = RoutingInstance(
        name="demo_green_logistics",
        depots=depots,
        customers=customers,
        vehicle_capacity=max(v.capacity for v in fleet),
        distance_mode="planar_km",
    )
    dm = build_distance_matrix(inst)
    full_dm = (
        build_distance_matrix(
            RoutingInstance(
                name="demo_green_logistics_full",
                depots=depots,
                customers=all_customers,
                vehicle_capacity=max(v.capacity for v in all_specs),
                distance_mode="planar_km",
            )
        )
        if req.ev_only
        else dm
    )
    ev_usable_m = ev_usable_range_meters(ev_spec, "planar_km") or 0
    ev_usable_km = ev_usable_m / 1000.0
    home_id = ev_spec.depot_id

    checks: list[EvRoundTripCheck] = []
    for c in all_customers:
        out_m = full_dm.get_distance(home_id, c.id)
        ret_m = full_dm.get_distance(c.id, home_id)
        rt_m = out_m + ret_m
        checks.append(
            EvRoundTripCheck(
                customer_id=c.id,
                customer_name=c.name,
                demand=c.demand,
                outbound_km=round(out_m / 1000.0, 3),
                return_km=round(ret_m / 1000.0, 3),
                round_trip_km=round(rt_m / 1000.0, 3),
                ev_usable_km=round(ev_usable_km, 3),
                ev_delta_km=round((rt_m - ev_usable_m) / 1000.0, 3),
                fits_ev_outbound=out_m <= ev_usable_m,
                fits_ev_round_trip=rt_m <= ev_usable_m,
            )
        )

    fleet_disp = [_spec_display(v) for v in fleet]
    total_cap = sum(v.capacity for v in fleet)
    total_demand = sum(c.demand for c in customers)
    warnings = [
        "Synthetic offline demo preset (planar_km). EV range uses a distance-budget model only (not battery physics, charging optimization, or measured emissions).",
        "Diesel fuel and cost calculations are strictly excluded for EVs. Your persistent managed fleet was not modified.",
    ]

    try:
        result, summary = solve_managed_fleet(
            instance=inst,
            fleet=fleet,
            dm=dm,
            time_limit_seconds=req.time_limit_seconds,
        )
        return DemoScenarioRunResponse(
            schema_version=str(fx["schema_version"]),
            scenario_id="green_logistics",
            title=str(fx["title"]),
            outcome="feasible",
            message=(
                f"Mixed-fleet solve complete ({result.selected_algorithm}): "
                + ", ".join(
                    f"{r.vehicle_id} → {' → '.join(r.ordered_stops[1:-1])} ({r.total_distance:.3f} km"
                    + (f", EV ret {r.projected_return_range_km:.3f} km)" if r.projected_return_range_km is not None else ")")
                    for r in result.optimized.routes
                )
                + "."
            ),
            instance=inst,
            result=result,
            fleet_summary=summary,
            total_capacity=total_cap,
            total_demand=total_demand,
            fleet_specs_display=fleet_disp,
            ev_round_trip_checks=checks,
            warnings=warnings,
        )
    except ManagedFleetError as exc:
        if exc.code in {"EV_RANGE_INFEASIBLE", "INSUFFICIENT_FLEET_CAPACITY"}:
            return DemoScenarioRunResponse(
                schema_version=str(fx["schema_version"]),
                scenario_id="green_logistics",
                title=str(fx["title"]),
                outcome="ev_range_infeasible" if exc.code == "EV_RANGE_INFEASIBLE" else "capacity_shortfall",
                message=exc.message,
                instance=inst,
                shortfall_units=max(0, total_demand - total_cap),
                total_capacity=total_cap,
                total_demand=total_demand,
                fleet_specs_display=fleet_disp,
                ev_round_trip_checks=checks,
                warnings=warnings,
            )
        raise


def run_demo_scenario(req: DemoScenarioRunRequest) -> DemoScenarioRunResponse:
    fx = _load_fixture(req.scenario_id)
    try:
        if req.scenario_id == "disaster_relief":
            return _run_disaster_relief(fx, req)
        if req.scenario_id == "ecommerce_rush":
            return _run_ecommerce_rush(fx, req)
        return _run_green_logistics(fx, req)
    except DynamicRerouteError:
        raise
