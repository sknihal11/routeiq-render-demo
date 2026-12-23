"""Dynamic in-progress simulation disruption rerouting service (strictly separate from pre-dispatch)."""

from __future__ import annotations

import math

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.models import Customer, RoutingInstance
from app.schemas.phase6 import (
    RevisedActiveRoute,
    SimulationDisruptionRequest,
    SimulationDisruptionResponse,
)
from app.services.distance_matrix import compute_haversine_meters, compute_pair_distance
from app.services.metrics_service import (
    display_distance_unit,
    format_source_label,
    raw_to_display_distance,
)

PLANAR_SPEED_KMH = 40.0


class DynamicRerouteError(RuntimeError):
    """Structured error raised for invalid dynamic disruption requests."""

    def __init__(self, *, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _pair_dist_raw(
    a_xy: tuple[float, float],
    b_xy: tuple[float, float],
    mode: RoutingInstance.__annotations__.get("distance_mode", str),  # type: ignore[valid-type]
) -> int:
    if a_xy == b_xy:
        return 0
    if mode == "road_network":
        return compute_haversine_meters(a_xy[1], a_xy[0], b_xy[1], b_xy[0])
    return compute_pair_distance(a_xy[0], a_xy[1], b_xy[0], b_xy[1], mode)  # type: ignore[arg-type]


def _dist_to_sec(raw_dist: int, mode: str) -> float | None:
    if mode == "benchmark":
        return None
    meters_per_sec = (PLANAR_SPEED_KMH * 1000.0) / 3600.0
    return round(raw_dist / meters_per_sec, 1)


def _solve_open_route_from_current_pos(
    *,
    start_xy: tuple[float, float],
    depot_xy: tuple[float, float],
    pending_stops: list[tuple[str, tuple[float, float]]],
    mode: str,
    pickup_first_id: str | None = None,
) -> tuple[list[str], int]:
    """Order remaining stops from start_xy to depot_xy, respecting optional pickup-before-delivery."""
    if not pending_stops:
        return [], _pair_dist_raw(start_xy, depot_xy, mode)
    if len(pending_stops) == 1:
        sid, sxy = pending_stops[0]
        return [sid], _pair_dist_raw(start_xy, sxy, mode) + _pair_dist_raw(sxy, depot_xy, mode)

    # Nodes: 0=start, 1=depot_end, 2..n+1=pending_stops
    coords = [start_xy, depot_xy, *(xy for _, xy in pending_stops)]
    n = len(coords)
    matrix = [
        [_pair_dist_raw(coords[i], coords[j], mode) for j in range(n)]
        for i in range(n)
    ]

    manager = pywrapcp.RoutingIndexManager(n, 1, [0], [1])
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(from_index: int, to_index: int) -> int:
        return matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    cb_idx = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(cb_idx)

    if pickup_first_id is not None:
        stop_ids = [sid for sid, _ in pending_stops]
        if pickup_first_id in stop_ids:
            pickup_node = 2 + stop_ids.index(pickup_first_id)
            pickup_idx = manager.NodeToIndex(pickup_node)
            # Enforce pickup occurs before EVERY other stop in this transfer route.
            order_idx = routing.RegisterTransitCallback(lambda _f, _t: 1)
            routing.AddDimension(order_idx, 0, n + 2, True, "Order")
            order_dim = routing.GetDimensionOrDie("Order")
            for k in range(len(pending_stops)):
                node = 2 + k
                if node == pickup_node:
                    continue
                routing.solver().Add(
                    order_dim.CumulVar(pickup_idx) <= order_dim.CumulVar(manager.NodeToIndex(node))
                )

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    params.time_limit.FromMilliseconds(1500)
    params.log_search = False

    sol = routing.SolveWithParameters(params)
    if sol is None:
        # Safe deterministic fallback: pickup first if requested, then given order.
        ordered = [sid for sid, _ in pending_stops]
        if pickup_first_id in ordered:
            ordered.remove(pickup_first_id)
            ordered.insert(0, pickup_first_id)
        node_map = {sid: 2 + i for i, (sid, _) in enumerate(pending_stops)}
        seq = [0, *(node_map[sid] for sid in ordered), 1]
        total = sum(matrix[a][b] for a, b in zip(seq, seq[1:]))
        return ordered, total

    ordered_ids: list[str] = []
    idx = routing.Start(0)
    total_raw = 0
    while not routing.IsEnd(idx):
        nxt = sol.Value(routing.NextVar(idx))
        f_node = manager.IndexToNode(idx)
        t_node = manager.IndexToNode(nxt)
        total_raw += matrix[f_node][t_node]
        if t_node >= 2:
            ordered_ids.append(pending_stops[t_node - 2][0])
        idx = nxt
    return ordered_ids, total_raw


def _replan(request: SimulationDisruptionRequest) -> SimulationDisruptionResponse:
    """Re-optimize ONLY remaining work from exact mid-simulation vehicle states.

    Cargo physics rules enforced strictly:
    - Completed deliveries are preserved and never duplicated.
    - Broken truck onboard cargo is NEVER silently teleported: marked for manual recovery
      unless allow_rescue_pickup=True sends a surviving truck with sufficient spare capacity
      to the breakdown coordinates BEFORE delivering those transferred stops.
    - New orders require cargo pickup at a depot (truck currently at_depot or explicit reserve truck).
    """
    instance = request.instance
    mode = instance.distance_mode
    unit = display_distance_unit(mode)
    depot_xy = {d.id: (d.x, d.y) for d in instance.depots}
    cust_map = {c.id: c for c in instance.customers}

    # Check completed/pending delivery uniqueness and validate snapshot IDs.
    completed_all: list[str] = []
    seen_completed: set[str] = set()
    seen_pending: set[str] = set()
    for v in request.vehicles:
        if v.depot_id not in depot_xy:
            raise DynamicRerouteError(
                code="UNKNOWN_DEPOT",
                message=f"Vehicle '{v.vehicle_id}' references unknown depot '{v.depot_id}'.",
            )
        if v.remaining_load < 0 or v.remaining_load > v.capacity:
            raise DynamicRerouteError(
                code="INVALID_VEHICLE_LOAD",
                message=(
                    f"Vehicle '{v.vehicle_id}' remaining_load ({v.remaining_load}) must be "
                    f"between 0 and capacity ({v.capacity})."
                ),
            )
        for cid in v.completed_customer_ids:
            if cid not in cust_map:
                raise DynamicRerouteError(
                    code="UNKNOWN_CUSTOMER",
                    message=f"Completed customer '{cid}' does not exist in routing instance.",
                )
            if cid in seen_completed:
                raise DynamicRerouteError(
                    code="DUPLICATE_COMPLETED_DELIVERY",
                    message=f"Completed customer '{cid}' appears on more than one vehicle.",
                )
            seen_completed.add(cid)
            completed_all.append(cid)
        for pid in v.pending_customer_ids:
            if pid not in cust_map:
                raise DynamicRerouteError(
                    code="UNKNOWN_CUSTOMER",
                    message=f"Pending customer '{pid}' does not exist in routing instance.",
                )
            if pid in seen_pending:
                raise DynamicRerouteError(
                    code="DUPLICATE_PENDING_DELIVERY",
                    message=f"Pending customer '{pid}' appears on more than one vehicle.",
                )
            seen_pending.add(pid)
    overlap = sorted(seen_completed & seen_pending)
    if overlap:
        raise DynamicRerouteError(
            code="STOP_BOTH_COMPLETED_AND_PENDING",
            message=f"Customer(s) marked both completed and pending: {', '.join(overlap)}.",
        )

    missing = set(cust_map) - seen_completed - seen_pending
    if missing and request.require_complete_snapshot:
        raise DynamicRerouteError(code="INCOMPLETE_SNAPSHOT", message="Missing customers: " + ", ".join(sorted(missing)))
    warnings: list[str] = []
    if missing:
        warnings.append("Partial fleet snapshot. Outside this calculation: " + ", ".join(sorted(missing)))
    # Compare both plans on the same metric, including current positions and final returns.
    prev_remaining_raw = 0
    seen_vehicles = set()
    for v in request.vehicles:
        if v.vehicle_id in seen_vehicles:
            raise DynamicRerouteError(code="DUPLICATE_VEHICLE", message="Duplicate vehicle ID.")
        seen_vehicles.add(v.vehicle_id)
        xy = (v.current_x, v.current_y)
        if not all(math.isfinite(c) for c in xy) or (mode == "road_network" and
                (abs(v.current_y) > 90 or abs(v.current_x) > 180)):
            raise DynamicRerouteError(code="INVALID_POSITION", message="Invalid vehicle coordinates.")
        if v.status in {"at_depot", "completed"} and _pair_dist_raw(xy, depot_xy[v.depot_id], mode) != 0:
            raise DynamicRerouteError(code="INVALID_POSITION", message="Depot status conflicts with vehicle position.")
        required = sum(cust_map[c].demand for c in v.pending_customer_ids)
        if required > v.remaining_load or (required and v.status in {"returning", "completed"}):
            raise DynamicRerouteError(code="INVALID_CARGO", message=f"Pending deliveries conflict with cargo on {v.vehicle_id}.")
        for cid in v.pending_customer_ids:
            next_xy = (cust_map[cid].x, cust_map[cid].y)
            prev_remaining_raw += _pair_dist_raw(xy, next_xy, mode)
            xy = next_xy
        prev_remaining_raw += _pair_dist_raw(xy, depot_xy[v.depot_id], mode)
    if mode == "road_network":
        warnings.append(
            "Mid-route vehicle positions use great-circle Haversine estimation from current coordinates "
            "at 40.0 km/h (NOT road distances, live GPS, or live traffic). "
            "Savings comparisons against the original road-network plan are disabled."
        )
    elif mode == "planar_km":
        warnings.append("Remaining distances use Euclidean planar_km units at assumed 40.0 km/h.")

    # Never subtract straight-line Haversine remaining distance from an OSRM road-network baseline.
    basis_matched = mode != "road_network"
    disruption_src_label = format_source_label(
        mode,
        "haversine_estimate" if mode == "road_network" else None,
        routing_fallback_used=(mode == "road_network"),
    )

    # ------------------------------------------------------------------
    # 1. CUSTOMER CANCELLATION
    # ------------------------------------------------------------------
    if request.disruption_type == "customer_cancellation":
        cid = (request.cancelled_customer_id or "").strip()
        if not cid:
            raise DynamicRerouteError(code="MISSING_CUSTOMER_ID", message="cancelled_customer_id is required.")
        if cid in seen_completed:
            raise DynamicRerouteError(
                code="ORDER_ALREADY_COMPLETED",
                message=f"Customer '{cid}' has already been delivered and cannot be cancelled.",
            )

        owner = next((v for v in request.vehicles if cid in v.pending_customer_ids), None)
        if owner is None:
            raise DynamicRerouteError(
                code="CUSTOMER_NOT_PENDING",
                message=f"Customer '{cid}' is not pending on any active vehicle.",
            )

        revised_routes: list[RevisedActiveRoute] = []
        total_rev_raw = 0
        for v in request.vehicles:
            new_pending = [pid for pid in v.pending_customer_ids if pid != cid]
            stops_xy = [(pid, (cust_map[pid].x, cust_map[pid].y)) for pid in new_pending if pid in cust_map]
            ordered, route_raw = _solve_open_route_from_current_pos(
                start_xy=(v.current_x, v.current_y),
                depot_xy=depot_xy[v.depot_id],
                pending_stops=stops_xy,
                mode=mode,
                pickup_first_id=v.current_leg_to_id,
            )
            # Cancellation removes the delivery, not the physical cargo.
            load_after = v.remaining_load
            total_rev_raw += route_raw
            revised_routes.append(
                RevisedActiveRoute(
                    vehicle_id=v.vehicle_id,
                    depot_id=v.depot_id,
                    start_x=v.current_x,
                    start_y=v.current_y,
                    completed_stops_preserved=list(v.completed_customer_ids),
                    ordered_pending_stops=ordered,
                    remaining_distance=raw_to_display_distance(route_raw, mode),
                    remaining_duration_seconds=_dist_to_sec(route_raw, mode),
                    remaining_load_after_pickup=load_after,
                )
            )

        add_raw = total_rev_raw - prev_remaining_raw
        return SimulationDisruptionResponse(
            disruption_type="customer_cancellation",
            feasibility_status="feasible",
            cargo_handling_mode="cancelled_stop_removed",
            elapsed_seconds_preserved=request.elapsed_seconds,
            previous_remaining_distance=raw_to_display_distance(prev_remaining_raw, mode),
            revised_remaining_distance=raw_to_display_distance(total_rev_raw, mode),
            additional_distance=(
                (raw_to_display_distance(add_raw, mode) if add_raw >= 0 else round(add_raw / (1.0 if mode == "benchmark" else 1000.0), 6))
                if basis_matched
                else None
            ),
            additional_travel_time_seconds=(
                _dist_to_sec(add_raw, mode) if (basis_matched and mode != "benchmark") else None
            ),
            affected_customers=[cid],
            reassigned_customers=[],
            manual_recovery_customers=[],
            preserved_completed_customers=sorted(completed_all),
            additional_vehicles_required=0,
            capacity_shortfall=0,
            revised_routes=revised_routes,
            distance_unit=unit,
            routing_source="haversine_estimate" if mode == "road_network" else mode,
            source_label=disruption_src_label,
            cost_basis_matched=basis_matched,
            savings_comparison_disabled=not basis_matched,
            message=(
                f"Cancelled pending delivery '{cid}' from {owner.vehicle_id} and re-optimized "
                f"remaining stops. Cancelled cargo returns to the depot. Completed deliveries ({len(completed_all)}) preserved."
            ),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # 2. VEHICLE BREAKDOWN (HONEST CARGO PHYSICS!)
    # ------------------------------------------------------------------
    if request.disruption_type == "vehicle_breakdown":
        vid = (request.affected_vehicle_id or "").strip()
        broken = next((v for v in request.vehicles if v.vehicle_id == vid), None)
        if broken is None:
            raise DynamicRerouteError(code="VEHICLE_NOT_FOUND", message=f"Vehicle '{vid}' not found in simulation snapshot.")
        if broken.status == "completed":
            raise DynamicRerouteError(
                code="VEHICLE_ALREADY_COMPLETED",
                message=f"Vehicle '{vid}' has already completed its route and returned to depot.",
            )

        broken_pending = [pid for pid in broken.pending_customer_ids if pid not in seen_completed]
        broken_cargo = sum(cust_map[pid].demand for pid in broken_pending if pid in cust_map)
        surviving = [v for v in request.vehicles if v.vehicle_id != vid]

        # Default honest behavior: DO NOT teleport cargo from broken truck!
        if not request.allow_rescue_pickup or not broken_pending:
            revised_routes = []
            total_rev_raw = 0
            for v in surviving:
                stops_xy = [(pid, (cust_map[pid].x, cust_map[pid].y)) for pid in v.pending_customer_ids if pid in cust_map]
                ordered, route_raw = _solve_open_route_from_current_pos(
                    start_xy=(v.current_x, v.current_y),
                    depot_xy=depot_xy[v.depot_id],
                    pending_stops=stops_xy,
                    mode=mode,
                    pickup_first_id=v.current_leg_to_id,
                )
                total_rev_raw += route_raw
                revised_routes.append(
                    RevisedActiveRoute(
                        vehicle_id=v.vehicle_id,
                        depot_id=v.depot_id,
                        start_x=v.current_x,
                        start_y=v.current_y,
                        completed_stops_preserved=list(v.completed_customer_ids),
                        ordered_pending_stops=ordered,
                        remaining_distance=raw_to_display_distance(route_raw, mode),
                        remaining_duration_seconds=_dist_to_sec(route_raw, mode),
                        remaining_load_after_pickup=v.remaining_load,
                    )
                )

            add_raw = total_rev_raw - prev_remaining_raw
            return SimulationDisruptionResponse(
                disruption_type="vehicle_breakdown",
                feasibility_status="manual_recovery_required" if broken_pending else "feasible",
                cargo_handling_mode="manual_recovery_required" if broken_pending else "no_cargo_remaining",
                elapsed_seconds_preserved=request.elapsed_seconds,
                previous_remaining_distance=raw_to_display_distance(prev_remaining_raw, mode),
                revised_remaining_distance=raw_to_display_distance(total_rev_raw, mode),
                additional_distance=(
                    round(add_raw / (1.0 if mode == "benchmark" else 1000.0), 6)
                    if basis_matched
                    else None
                ),
                additional_travel_time_seconds=(
                    _dist_to_sec(add_raw, mode) if (basis_matched and mode != "benchmark") else None
                ),
                affected_customers=broken_pending,
                reassigned_customers=[],
                manual_recovery_customers=broken_pending,
                preserved_completed_customers=sorted(completed_all),
                additional_vehicles_required=1 if broken_pending else 0,
                capacity_shortfall=broken_cargo,
                revised_routes=revised_routes,
                distance_unit=unit,
                routing_source="haversine_estimate" if mode == "road_network" else mode,
                source_label=disruption_src_label,
                cost_basis_matched=basis_matched,
                savings_comparison_disabled=not basis_matched,
                message=(
                    f"Vehicle {vid} broke down with {broken_cargo} demand unit(s) across "
                    f"{len(broken_pending)} pending delivery(ies). Onboard cargo was NOT teleported "
                    "to other trucks — those stops are marked for manual recovery/transshipment. "
                    "Enable 'Rescue pickup at breakdown location' if a surviving truck has spare capacity."
                    if broken_pending
                    else f"Vehicle {vid} had no pending cargo; surviving fleet continues unaffected."
                ),
                warnings=warnings,
            )

        # Rescue pickup enabled: find a surviving truck with sufficient spare capacity to visit breakdown site FIRST!
        rescue_candidates = [
            v for v in surviving
            if v.status != "completed" and (v.capacity - v.remaining_load) >= broken_cargo
        ]
        if not rescue_candidates:
            max_spare = max(((v.capacity - v.remaining_load) for v in surviving), default=0)
            shortfall = max(0, broken_cargo - max_spare)
            return SimulationDisruptionResponse(
                disruption_type="vehicle_breakdown",
                feasibility_status="insufficient_capacity",
                cargo_handling_mode="manual_recovery_required",
                elapsed_seconds_preserved=request.elapsed_seconds,
                previous_remaining_distance=raw_to_display_distance(prev_remaining_raw, mode),
                revised_remaining_distance=None,
                additional_distance=None,
                additional_travel_time_seconds=None,
                affected_customers=broken_pending,
                reassigned_customers=[],
                manual_recovery_customers=broken_pending,
                preserved_completed_customers=sorted(completed_all),
                additional_vehicles_required=1,
                capacity_shortfall=shortfall,
                revised_routes=[],
                distance_unit=unit,
                routing_source="haversine_estimate" if mode == "road_network" else mode,
                message=(
                    f"No single surviving truck has enough spare capacity to pick up all {broken_cargo} "
                    f"unit(s) from broken truck {vid} (largest spare capacity: {max_spare}, shortfall: {shortfall}). "
                    "Marked for manual recovery or additional rescue vehicle."
                ),
                warnings=warnings,
            )

        # Choose closest rescue truck to broken truck coordinates.
        rescue = min(
            rescue_candidates,
            key=lambda v: _pair_dist_raw((v.current_x, v.current_y), (broken.current_x, broken.current_y), mode),
        )
        pickup_id = f"PICKUP_{broken.vehicle_id}"
        while pickup_id in cust_map or pickup_id in depot_xy:
            pickup_id += "_"
        revised_routes = []
        total_rev_raw = 0
        for v in surviving:
            if v.vehicle_id == rescue.vehicle_id:
                stops_xy = [
                    (pickup_id, (broken.current_x, broken.current_y)),
                    *(
                        (pid, (cust_map[pid].x, cust_map[pid].y))
                        for pid in [*v.pending_customer_ids, *broken_pending]
                        if pid in cust_map
                    ),
                ]
                ordered, route_raw = _solve_open_route_from_current_pos(
                    start_xy=(v.current_x, v.current_y),
                    depot_xy=depot_xy[v.depot_id],
                    pending_stops=stops_xy,
                    mode=mode,
                    pickup_first_id=pickup_id,
                )
                total_rev_raw += route_raw
                revised_routes.append(
                    RevisedActiveRoute(
                        vehicle_id=v.vehicle_id,
                        depot_id=v.depot_id,
                        start_x=v.current_x,
                        start_y=v.current_y,
                        completed_stops_preserved=list(v.completed_customer_ids),
                        ordered_pending_stops=ordered,
                        remaining_distance=raw_to_display_distance(route_raw, mode),
                        remaining_duration_seconds=_dist_to_sec(route_raw, mode),
                        remaining_load_after_pickup=v.remaining_load + broken_cargo,
                        requires_rescue_pickup_at=pickup_id,
                    )
                )
            else:
                stops_xy = [(pid, (cust_map[pid].x, cust_map[pid].y)) for pid in v.pending_customer_ids if pid in cust_map]
                ordered, route_raw = _solve_open_route_from_current_pos(
                    start_xy=(v.current_x, v.current_y),
                    depot_xy=depot_xy[v.depot_id],
                    pending_stops=stops_xy,
                    mode=mode,
                    pickup_first_id=v.current_leg_to_id,
                )
                total_rev_raw += route_raw
                revised_routes.append(
                    RevisedActiveRoute(
                        vehicle_id=v.vehicle_id,
                        depot_id=v.depot_id,
                        start_x=v.current_x,
                        start_y=v.current_y,
                        completed_stops_preserved=list(v.completed_customer_ids),
                        ordered_pending_stops=ordered,
                        remaining_distance=raw_to_display_distance(route_raw, mode),
                        remaining_duration_seconds=_dist_to_sec(route_raw, mode),
                        remaining_load_after_pickup=v.remaining_load,
                    )
                )

        add_raw = total_rev_raw - prev_remaining_raw
        return SimulationDisruptionResponse(
            disruption_type="vehicle_breakdown",
            feasibility_status="feasible",
            cargo_handling_mode="field_transshipment_pickup",
            elapsed_seconds_preserved=request.elapsed_seconds,
            previous_remaining_distance=raw_to_display_distance(prev_remaining_raw, mode),
            revised_remaining_distance=raw_to_display_distance(total_rev_raw, mode),
            additional_distance=(
                round(add_raw / (1.0 if mode == "benchmark" else 1000.0), 6)
                if basis_matched
                else None
            ),
            additional_travel_time_seconds=(
                _dist_to_sec(add_raw, mode) if (basis_matched and mode != "benchmark") else None
            ),
            affected_customers=broken_pending,
            reassigned_customers=broken_pending,
            manual_recovery_customers=[],
            preserved_completed_customers=sorted(completed_all),
            additional_vehicles_required=0,
            capacity_shortfall=0,
            revised_routes=revised_routes,
            distance_unit=unit,
            routing_source="haversine_estimate" if mode == "road_network" else mode,
            source_label=disruption_src_label,
            cost_basis_matched=basis_matched,
            savings_comparison_disabled=not basis_matched,
            message=(
                f"Rescue truck {rescue.vehicle_id} dispatched to {pickup_id} BEFORE delivering "
                f"{len(broken_pending)} transferred stop(s) ({broken_cargo} units). Cargo transfer "
                "requires explicit pickup at breakdown site."
            ),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # 3. NEW DELIVERY REQUEST (RESPECTS DEPOT CARGO PICKUP!)
    # ------------------------------------------------------------------
    new_cust = request.new_customer
    if new_cust is None:
        raise DynamicRerouteError(code="MISSING_NEW_CUSTOMER", message="new_customer is required.")
    existing_ids = {d.id for d in instance.depots} | {c.id for c in instance.customers}
    if new_cust.id in existing_ids:
        raise DynamicRerouteError(code="DUPLICATE_ID", message=f"Customer ID '{new_cust.id}' already exists.")
    if not math.isfinite(new_cust.x) or not math.isfinite(new_cust.y):
        raise DynamicRerouteError(code="INVALID_COORDINATES", message="New customer coordinates must be finite.")
    if mode == "road_network" and (not (-90 <= new_cust.y <= 90) or not (-180 <= new_cust.x <= 180)):
        raise DynamicRerouteError(code="INVALID_COORDINATES", message="New customer latitude/longitude out of bounds.")

    at_depot_candidates = [
        v for v in request.vehicles
        if v.status == "at_depot" and (v.capacity - v.remaining_load) >= new_cust.demand
    ]
    reserve_depot_id = (request.add_reserve_truck_at_depot or "").strip() or None
    if reserve_depot_id and reserve_depot_id not in depot_xy:
        raise DynamicRerouteError(code="UNKNOWN_DEPOT", message=f"Unknown reserve depot '{reserve_depot_id}'.")

    if not at_depot_candidates and not reserve_depot_id:
        return SimulationDisruptionResponse(
            disruption_type="new_delivery",
            feasibility_status="requires_depot_pickup",
            cargo_handling_mode="depot_pickup_required",
            elapsed_seconds_preserved=request.elapsed_seconds,
            previous_remaining_distance=raw_to_display_distance(prev_remaining_raw, mode),
            revised_remaining_distance=None,
            additional_distance=None,
            additional_travel_time_seconds=None,
            affected_customers=[new_cust.id],
            reassigned_customers=[],
            manual_recovery_customers=[new_cust.id],
            preserved_completed_customers=sorted(completed_all),
            additional_vehicles_required=1,
            capacity_shortfall=0,
            revised_routes=[],
            distance_unit=unit,
            routing_source="haversine_estimate" if mode == "road_network" else mode,
            message=(
                f"All active vehicles are already en route and do not have parcel '{new_cust.id}' "
                f"(demand {new_cust.demand}) onboard. Select a depot to dispatch 1 reserve truck "
                "for valid cargo pickup."
            ),
            warnings=warnings,
        )

    revised_routes = []
    total_rev_raw = 0
    if at_depot_candidates:
        chosen = min(
            at_depot_candidates,
            key=lambda v: _pair_dist_raw(depot_xy[v.depot_id], (new_cust.x, new_cust.y), mode),
        )
        for v in request.vehicles:
            extra = [(new_cust.id, (new_cust.x, new_cust.y))] if v.vehicle_id == chosen.vehicle_id else []
            stops_xy = [
                *( (pid, (cust_map[pid].x, cust_map[pid].y)) for pid in v.pending_customer_ids if pid in cust_map ),
                *extra,
            ]
            ordered, route_raw = _solve_open_route_from_current_pos(
                start_xy=(v.current_x, v.current_y),
                depot_xy=depot_xy[v.depot_id],
                pending_stops=stops_xy,
                mode=mode,
                pickup_first_id=v.current_leg_to_id,
            )
            total_rev_raw += route_raw
            revised_routes.append(
                RevisedActiveRoute(
                    vehicle_id=v.vehicle_id,
                    depot_id=v.depot_id,
                    start_x=v.current_x,
                    start_y=v.current_y,
                    completed_stops_preserved=list(v.completed_customer_ids),
                    ordered_pending_stops=ordered,
                    remaining_distance=raw_to_display_distance(route_raw, mode),
                    remaining_duration_seconds=_dist_to_sec(route_raw, mode),
                    remaining_load_after_pickup=v.remaining_load + (new_cust.demand if extra else 0),
                )
            )
        assigned_label = chosen.vehicle_id
        add_trucks = 0
    else:
        assert reserve_depot_id is not None
        if new_cust.demand > instance.vehicle_capacity:
            return SimulationDisruptionResponse(
                disruption_type="new_delivery",
                feasibility_status="insufficient_capacity",
                cargo_handling_mode="depot_pickup_required",
                elapsed_seconds_preserved=request.elapsed_seconds,
                previous_remaining_distance=raw_to_display_distance(prev_remaining_raw, mode),
                revised_remaining_distance=None,
                additional_distance=None,
                additional_travel_time_seconds=None,
                affected_customers=[new_cust.id],
                reassigned_customers=[],
                manual_recovery_customers=[new_cust.id],
                preserved_completed_customers=sorted(completed_all),
                additional_vehicles_required=1,
                capacity_shortfall=new_cust.demand - instance.vehicle_capacity,
                revised_routes=[],
                distance_unit=unit,
                routing_source="haversine_estimate" if mode == "road_network" else mode,
                message=(
                    f"New delivery '{new_cust.id}' demand ({new_cust.demand}) exceeds reserve truck "
                    f"capacity ({instance.vehicle_capacity})."
                ),
                warnings=warnings,
            )
        for v in request.vehicles:
            stops_xy = [(pid, (cust_map[pid].x, cust_map[pid].y)) for pid in v.pending_customer_ids if pid in cust_map]
            ordered, route_raw = _solve_open_route_from_current_pos(
                start_xy=(v.current_x, v.current_y),
                depot_xy=depot_xy[v.depot_id],
                pending_stops=stops_xy,
                mode=mode,
                pickup_first_id=v.current_leg_to_id,
            )
            total_rev_raw += route_raw
            revised_routes.append(
                RevisedActiveRoute(
                    vehicle_id=v.vehicle_id,
                    depot_id=v.depot_id,
                    start_x=v.current_x,
                    start_y=v.current_y,
                    completed_stops_preserved=list(v.completed_customer_ids),
                    ordered_pending_stops=ordered,
                    remaining_distance=raw_to_display_distance(route_raw, mode),
                    remaining_duration_seconds=_dist_to_sec(route_raw, mode),
                    remaining_load_after_pickup=v.remaining_load,
                )
            )
        res_id = f"V-{reserve_depot_id}-RESCUE"
        while res_id in seen_vehicles:
            res_id += "_"
        r_xy = depot_xy[reserve_depot_id]
        r_dist = _pair_dist_raw(r_xy, (new_cust.x, new_cust.y), mode) * 2
        total_rev_raw += r_dist
        revised_routes.append(
            RevisedActiveRoute(
                vehicle_id=res_id,
                depot_id=reserve_depot_id,
                start_x=r_xy[0],
                start_y=r_xy[1],
                completed_stops_preserved=[],
                ordered_pending_stops=[new_cust.id],
                remaining_distance=raw_to_display_distance(r_dist, mode),
                remaining_duration_seconds=_dist_to_sec(r_dist, mode),
                remaining_load_after_pickup=new_cust.demand,
            )
        )
        assigned_label = f"{res_id} (new reserve truck at depot {reserve_depot_id})"
        add_trucks = 1

    add_raw = total_rev_raw - prev_remaining_raw
    return SimulationDisruptionResponse(
        disruption_type="new_delivery",
        feasibility_status="feasible",
        cargo_handling_mode="depot_pickup_assigned",
        elapsed_seconds_preserved=request.elapsed_seconds,
        previous_remaining_distance=raw_to_display_distance(prev_remaining_raw, mode),
        revised_remaining_distance=raw_to_display_distance(total_rev_raw, mode),
        additional_distance=(
            round(add_raw / (1.0 if mode == "benchmark" else 1000.0), 6)
            if basis_matched
            else None
        ),
        additional_travel_time_seconds=(
            _dist_to_sec(add_raw, mode) if (basis_matched and mode != "benchmark") else None
        ),
        affected_customers=[new_cust.id],
        reassigned_customers=[new_cust.id],
        manual_recovery_customers=[],
        preserved_completed_customers=sorted(completed_all),
        additional_vehicles_required=add_trucks,
        capacity_shortfall=0,
        revised_routes=revised_routes,
        distance_unit=unit,
        routing_source="haversine_estimate" if mode == "road_network" else mode,
        source_label=disruption_src_label,
        cost_basis_matched=basis_matched,
        savings_comparison_disabled=not basis_matched,
        message=(
            f"New order '{new_cust.id}' loaded at depot and assigned to {assigned_label}. "
            f"Completed deliveries ({len(completed_all)}) preserved."
        ),
        warnings=warnings,
    )


def run_simulation_disruption(request: SimulationDisruptionRequest) -> SimulationDisruptionResponse:
    """Check revised coverage, physical pickup order and every open-route leg."""
    from app.services.network_disruption_service import (
        _ev_remaining_total_km, _ev_remaining_usable_meters, run_network_disruption,
    )

    if request.disruption_type in {"blocked_connection", "traffic_delay"}:

        return run_network_disruption(request)
    if request.disruption_type == "customer_cancellation" and any(
        v.status in {"in_transit", "delivering"} and v.current_leg_to_id == (request.cancelled_customer_id or "").strip()
        for v in request.vehicles
    ):
        raise DynamicRerouteError(code="COMMITTED_STOP", message="Cannot cancel a committed stop. Select a later order.")
    result = _replan(request)
    if request.disruption_type in {"new_delivery", "customer_cancellation"}:
        result.savings_comparison_disabled = True
        result.additional_distance = None
        result.additional_travel_time_seconds = None
    if result.feasibility_status != "feasible":
        return result
    mode = request.instance.distance_mode
    coords = {node.id: (node.x, node.y) for node in (*request.instance.customers, *request.instance.depots)}
    vehicles = {v.vehicle_id: v for v in request.vehicles}
    expected = {c for v in request.vehicles for c in v.pending_customer_ids}
    if request.disruption_type == "customer_cancellation":
        expected.remove(request.cancelled_customer_id.strip())
    elif request.disruption_type == "new_delivery":
        customer = request.new_customer
        expected.add(customer.id)
        coords[customer.id] = (customer.x, customer.y)

    deliveries = []
    total = 0
    for route in result.revised_routes:
        vehicle = vehicles.get(route.vehicle_id)
        capacity = vehicle.capacity if vehicle else request.instance.vehicle_capacity
        if route.remaining_load_after_pickup > capacity or (vehicle and vehicle.depot_id != route.depot_id):
            raise DynamicRerouteError(code="INVALID_REPLAN", message="Revised route violates fleet constraints.")
        pickup = route.requires_rescue_pickup_at
        if pickup:
            broken = vehicles[request.affected_vehicle_id.strip()]
            coords[pickup] = (broken.current_x, broken.current_y)
            if route.ordered_pending_stops[:1] != [pickup]:
                raise DynamicRerouteError(code="INVALID_REPLAN", message="Rescue must precede deliveries.")
        deliveries.extend(c for c in route.ordered_pending_stops if c != pickup)
        points = [(route.start_x, route.start_y), *(coords[c] for c in route.ordered_pending_stops),
                  coords[route.depot_id]]
        legs = [_pair_dist_raw(a, b, mode) for a, b in zip(points, points[1:])]
        if raw_to_display_distance(sum(legs), mode) != route.remaining_distance:
            raise DynamicRerouteError(code="INVALID_REPLAN", message="Remaining distance does not match legs.")
        if vehicle:
            target = vehicle.current_leg_to_id
            if target and vehicle.status in {"in_transit", "returning", "delivering"}:
                if (route.ordered_pending_stops or [route.depot_id])[0] != target:
                    raise DynamicRerouteError(code="COMMITTED_STOP", message="Finish the committed leg before changing the pickup.")
            if mode != "benchmark" and vehicle.powertrain == "ev":
                limit = _ev_remaining_usable_meters(vehicle, mode)
                available = _ev_remaining_total_km(vehicle)
                if limit is None or available is None or sum(legs) > limit:
                    raise DynamicRerouteError(
                        code="EV_RANGE_INFEASIBLE",
                        message=f"Cannot verify EV reserve on return for {vehicle.vehicle_id}.",
                    )
                route.projected_return_range_km = round(available - sum(legs) / 1000, 6)
        route.leg_distances = [raw_to_display_distance(leg, mode) for leg in legs]
        total += sum(legs)
    if (set(deliveries) != expected or len(deliveries) != len(expected)
            or raw_to_display_distance(total, mode) != result.revised_remaining_distance):
        raise DynamicRerouteError(code="INVALID_REPLAN", message="Invalid remaining coverage or distance.")
    return result
