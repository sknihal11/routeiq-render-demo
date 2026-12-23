"""Heterogeneous fixed-fleet solver for RouteIQ 2.0 Phase 4 managed fleet mode."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.models import (
    CandidateSolution,
    OptimizationResult,
    Route,
    RoutingInstance,
    ValidationResult,
)
from app.schemas.management import (
    ManagedFleetSummary,
    ManagedVehicleCostBreakdown,
)
from app.services.distance_matrix import DistanceMatrix
from app.services.local_search import _best_insertion, _removal_delta, two_opt_route
from app.services.metrics_service import (
    compute_metrics,
    compute_node_demands,
    compute_route_duration,
    compute_route_raw_distance,
    display_distance_unit,
    format_source_label,
    raw_to_display_distance,
)
from app.services.optimization_solver import (
    ALGORITHM_DISPLAY_NAMES,
    ORTOOLS_STATUS_MAP,
    _compute_signed_improvement_pct,
)


@dataclass(frozen=True)
class ManagedVehicleSpec:
    """Actual persistent vehicle participating in a heterogeneous solve."""

    id: str
    vehicle_number: str
    depot_id: str
    capacity: int
    fuel_efficiency: float
    cost_per_km: float
    powertrain: str = "conventional"
    available_range_km: float | None = None
    reserve_range_km: float = 0.0


def ev_usable_range_km(spec: ManagedVehicleSpec) -> float | None:
    if spec.powertrain != "ev" or spec.available_range_km is None:
        return None
    val = Decimal(str(spec.available_range_km)) - Decimal(str(spec.reserve_range_km))
    return float(max(Decimal("0"), val))


def ev_usable_range_meters(spec: ManagedVehicleSpec, distance_mode: str) -> int | None:
    """Conservative integer metre conversion for km modes only (never converts benchmark units)."""
    if distance_mode == "benchmark" or spec.powertrain != "ev" or spec.available_range_km is None:
        return None
    usable_m = (Decimal(str(spec.available_range_km)) - Decimal(str(spec.reserve_range_km))) * Decimal("1000")
    return max(0, int(usable_m.to_integral_value(rounding=ROUND_FLOOR)))


def _nonbinding_range_bound_meters(dm: DistanceMatrix, ev_limits: Sequence[int]) -> int:
    row_max_sum = sum((max(row) for row in dm.matrix if row), 0)
    max_ev = max(ev_limits, default=0)
    return min(10**14, max(row_max_sum * 2 + 1000, max_ev + 1000, 1_000_000))


class ManagedFleetError(RuntimeError):
    """Structured error raised when managed fleet optimization cannot proceed."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int = 422,
        details: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or []


HeteroRoute = tuple[ManagedVehicleSpec, int, list[int]]


def _build_hetero_solution(
    *,
    algorithm: str,
    routes_in: Sequence[HeteroRoute],
    instance: RoutingInstance,
    dm: DistanceMatrix,
) -> CandidateSolution:
    demands = compute_node_demands(instance, dm)
    routes: list[Route] = []
    customer_depot_assignments: dict[str, str] = {}
    total_distance_raw = 0
    total_demand = 0
    total_used_capacity = 0

    for vehicle, depot_idx, customer_indices in routes_in:
        if not customer_indices:
            continue
        depot_id = dm.index_to_node_id[depot_idx]
        ordered_stops = [
            depot_id,
            *(dm.index_to_node_id[idx] for idx in customer_indices),
            depot_id,
        ]
        total_load = sum(demands[idx] for idx in customer_indices)
        cap = vehicle.capacity
        remaining = max(0, cap - total_load)
        raw_total, raw_legs = compute_route_raw_distance(depot_idx, customer_indices, dm)
        total_dur, leg_durs = compute_route_duration(depot_idx, customer_indices, dm)
        util = min(100.0, round((total_load / cap) * 100.0, 4)) if cap > 0 else 0.0
        disp_total = raw_to_display_distance(raw_total, instance.distance_mode)
        is_km = instance.distance_mode != "benchmark"
        is_ev_km = is_km and vehicle.powertrain == "ev" and vehicle.available_range_km is not None
        usable_km = ev_usable_range_km(vehicle) if is_ev_km else None
        proj_return = (
            round(float(vehicle.available_range_km) - disp_total, 3)
            if is_ev_km and vehicle.available_range_km is not None
            else None
        )

        routes.append(
            Route(
                vehicle_id=vehicle.vehicle_number,
                depot_id=depot_id,
                ordered_stops=ordered_stops,
                total_load=total_load,
                remaining_capacity=remaining,
                capacity=cap,
                total_distance=disp_total,
                utilization_percentage=util,
                leg_distances=[raw_to_display_distance(leg, instance.distance_mode) for leg in raw_legs],
                total_duration_seconds=total_dur,
                leg_durations_seconds=leg_durs,
                powertrain=vehicle.powertrain if is_km else None,  # type: ignore[arg-type]
                available_range_km=vehicle.available_range_km if is_ev_km else None,
                reserve_range_km=vehicle.reserve_range_km if is_ev_km else None,
                usable_range_km=usable_km,
                projected_return_range_km=proj_return,
            )
        )
        total_distance_raw += raw_total
        total_demand += total_load
        total_used_capacity += cap
        for idx in customer_indices:
            customer_depot_assignments[dm.index_to_node_id[idx]] = depot_id

    fleet_util = (
        min(100.0, round((total_demand / total_used_capacity) * 100.0, 4))
        if total_used_capacity > 0
        else 0.0
    )
    total_duration = (
        round(sum(r.total_duration_seconds or 0.0 for r in routes), 1)
        if dm.durations is not None
        else None
    )

    return CandidateSolution(
        algorithm=algorithm,
        routes=routes,
        total_distance=raw_to_display_distance(total_distance_raw, instance.distance_mode),
        total_distance_raw=total_distance_raw,
        total_trucks=len(routes),
        total_demand=total_demand,
        fleet_utilization_percentage=fleet_util,
        distance_unit=display_distance_unit(instance.distance_mode),
        customer_depot_assignments=customer_depot_assignments,
        total_duration_seconds=total_duration,
        routing_source=dm.routing_source,
        matrix_id=dm.matrix_id,
    )


def validate_managed_solution(
    instance: RoutingInstance,
    candidate: CandidateSolution,
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
) -> ValidationResult:
    """Independently verify heterogeneous fleet routes against each vehicle's own capacity and depot."""
    fleet_by_num = {v.vehicle_number: v for v in fleet}
    depot_ids = {d.id for d in instance.depots}
    customer_demands = {c.id: c.demand for c in instance.customers}
    expected_total_demand = sum(customer_demands.values())

    errors: list[str] = []
    unknown_customers: list[str] = []
    overloaded_vehicles: list[str] = []
    invalid_depot_returns: list[str] = []
    invalid_intermediate_depots: list[str] = []
    load_mismatches: list[str] = []
    distance_mismatches: list[str] = []
    duplicate_vehicle_ids: list[str] = []

    seen_vehicles: Counter[str] = Counter()
    visit_counts: Counter[str] = Counter()
    actual_total_demand = 0
    used_capacity = 0
    total_route_dist = 0.0

    for route in candidate.routes:
        seen_vehicles[route.vehicle_id] += 1
        spec = fleet_by_num.get(route.vehicle_id)
        if spec is None:
            msg = f"Vehicle '{route.vehicle_id}' is not an available managed vehicle."
            errors.append(msg)
            continue

        if route.capacity != spec.capacity:
            errors.append(f"Vehicle '{route.vehicle_id}' reported capacity differs from the registered truck.")
        cap = spec.capacity
        used_capacity += cap
        if route.depot_id != spec.depot_id or route.depot_id not in depot_ids:
            msg = (
                f"Vehicle '{route.vehicle_id}' must operate from assigned depot '{spec.depot_id}', "
                f"got '{route.depot_id}'."
            )
            invalid_depot_returns.append(msg)
            errors.append(msg)

        stops = route.ordered_stops
        if len(stops) < 3 or stops[0] != spec.depot_id or stops[-1] != spec.depot_id:
            msg = f"Vehicle '{route.vehicle_id}' has invalid start/return sequence {stops}."
            invalid_depot_returns.append(msg)
            errors.append(msg)

        route_load = 0
        for stop_id in stops[1:-1]:
            if stop_id in depot_ids:
                msg = f"Vehicle '{route.vehicle_id}' performs intermediate depot visit at '{stop_id}'."
                invalid_intermediate_depots.append(msg)
                errors.append(msg)
                continue
            if stop_id not in customer_demands:
                unknown_customers.append(stop_id)
                errors.append(f"Vehicle '{route.vehicle_id}' visits unknown customer '{stop_id}'.")
                continue
            visit_counts[stop_id] += 1
            route_load += customer_demands[stop_id]

        actual_total_demand += route_load
        if route_load != route.total_load:
            msg = f"Vehicle '{route.vehicle_id}' load mismatch: reported {route.total_load}, computed {route_load}."
            load_mismatches.append(msg)
            errors.append(msg)
        if route_load > cap or route.total_load > cap:
            msg = f"Vehicle '{route.vehicle_id}' exceeds its capacity ({cap}): load={route_load}."
            overloaded_vehicles.append(msg)
            errors.append(msg)
        elif route.remaining_capacity != cap - route_load:
            msg = f"Vehicle '{route.vehicle_id}' remaining_capacity mismatch."
            load_mismatches.append(msg)
            errors.append(msg)

        expected_route_util = min(100.0, (route_load / cap) * 100.0) if cap > 0 else 0.0
        if route_load <= cap and abs(route.utilization_percentage - expected_route_util) > 0.000051:
            msg = (
                f"Vehicle '{route.vehicle_id}' utilization mismatch: "
                f"reported {route.utilization_percentage:.4f}%, expected {expected_route_util:.4f}%."
            )
            load_mismatches.append(msg)
            errors.append(msg)

        if len(stops) >= 2 and all(s in dm.node_id_to_index for s in stops):
            raw_legs = [dm.get_distance(a, b) for a, b in zip(stops, stops[1:])]
            expected_legs = [raw_to_display_distance(leg, instance.distance_mode) for leg in raw_legs]
            expected_total = raw_to_display_distance(sum(raw_legs), instance.distance_mode)
            total_route_dist += expected_total
            if not math.isclose(route.total_distance, expected_total, abs_tol=1e-5):
                msg = f"Vehicle '{route.vehicle_id}' total_distance mismatch: reported {route.total_distance}, expected {expected_total}."
                distance_mismatches.append(msg)
                errors.append(msg)
            if len(route.leg_distances) != len(expected_legs):
                msg = (
                    f"Vehicle '{route.vehicle_id}' leg_distances count mismatch: "
                    f"reported {len(route.leg_distances)}, expected {len(expected_legs)}."
                )
                distance_mismatches.append(msg)
                errors.append(msg)
            else:
                for leg_idx, (rep_leg, exp_leg) in enumerate(zip(route.leg_distances, expected_legs)):
                    if not math.isclose(rep_leg, exp_leg, abs_tol=1e-5):
                        msg = (
                            f"Vehicle '{route.vehicle_id}' leg {leg_idx} mismatch: "
                            f"reported {rep_leg}, expected {exp_leg}."
                        )
                        distance_mismatches.append(msg)
                        errors.append(msg)
            limit_m = ev_usable_range_meters(spec, instance.distance_mode)
            if limit_m is not None:
                if sum(raw_legs) > limit_m:
                    over_m = sum(raw_legs) - limit_m
                    usable_km = ev_usable_range_km(spec) or 0.0
                    msg = (
                        f"EV '{route.vehicle_id}' exceeds usable range budget "
                        f"({usable_km:.3f} km = {spec.available_range_km:.3f} - {spec.reserve_range_km:.3f} km reserve): "
                        f"route={expected_total:.3f} km (+{over_m} m over budget, including return to depot)."
                    )
                    errors.append(msg)
                expected_proj_return = round(float(spec.available_range_km or 0.0) - expected_total, 3)
                if (
                    route.projected_return_range_km is not None
                    and abs(route.projected_return_range_km - expected_proj_return) > 0.002
                ):
                    errors.append(
                        f"EV '{route.vehicle_id}' projected_return_range_km mismatch: "
                        f"reported {route.projected_return_range_km:.3f} km, expected {expected_proj_return:.3f} km."
                    )

    for vid, count in sorted(seen_vehicles.items()):
        if count > 1:
            duplicate_vehicle_ids.append(vid)
            errors.append(f"Duplicate vehicle ID '{vid}' appears {count} times.")

    missing = sorted(cid for cid in customer_demands if visit_counts[cid] == 0)
    dups = sorted(cid for cid, c in visit_counts.items() if c > 1)
    if missing:
        errors.append(f"Missing customer delivery(ies): {', '.join(missing)}.")
    if dups:
        errors.append(f"Duplicate customer delivery(ies): {', '.join(dups)}.")
    if actual_total_demand != expected_total_demand:
        errors.append(f"Total demand mismatch: served {actual_total_demand}, expected {expected_total_demand}.")

    expected_util = round((expected_total_demand / used_capacity) * 100.0, 4) if used_capacity else 0.0
    if used_capacity and not math.isclose(candidate.fleet_utilization_percentage, expected_util, abs_tol=1e-8):
        errors.append(
            f"Candidate fleet_utilization_percentage mismatch: reported {candidate.fleet_utilization_percentage}, expected {expected_util}."
        )
    if candidate.routes and not math.isclose(candidate.total_distance, total_route_dist, abs_tol=1e-4):
        errors.append("Candidate total_distance mismatch with sum of routes.")
    expected_unit = "benchmark_units" if instance.distance_mode == "benchmark" else "km"
    if candidate.distance_unit != expected_unit:
        errors.append(f"Candidate distance_unit mismatch: expected '{expected_unit}'.")
    if candidate.total_demand != expected_total_demand:
        errors.append("Candidate total_demand mismatch with dataset.")
    if candidate.total_trucks != len(candidate.routes):
        errors.append("Candidate total_trucks mismatch with active route count.")
    expected_raw_total = (
        round(total_route_dist)
        if instance.distance_mode == "benchmark"
        else round(total_route_dist * 1000.0)
    )
    if candidate.total_distance_raw != expected_raw_total:
        errors.append(
            f"Candidate total_distance_raw mismatch: reported {candidate.total_distance_raw}, expected {expected_raw_total}."
        )
    expected_assignments = {
        stop_id: route.depot_id
        for route in candidate.routes
        for stop_id in route.ordered_stops[1:-1]
    }
    if candidate.customer_depot_assignments != expected_assignments:
        errors.append("Candidate customer_depot_assignments mismatch with routes.")

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        violation_count=len(errors),
        missing_customers=missing,
        duplicate_customers=dups,
        unknown_customers=sorted(set(unknown_customers)),
        overloaded_vehicles=overloaded_vehicles,
        invalid_depot_returns=invalid_depot_returns,
        invalid_intermediate_depots=invalid_intermediate_depots,
        load_mismatches=load_mismatches,
        distance_mismatches=distance_mismatches,
        duplicate_vehicle_ids=duplicate_vehicle_ids,
        expected_total_demand=expected_total_demand,
        actual_total_demand=actual_total_demand,
    )


def _run_hetero_baseline(
    instance: RoutingInstance,
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
) -> CandidateSolution | None:
    """Greedy nearest-active-depot, individual-capacity baseline (returns None if greedy fails to pack all)."""
    demands = compute_node_demands(instance, dm)
    vehicles_by_depot: dict[int, list[ManagedVehicleSpec]] = {}
    for v in sorted(fleet, key=lambda item: (-item.capacity, item.vehicle_number)):
        d_idx = dm.node_id_to_index[v.depot_id]
        vehicles_by_depot.setdefault(d_idx, []).append(v)

    depot_slots = list(vehicles_by_depot.keys())
    remaining_cap = {v.vehicle_number: v.capacity for v in fleet}
    route_stops: dict[str, list[int]] = {v.vehicle_number: [] for v in fleet}
    route_last_node: dict[str, int] = {
        v.vehicle_number: dm.node_id_to_index[v.depot_id] for v in fleet
    }

    # Prefer placing heaviest demands first so tight heterogeneous vehicles fill cleanly.
    sorted_customers = sorted(
        dm.customer_indices,
        key=lambda c: (-demands[c], dm.index_to_node_id[c]),
    )

    for cust_idx in sorted_customers:
        c_demand = demands[cust_idx]
        nearest_depots = sorted(
            depot_slots,
            key=lambda d_idx: (dm.matrix[d_idx][cust_idx] + dm.matrix[cust_idx][d_idx], dm.index_to_node_id[d_idx]),
        )
        placed = False
        for d_idx in nearest_depots:
            candidates = []
            for v in vehicles_by_depot[d_idx]:
                if remaining_cap[v.vehicle_number] < c_demand:
                    continue
                limit_m = ev_usable_range_meters(v, instance.distance_mode)
                if limit_m is not None:
                    trial_dist, _ = compute_route_raw_distance(
                        d_idx, [*route_stops[v.vehicle_number], cust_idx], dm
                    )
                    if trial_dist > limit_m:
                        continue
                candidates.append(v)
            if not candidates:
                continue
            chosen = min(
                candidates,
                key=lambda v: (
                    dm.matrix[route_last_node[v.vehicle_number]][cust_idx],
                    v.vehicle_number,
                ),
            )
            route_stops[chosen.vehicle_number].append(cust_idx)
            route_last_node[chosen.vehicle_number] = cust_idx
            remaining_cap[chosen.vehicle_number] -= c_demand
            placed = True
            break
        if not placed:
            return None

    hetero_routes: list[HeteroRoute] = [
        (v, dm.node_id_to_index[v.depot_id], route_stops[v.vehicle_number])
        for v in fleet
        if route_stops[v.vehicle_number]
    ]
    return _build_hetero_solution(
        algorithm="baseline",
        routes_in=hetero_routes,
        instance=instance,
        dm=dm,
    )


def _run_hetero_local_search(
    instance: RoutingInstance,
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
    initial: CandidateSolution,
    *,
    max_iterations: int = 40,
    time_limit_seconds: float = 1.5,
) -> CandidateSolution:
    demands = compute_node_demands(instance, dm)
    fleet_by_num = {v.vehicle_number: v for v in fleet}
    working: list[HeteroRoute] = [
        (
            fleet_by_num[r.vehicle_id],
            dm.node_id_to_index[r.depot_id],
            [dm.node_id_to_index[sid] for sid in r.ordered_stops[1:-1]],
        )
        for r in initial.routes
        if r.vehicle_id in fleet_by_num and len(r.ordered_stops) >= 3
    ]
    # Also include unused available vehicles as empty relocation targets.
    active_nums = {v.vehicle_number for v, _, _ in working}
    for v in fleet:
        if v.vehicle_number not in active_nums:
            working.append((v, dm.node_id_to_index[v.depot_id], []))

    loads = [sum(demands[c] for c in stops) for _, _, stops in working]
    matrix = dm.matrix
    deadline = time.perf_counter() + max(0.0, time_limit_seconds)

    for _ in range(max_iterations):
        if time.perf_counter() >= deadline:
            break
        improved = False

        best_move: tuple[int, int, int, int, int, int] | None = None
        for r_from in range(len(working)):
            _, d_from, s_from = working[r_from]
            if not s_from:
                continue
            elim = 1 if len(s_from) == 1 else 0
            for pos_from, cust_idx in enumerate(s_from):
                if time.perf_counter() >= deadline:
                    return _build_hetero_solution(
                        algorithm="local_search",
                        routes_in=working,
                        instance=instance,
                        dm=dm,
                    )
                c_dem = demands[cust_idx]
                rem_delta = (
                    -compute_route_raw_distance(d_from, s_from, dm)[0]
                    if elim
                    else _removal_delta(d_from, s_from, pos_from, matrix)
                )
                for r_to in range(len(working)):
                    if r_to == r_from:
                        continue
                    v_to, d_to, s_to = working[r_to]
                    if not s_to or loads[r_to] + c_dem > v_to.capacity:
                        continue
                    ins_delta, pos_to = _best_insertion(d_to, s_to, cust_idx, matrix)
                    limit_m = ev_usable_range_meters(v_to, instance.distance_mode)
                    if limit_m is not None:
                        cur_to_dist, _ = compute_route_raw_distance(d_to, s_to, dm)
                        if cur_to_dist + ins_delta > limit_m:
                            continue
                    net = rem_delta + ins_delta
                    if net < 0 or (net == 0 and elim == 1):
                        key = (net, -elim)
                        if best_move is None or key < (best_move[0], -best_move[1]):
                            best_move = (net, elim, r_from, pos_from, r_to, pos_to)

        if best_move is not None:
            _, _, r_from, pos_from, r_to, pos_to = best_move
            c_idx = working[r_from][2].pop(pos_from)
            working[r_to][2].insert(pos_to, c_idx)
            loads[r_from] -= demands[c_idx]
            loads[r_to] += demands[c_idx]
            improved = True

        for r_idx, (v, d_idx, stops) in enumerate(working):
            if time.perf_counter() >= deadline:
                break
            if len(stops) < 2:
                continue
            new_stops, new_dist, did_opt = two_opt_route(d_idx, stops, dm, deadline=deadline)
            limit_m = ev_usable_range_meters(v, instance.distance_mode)
            if did_opt and (limit_m is None or new_dist <= limit_m):
                working[r_idx] = (v, d_idx, new_stops)
                improved = True

        if not improved:
            break

    return _build_hetero_solution(
        algorithm="local_search",
        routes_in=working,
        instance=instance,
        dm=dm,
    )


def _run_hetero_ortools(
    instance: RoutingInstance,
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
    warm_start: CandidateSolution | None,
    *,
    time_limit_seconds: float,
) -> tuple[CandidateSolution | None, str, list[str]]:
    warnings: list[str] = []
    if time_limit_seconds <= 0:
        return None, "ROUTING_FAIL_TIMEOUT", ["OR-Tools time limit non-positive; skipped search."]

    demands = compute_node_demands(instance, dm)
    home_indices = [dm.node_id_to_index[v.depot_id] for v in fleet]
    nodes = sorted(set(home_indices)) + list(dm.customer_indices)
    local = {node: i for i, node in enumerate(nodes)}
    starts = [local[home] for home in home_indices]
    num_vehicles = len(fleet)

    manager = pywrapcp.RoutingIndexManager(len(nodes), num_vehicles, starts, starts)
    routing = pywrapcp.RoutingModel(manager)
    matrix = dm.matrix

    def distance_callback(from_index: int, to_index: int) -> int:
        return matrix[nodes[manager.IndexToNode(from_index)]][nodes[manager.IndexToNode(to_index)]]

    transit_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)

    def demand_callback(from_index: int) -> int:
        return demands[nodes[manager.IndexToNode(from_index)]]

    demand_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    # Heterogeneous vehicle-specific capacities!
    routing.AddDimensionWithVehicleCapacity(
        demand_idx,
        0,
        [v.capacity for v in fleet],
        True,
        "Capacity",
    )

    ev_limits = [ev_usable_range_meters(v, instance.distance_mode) for v in fleet]
    if instance.distance_mode != "benchmark" and any(lim is not None for lim in ev_limits):
        nonbinding = _nonbinding_range_bound_meters(dm, [lim for lim in ev_limits if lim is not None])
        range_caps = [lim if lim is not None else nonbinding for lim in ev_limits]
        routing.AddDimensionWithVehicleCapacity(
            transit_idx,
            0,
            range_caps,
            True,
            "DistanceRange",
        )

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.FromMilliseconds(max(1, int(time_limit_seconds * 1000)))
    search_params.log_search = False
    routing.CloseModelWithParameters(search_params)

    solution: pywrapcp.Assignment | None = None
    deadline = time.perf_counter() + time_limit_seconds
    if warm_start is not None:
        routes_by_vid = {r.vehicle_id: r.ordered_stops[1:-1] for r in warm_start.routes}
        solver_routes = [
            [manager.NodeToIndex(local[dm.node_id_to_index[sid]]) for sid in routes_by_vid.get(v.vehicle_number, [])]
            for v in fleet
        ]
        initial_assignment = routing.ReadAssignmentFromRoutes(solver_routes, True)
        if initial_assignment is not None:
            solution = routing.SolveFromAssignmentWithParameters(initial_assignment, search_params)
        else:
            warnings.append(
                "Managed fleet warm start was incompatible; fell back to parallel cheapest insertion."
            )

    if solution is None:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return None, "ROUTING_FAIL_TIMEOUT", warnings
        search_params.time_limit.FromMilliseconds(max(1, int(remaining * 1000)))
        solution = routing.SolveWithParameters(search_params)

    status_code = routing.status()
    status_label = ORTOOLS_STATUS_MAP.get(status_code, f"STATUS_{status_code}")

    if solution is None:
        return None, status_label, warnings

    depot_set = set(dm.depot_indices)
    hetero_routes: list[HeteroRoute] = []
    for v_idx, vehicle in enumerate(fleet):
        idx = routing.Start(v_idx)
        stops: list[int] = []
        while not routing.IsEnd(idx):
            node_idx = nodes[manager.IndexToNode(idx)]
            if node_idx not in depot_set:
                stops.append(node_idx)
            idx = solution.Value(routing.NextVar(idx))
        if stops:
            hetero_routes.append((vehicle, dm.node_id_to_index[vehicle.depot_id], stops))

    return (
        _build_hetero_solution(
            algorithm="ortools_gls",
            routes_in=hetero_routes,
            instance=instance,
            dm=dm,
        ),
        status_label,
        warnings,
    )


def solve_managed_fleet(
    *,
    instance: RoutingInstance,
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
    inactive_depots_excluded: int = 0,
    unavailable_vehicles_excluded: int = 0,
    time_limit_seconds: float = 5.0,
) -> tuple[OptimizationResult, ManagedFleetSummary]:
    """Solve heterogeneous managed fleet CVRP strictly using available persistent vehicles."""
    t_start = time.perf_counter()
    if not instance.depots:
        raise ManagedFleetError(
            code="NO_ACTIVE_DEPOTS",
            message="No active depots available for managed fleet optimization.",
        )
    if not instance.customers:
        raise ManagedFleetError(
            code="NO_CUSTOMERS",
            message="No matching customer deliveries found for optimization.",
        )
    if not fleet:
        raise ManagedFleetError(
            code="NO_AVAILABLE_VEHICLES",
            message=(
                "No available vehicles are assigned to active depots. "
                "Mark at least one vehicle available before optimizing."
            ),
        )

    total_demand = sum(c.demand for c in instance.customers)
    max_demand = max(c.demand for c in instance.customers)
    max_cap = max(v.capacity for v in fleet)
    total_cap = sum(v.capacity for v in fleet)

    if max_demand > max_cap:
        oversized = [c.id for c in instance.customers if c.demand > max_cap]
        raise ManagedFleetError(
            code="CUSTOMER_EXCEEDS_MAX_VEHICLE_CAPACITY",
            message=(
                f"Largest customer demand ({max_demand}) exceeds the largest available vehicle "
                f"capacity ({max_cap}). Affected orders: {', '.join(oversized[:6])}."
            ),
            details=oversized,
        )

    if total_demand > total_cap:
        shortfall = total_demand - total_cap
        raise ManagedFleetError(
            code="INSUFFICIENT_FLEET_CAPACITY",
            message=(
                f"Insufficient managed fleet capacity: total demand is {total_demand} units, "
                f"but the {len(fleet)} available vehicle(s) provide only {total_cap} capacity "
                f"(shortfall: {shortfall} units). No imaginary vehicles were added."
            ),
        )

    # 1. Heterogeneous baseline
    t0 = time.perf_counter()
    baseline_cand = _run_hetero_baseline(instance, fleet, dm)
    base_ms = (time.perf_counter() - t0) * 1000.0
    base_valid = (
        validate_managed_solution(instance, baseline_cand, fleet, dm)
        if baseline_cand is not None
        else None
    )

    # 2. Heterogeneous local search
    ls_cand: CandidateSolution | None = None
    local_error = None
    ls_ms: float | None = None
    ls_valid: ValidationResult | None = None
    if baseline_cand is not None and base_valid is not None and base_valid.is_valid:
        t0 = time.perf_counter()
        try:
            ls_cand = _run_hetero_local_search(instance, fleet, dm, baseline_cand)
        except (RuntimeError, ValueError, OverflowError) as exc:
            local_error = f"Managed local search failed ({type(exc).__name__}). Using the baseline seed."
        ls_ms = (time.perf_counter() - t0) * 1000.0
        if ls_cand is not None:
            ls_valid = validate_managed_solution(instance, ls_cand, fleet, dm)

    warm_start = (
        ls_cand
        if ls_cand is not None and ls_valid is not None and ls_valid.is_valid
        else baseline_cand if baseline_cand is not None and base_valid is not None and base_valid.is_valid
        else None
    )

    # 3. Heterogeneous OR-Tools GLS
    t0 = time.perf_counter()
    try:
        ortools_cand, solver_status, warnings = _run_hetero_ortools(
            instance,
            fleet,
            dm,
            warm_start,
            time_limit_seconds=time_limit_seconds,
        )
    except (RuntimeError, ValueError, OverflowError) as exc:
        ortools_cand, solver_status = None, "ROUTING_FAIL"
        warnings = [f"Managed search failed ({type(exc).__name__}). Checking earlier candidates."]
    ortools_ms = (time.perf_counter() - t0) * 1000.0
    if local_error:
        warnings.append(local_error)
    ortools_valid = (
        validate_managed_solution(instance, ortools_cand, fleet, dm)
        if ortools_cand is not None
        else None
    )

    valid_pairs: list[tuple[CandidateSolution, ValidationResult, float | None, str | None, str]] = []
    if baseline_cand is not None and base_valid is not None and base_valid.is_valid:
        valid_pairs.append((baseline_cand, base_valid, base_ms, None, "VALID"))
    if ls_cand is not None and ls_valid is not None and ls_valid.is_valid:
        valid_pairs.append((ls_cand, ls_valid, ls_ms, "baseline", "VALID"))
    if ortools_cand is not None and ortools_valid is not None and ortools_valid.is_valid:
        valid_pairs.append(
            (ortools_cand, ortools_valid, ortools_ms, warm_start.algorithm if warm_start else None, solver_status)
        )

    if not valid_pairs:
        if solver_status == "ROUTING_FAIL_TIMEOUT":
            raise ManagedFleetError(
                code="SOLVER_TIMEOUT",
                status_code=504,
                message=(
                    f"Aggregate capacity ({total_cap}) covers demand ({total_demand}), but the solver "
                    f"timed out after {time_limit_seconds:.1f}s without finding a feasible heterogeneous packing."
                ),
            )
        has_ev = instance.distance_mode != "benchmark" and any(v.powertrain == "ev" for v in fleet)
        if has_ev:
            ev_desc = ", ".join(
                f"{v.vehicle_number}: usable {(ev_usable_range_km(v) or 0.0):.3f} km"
                for v in fleet
                if v.powertrain == "ev"
            )
            raise ManagedFleetError(
                code="EV_RANGE_INFEASIBLE",
                status_code=422,
                message=(
                    f"Aggregate capacity ({total_cap}) covers demand ({total_demand}), but no feasible "
                    f"round-trip plan respects EV usable range limits ({ev_desc}, including return to depot). "
                    "Add a conventional truck, raise EV available range, or reduce reserve."
                ),
            )
        raise ManagedFleetError(
            code="NO_FEASIBLE_SOLUTION_FOUND",
            status_code=422,
            message=(
                f"Aggregate capacity ({total_cap}) covers demand ({total_demand}), but no valid "
                "packing of all deliveries fits the available heterogeneous vehicles (no imaginary vehicles created)."
            ),
        )

    selected_cand, selected_val, _, _, _ = min(
        valid_pairs,
        key=lambda item: (item[0].total_distance_raw, item[0].total_trucks),
    )
    baseline_ref = (
        baseline_cand
        if baseline_cand is not None and base_valid is not None and base_valid.is_valid
        else selected_cand
    )

    unit = display_distance_unit(instance.distance_mode)
    base_raw = baseline_ref.total_distance_raw
    summaries: list[dict[str, object]] = []
    stage_defs = [
        ("baseline", 1, baseline_cand, base_valid, base_ms, None, "VALID" if base_valid and base_valid.is_valid else "NOT_FEASIBLE"),
        ("local_search", 2, ls_cand, ls_valid, ls_ms, "baseline" if ls_cand else None, "VALID" if ls_valid and ls_valid.is_valid else "SEARCH_FAILED" if local_error else "SKIPPED"),
        ("ortools_gls", 3, ortools_cand, ortools_valid, ortools_ms, warm_start.algorithm if (ortools_cand and warm_start) else None, solver_status),
    ]
    for algo, order, cand, val, ms, ws, status_txt in stage_defs:
        summaries.append(
            {
                "algorithm": algo,
                "display_name": ALGORITHM_DISPLAY_NAMES.get(algo, algo),
                "stage_order": order,
                "execution_mode": "sequential",
                "warm_started_from": ws,
                "total_distance": cand.total_distance if cand else None,
                "total_distance_raw": cand.total_distance_raw if cand else None,
                "total_trucks": cand.total_trucks if cand else None,
                "fleet_utilization_percentage": cand.fleet_utilization_percentage if cand else None,
                "distance_unit": unit,
                "execution_time_ms": round(ms, 3) if ms is not None else None,
                "distance_improvement_pct": (
                    _compute_signed_improvement_pct(base_raw, cand.total_distance_raw) if cand else None
                ),
                "is_valid": bool(val and val.is_valid),
                "violation_count": val.violation_count if val else None,
                "status": status_txt,
                "is_selected": cand is selected_cand,
            }
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    metrics = compute_metrics(
        baseline=baseline_ref,
        selected=selected_cand,
        validation=selected_val,
        execution_time_ms=elapsed_ms,
        distance_mode=instance.distance_mode,
    )

    result = OptimizationResult(
        instance_name=instance.name,
        distance_mode=instance.distance_mode,
        distance_unit=unit,
        baseline=baseline_ref,
        optimized=selected_cand,
        metrics=metrics,
        validation=selected_val,
        selected_algorithm=selected_cand.algorithm,
        execution_time_ms=round(elapsed_ms, 3),
        solver_status=solver_status,
        warnings=list(dm.routing_warnings) + warnings,
        candidate_summaries=summaries,
        routing_source=dm.routing_source,
        source_label=format_source_label(
            instance.distance_mode,
            dm.routing_source,
            dm.routing_source == "haversine_fallback",
        ),
        matrix_id=dm.matrix_id,
        routing_fallback_used=dm.routing_source == "haversine_fallback",
    )

    # Heterogeneous cost breakdown (only meaningful for planar_km / road_network)
    fleet_by_num = {v.vehicle_number: v for v in fleet}
    is_km = instance.distance_mode in {"planar_km", "road_network"}
    breakdown: list[ManagedVehicleCostBreakdown] = []
    used_cap = 0
    total_fuel = 0.0
    total_cost = 0.0
    for route in selected_cand.routes:
        spec = fleet_by_num[route.vehicle_id]
        used_cap += spec.capacity
        is_ev = spec.powertrain == "ev"
        # Never apply diesel fuel calculations to EVs.
        fuel = round(route.total_distance / spec.fuel_efficiency, 2) if (is_km and not is_ev) else None
        cost = round(route.total_distance * spec.cost_per_km, 2) if (is_km and not is_ev) else None
        if fuel is not None:
            total_fuel += fuel
        if cost is not None:
            total_cost += cost
        breakdown.append(
            ManagedVehicleCostBreakdown(
                vehicle_id=spec.id,
                vehicle_number=spec.vehicle_number,
                depot_id=spec.depot_id,
                capacity=spec.capacity,
                distance=route.total_distance,
                fuel_efficiency=spec.fuel_efficiency,
                cost_per_km=spec.cost_per_km,
                estimated_fuel_liters=fuel,
                estimated_cost_inr=cost,
                powertrain=spec.powertrain,  # type: ignore[arg-type]
                available_range_km=spec.available_range_km if (is_km and is_ev) else None,
                reserve_range_km=spec.reserve_range_km if (is_km and is_ev) else 0.0,
                usable_range_km=ev_usable_range_km(spec) if (is_km and is_ev) else None,
                projected_return_range_km=route.projected_return_range_km,
            )
        )

    has_diesel = any(fleet_by_num[route.vehicle_id].powertrain != "ev" for route in selected_cand.routes)
    fleet_summary = ManagedFleetSummary(
        active_depots_count=len(instance.depots),
        inactive_depots_excluded=inactive_depots_excluded,
        available_vehicles_count=len(fleet),
        unavailable_vehicles_excluded=unavailable_vehicles_excluded,
        total_available_capacity=total_cap,
        used_vehicles_count=selected_cand.total_trucks,
        total_used_capacity=used_cap,
        customer_count=len(instance.customers),
        total_demand=total_demand,
        estimated_total_fuel_liters=round(total_fuel, 2) if (is_km and has_diesel) else None,
        estimated_total_cost_inr=round(total_cost, 2) if (is_km and has_diesel) else None,
        vehicle_capacities={v.vehicle_number: v.capacity for v in fleet},
        vehicle_cost_breakdown=breakdown,
    )
    return result, fleet_summary
