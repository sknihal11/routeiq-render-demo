"""Priority-aware partial managed-fleet CVRP solver and dedicated independent validator.

Strictly isolated from IFAC benchmark mode and from full-plan validators.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.models import (
    CandidateSolution,
    Customer,
    OptimizationMetrics,
    OptimizationResult,
    PartialPlanSummary,
    Route,
    RoutingInstance,
    UnassignedOrder,
    ValidationResult,
)
from app.schemas.management import ManagedFleetSummary, ManagedVehicleCostBreakdown
from app.services.distance_matrix import DistanceMatrix
from app.services.managed_fleet_solver import (
    HeteroRoute,
    ManagedFleetError,
    ManagedVehicleSpec,
    _build_hetero_solution,
    _nonbinding_range_bound_meters,
    ev_usable_range_km,
    ev_usable_range_meters,
)
from app.services.metrics_service import (
    display_distance_unit,
    format_source_label,
    raw_to_display_distance,
)
from app.services.optimization_solver import ORTOOLS_STATUS_MAP

# Safe ceiling well below signed int64 max (9.22e18) to guarantee zero OR-Tools overflow.
SAFE_INT64_CEILING = 10**15


def compute_hierarchical_penalties(
    dm: DistanceMatrix,
    *,
    num_customers: int,
    num_vehicles: int,
    n_high: int,
    n_std: int,
) -> tuple[int, int, int, bool, str]:
    """Compute provably-dominant integer penalties (p_std, p_high, d_max, fits_int64, proof)."""
    max_edge = max((max(row) for row in dm.matrix if row), default=0)
    # Any simple multi-depot tour visits each customer once -> at most (num_customers + num_vehicles) edges.
    d_max = max(1, max_edge * (num_customers + num_vehicles) + 1)
    p_std = d_max
    p_high = (n_std + 1) * p_std
    worst_case = n_high * p_high + n_std * p_std + d_max
    fits = worst_case <= SAFE_INT64_CEILING
    if fits:
        proof = (
            f"D_max={d_max}, P_std={p_std}, P_high=(n_std+1)*P_std={p_high}; "
            f"worst_case={worst_case} <= {SAFE_INT64_CEILING}. "
            "Dropping 1 High > dropping all Standard + max distance; "
            "dropping 1 Standard > max distance."
        )
    else:
        proof = (
            f"Single-model worst-case penalty ({worst_case}) exceeds safe int64 bound "
            f"({SAFE_INT64_CEILING}); switched to overflow-free staged lexicographic solve."
        )
    return p_std, p_high, d_max, fits, proof


def validate_partial_managed_solution(
    *,
    instance: RoutingInstance,
    all_original_customers: Sequence[Customer],
    candidate: CandidateSolution,
    unassigned_orders: Sequence[UnassignedOrder],
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
) -> ValidationResult:
    """Dedicated validator for partial plans. NEVER replaces full-plan validators.

    Verifies:
    - served and unassigned IDs are strictly disjoint and together equal every original order exactly once.
    - zero mandatory orders remain unassigned.
    - every active vehicle obeys capacity, depot origin/return, no intermediate depots, exact legs/totals.
    - served_demand + unmet_demand == total_original_demand.
    """
    fleet_by_num = {v.vehicle_number: v for v in fleet}
    depot_ids = {d.id for d in instance.depots}
    orig_by_id = {c.id: c for c in all_original_customers}
    expected_total_demand = sum(c.demand for c in all_original_customers)

    errors: list[str] = []
    unknown_customers: list[str] = []
    overloaded_vehicles: list[str] = []
    invalid_depot_returns: list[str] = []
    invalid_intermediate_depots: list[str] = []
    load_mismatches: list[str] = []
    distance_mismatches: list[str] = []
    duplicate_vehicle_ids: list[str] = []

    seen_vehicles: Counter[str] = Counter()
    served_counts: Counter[str] = Counter()
    served_demand = 0
    used_capacity = 0
    total_route_dist = 0.0

    for route in candidate.routes:
        seen_vehicles[route.vehicle_id] += 1
        spec = fleet_by_num.get(route.vehicle_id)
        if spec is None:
            errors.append(f"Vehicle '{route.vehicle_id}' is not an available managed vehicle.")
            continue
        if route.capacity != spec.capacity:
            errors.append(f"Vehicle '{route.vehicle_id}' capacity mismatch with registered truck.")
        cap = spec.capacity
        used_capacity += cap
        if route.depot_id != spec.depot_id or route.depot_id not in depot_ids:
            msg = f"Vehicle '{route.vehicle_id}' must start/end at assigned depot '{spec.depot_id}'."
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
                msg = f"Vehicle '{route.vehicle_id}' visits intermediate depot '{stop_id}'."
                invalid_intermediate_depots.append(msg)
                errors.append(msg)
                continue
            if stop_id not in orig_by_id:
                unknown_customers.append(stop_id)
                errors.append(f"Vehicle '{route.vehicle_id}' visits unknown customer '{stop_id}'.")
                continue
            served_counts[stop_id] += 1
            route_load += orig_by_id[stop_id].demand

        served_demand += route_load
        if route_load != route.total_load:
            msg = f"Vehicle '{route.vehicle_id}' load mismatch: reported {route.total_load}, computed {route_load}."
            load_mismatches.append(msg)
            errors.append(msg)
        if route_load > cap or route.total_load > cap:
            msg = f"Vehicle '{route.vehicle_id}' exceeds capacity ({cap}): load={route_load}."
            overloaded_vehicles.append(msg)
            errors.append(msg)
        elif route.remaining_capacity != cap - route_load:
            msg = f"Vehicle '{route.vehicle_id}' remaining_capacity mismatch."
            load_mismatches.append(msg)
            errors.append(msg)

        expected_util = min(100.0, (route_load / cap) * 100.0) if cap > 0 else 0.0
        if route_load <= cap and abs(route.utilization_percentage - expected_util) > 0.000051:
            msg = f"Vehicle '{route.vehicle_id}' utilization mismatch."
            load_mismatches.append(msg)
            errors.append(msg)

        if len(stops) >= 2 and all(s in dm.node_id_to_index for s in stops):
            raw_legs = [dm.get_distance(a, b) for a, b in zip(stops, stops[1:])]
            expected_legs = [raw_to_display_distance(leg, instance.distance_mode) for leg in raw_legs]
            expected_total = raw_to_display_distance(sum(raw_legs), instance.distance_mode)
            total_route_dist += expected_total
            if not math.isclose(route.total_distance, expected_total, abs_tol=1e-5):
                msg = f"Vehicle '{route.vehicle_id}' total_distance mismatch."
                distance_mismatches.append(msg)
                errors.append(msg)
            if len(route.leg_distances) != len(expected_legs):
                msg = f"Vehicle '{route.vehicle_id}' leg_distances count mismatch."
                distance_mismatches.append(msg)
                errors.append(msg)
            else:
                for leg_idx, (rep_leg, exp_leg) in enumerate(zip(route.leg_distances, expected_legs)):
                    if not math.isclose(rep_leg, exp_leg, abs_tol=1e-5):
                        msg = f"Vehicle '{route.vehicle_id}' leg {leg_idx} mismatch."
                        distance_mismatches.append(msg)
                        errors.append(msg)
            limit_m = ev_usable_range_meters(spec, instance.distance_mode)
            if limit_m is not None and sum(raw_legs) > limit_m:
                over_m = sum(raw_legs) - limit_m
                usable_km = ev_usable_range_km(spec) or 0.0
                errors.append(
                    f"EV '{route.vehicle_id}' exceeds usable range budget ({usable_km:.3f} km): "
                    f"route={expected_total:.3f} km (+{over_m} m over budget)."
                )

    for vid, count in sorted(seen_vehicles.items()):
        if count > 1:
            duplicate_vehicle_ids.append(vid)
            errors.append(f"Duplicate vehicle ID '{vid}' appears {count} times.")

    unassigned_counts = Counter(o.id for o in unassigned_orders)
    served_ids = set(served_counts)
    unassigned_ids = set(unassigned_counts)

    dup_served = sorted(cid for cid, cnt in served_counts.items() if cnt > 1)
    dup_unassigned = sorted(cid for cid, cnt in unassigned_counts.items() if cnt > 1)
    overlap = sorted(served_ids & unassigned_ids)
    unknown_unassigned = sorted(cid for cid in unassigned_ids if cid not in orig_by_id)
    unaccounted = sorted(set(orig_by_id) - served_ids - unassigned_ids)

    if dup_served:
        errors.append(f"Duplicate served customer(s): {', '.join(dup_served)}.")
    if dup_unassigned:
        errors.append(f"Duplicate unassigned customer(s): {', '.join(dup_unassigned)}.")
    if overlap:
        errors.append(f"Customer(s) listed as both served and unassigned: {', '.join(overlap)}.")
    if unknown_unassigned:
        errors.append(f"Unknown unassigned customer(s): {', '.join(unknown_unassigned)}.")
    if unaccounted:
        errors.append(f"Customer(s) unaccounted for (neither served nor unassigned): {', '.join(unaccounted)}.")

    # Mandatory orders must NEVER remain unassigned.
    dropped_mandatory = sorted(
        o.id for o in unassigned_orders if o.id in orig_by_id and orig_by_id[o.id].priority == "mandatory"
    )
    if dropped_mandatory:
        errors.append(f"Mandatory order(s) left unassigned: {', '.join(dropped_mandatory)}.")

    unmet_demand = sum(o.demand for o in unassigned_orders if o.id in orig_by_id)
    if served_demand + unmet_demand != expected_total_demand:
        errors.append(
            f"Demand accounting mismatch: served ({served_demand}) + unmet ({unmet_demand}) != total ({expected_total_demand})."
        )
    if candidate.routes and not math.isclose(candidate.total_distance, total_route_dist, abs_tol=1e-4):
        errors.append("Candidate total_distance mismatch with sum of routes.")
    if candidate.total_demand != served_demand:
        errors.append("Candidate total_demand mismatch with served route demand.")
    if candidate.total_trucks != len(candidate.routes):
        errors.append("Candidate total_trucks mismatch with active route count.")

    expected_fleet_util = round((served_demand / used_capacity) * 100.0, 4) if used_capacity else 0.0
    if used_capacity and not math.isclose(candidate.fleet_utilization_percentage, expected_fleet_util, abs_tol=1e-8):
        errors.append("Candidate fleet_utilization_percentage mismatch.")

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        violation_count=len(errors),
        missing_customers=sorted(unaccounted),
        duplicate_customers=sorted(set(dup_served) | set(dup_unassigned) | set(overlap)),
        unknown_customers=sorted(set(unknown_customers) | set(unknown_unassigned)),
        overloaded_vehicles=overloaded_vehicles,
        invalid_depot_returns=invalid_depot_returns,
        invalid_intermediate_depots=invalid_intermediate_depots,
        load_mismatches=load_mismatches,
        distance_mismatches=distance_mismatches,
        duplicate_vehicle_ids=duplicate_vehicle_ids,
        expected_total_demand=expected_total_demand,
        actual_total_demand=served_demand,
    )


def _solve_ortools_disjunction_model(
    *,
    instance: RoutingInstance,
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
    penalties_by_cust_id: dict[str, int],
    time_limit_seconds: float,
    zero_distance_cost: bool = False,
) -> tuple[CandidateSolution | None, set[str], int | None, str]:
    """Build OR-Tools heterogeneous model with ZERO disjunctions on mandatory orders
    and EXACTLY ONE AddDisjunction per optional customer."""
    demands = {c.id: c.demand for c in instance.customers}
    home_indices = [dm.node_id_to_index[v.depot_id] for v in fleet]
    customer_node_indices = [dm.node_id_to_index[c.id] for c in instance.customers]
    nodes = sorted(set(home_indices)) + customer_node_indices
    local = {node: i for i, node in enumerate(nodes)}
    starts = [local[home] for home in home_indices]
    num_vehicles = len(fleet)

    manager = pywrapcp.RoutingIndexManager(len(nodes), num_vehicles, starts, starts)
    routing = pywrapcp.RoutingModel(manager)
    matrix = dm.matrix

    def distance_callback(from_index: int, to_index: int) -> int:
        if zero_distance_cost:
            return 0
        return matrix[nodes[manager.IndexToNode(from_index)]][nodes[manager.IndexToNode(to_index)]]

    transit_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)

    def demand_callback(from_index: int) -> int:
        node_idx = nodes[manager.IndexToNode(from_index)]
        cid = dm.index_to_node_id[node_idx]
        return demands.get(cid, 0)

    demand_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_idx,
        0,
        [v.capacity for v in fleet],
        True,
        "Capacity",
    )

    ev_limits = [ev_usable_range_meters(v, instance.distance_mode) for v in fleet]
    if instance.distance_mode != "benchmark" and any(lim is not None for lim in ev_limits):
        def physical_dist_cb(from_index: int, to_index: int) -> int:
            return matrix[nodes[manager.IndexToNode(from_index)]][nodes[manager.IndexToNode(to_index)]]

        phys_idx = transit_idx if not zero_distance_cost else routing.RegisterTransitCallback(physical_dist_cb)
        nonbinding = _nonbinding_range_bound_meters(dm, [lim for lim in ev_limits if lim is not None])
        routing.AddDimensionWithVehicleCapacity(
            phys_idx,
            0,
            [lim if lim is not None else nonbinding for lim in ev_limits],
            True,
            "DistanceRange",
        )

    # Mandatory orders have NO disjunction (hard visit == 1).
    # Each optional customer gets EXACTLY ONE AddDisjunction([node_idx], penalty).
    for cust in instance.customers:
        if cust.id in penalties_by_cust_id:
            node_local = local[dm.node_id_to_index[cust.id]]
            routing.AddDisjunction([manager.NodeToIndex(node_local)], penalties_by_cust_id[cust.id])

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.FromMilliseconds(max(200, int(time_limit_seconds * 1000)))
    search_params.log_search = False

    solution = routing.SolveWithParameters(search_params)
    status_code = routing.status()
    status_label = ORTOOLS_STATUS_MAP.get(status_code, f"STATUS_{status_code}")

    if solution is None:
        return None, set(), None, status_label

    depot_set = set(dm.depot_indices)
    served_ids: set[str] = set()
    hetero_routes: list[HeteroRoute] = []
    for v_idx, vehicle in enumerate(fleet):
        idx = routing.Start(v_idx)
        stops: list[int] = []
        while not routing.IsEnd(idx):
            node_idx = nodes[manager.IndexToNode(idx)]
            if node_idx not in depot_set:
                stops.append(node_idx)
                served_ids.add(dm.index_to_node_id[node_idx])
            idx = solution.Value(routing.NextVar(idx))
        if stops:
            hetero_routes.append((vehicle, dm.node_id_to_index[vehicle.depot_id], stops))

    cand = _build_hetero_solution(
        algorithm="ortools_partial_priority",
        routes_in=hetero_routes,
        instance=instance,
        dm=dm,
    )
    unassigned_ids = {c.id for c in instance.customers} - served_ids
    penalty_sum = sum(penalties_by_cust_id.get(cid, 0) for cid in unassigned_ids)
    return cand, unassigned_ids, penalty_sum, status_label


def _partial_reason(
    cust: Customer,
    *,
    max_cap: int,
    total_cap: int,
    served_demand: int,
) -> str:
    if cust.demand > max_cap:
        return f"Order demand ({cust.demand}) exceeds largest available vehicle capacity ({max_cap})."
    remaining_slack = max(0, total_cap - served_demand)
    if cust.demand > remaining_slack:
        return (
            f"Insufficient remaining fleet capacity (needs {cust.demand}, "
            f"{remaining_slack} of {total_cap} capacity unallocated after higher-priority/assigned orders)."
        )
    return "No assignment found under current fleet capacity and routing constraints."


def solve_managed_fleet_partial(
    *,
    all_original_customers: Sequence[Customer],
    routable_instance: RoutingInstance,
    oversized_optional_customers: Sequence[Customer],
    fleet: Sequence[ManagedVehicleSpec],
    dm: DistanceMatrix,
    inactive_depots_excluded: int = 0,
    unavailable_vehicles_excluded: int = 0,
    time_limit_seconds: float = 5.0,
) -> tuple[OptimizationResult, ManagedFleetSummary]:
    """Solve priority-aware partial managed-fleet dispatch when strict full coverage is infeasible.

    Never drops mandatory orders. Never runs in IFAC benchmark mode.
    """
    t_start = time.perf_counter()
    if routable_instance.distance_mode == "benchmark":
        raise ManagedFleetError(
            code="PARTIAL_DISPATCH_DISABLED_IN_BENCHMARK",
            status_code=400,
            message="Partial dispatch and dropped visits are prohibited in IFAC benchmark mode.",
        )
    if not fleet:
        raise ManagedFleetError(
            code="NO_AVAILABLE_VEHICLES",
            message="No available vehicles are assigned to active depots (total capacity 0).",
        )

    max_cap = max(v.capacity for v in fleet)
    total_cap = sum(v.capacity for v in fleet)
    mandatory_all = [c for c in all_original_customers if c.priority == "mandatory"]
    high_all = [c for c in all_original_customers if c.priority == "high"]
    std_all = [c for c in all_original_customers if c.priority == "standard"]

    oversized_mandatory = [c.id for c in mandatory_all if c.demand > max_cap]
    if oversized_mandatory:
        raise ManagedFleetError(
            code="MANDATORY_ORDER_EXCEEDS_CAPACITY",
            status_code=422,
            message=(
                f"Mandatory order(s) exceed maximum available vehicle capacity ({max_cap}): "
                f"{', '.join(oversized_mandatory[:6])}. Mandatory deliveries cannot be dropped."
            ),
            details=oversized_mandatory,
        )

    mandatory_demand = sum(c.demand for c in mandatory_all)
    if mandatory_demand > total_cap:
        shortfall = mandatory_demand - total_cap
        raise ManagedFleetError(
            code="MANDATORY_CAPACITY_SHORTFALL",
            status_code=422,
            message=(
                f"Mandatory demand ({mandatory_demand}) exceeds total available fleet capacity ({total_cap}; "
                f"shortfall: {shortfall} units). Mandatory deliveries cannot be dropped."
            ),
        )

    high_routable = [c for c in routable_instance.customers if c.priority == "high"]
    std_routable = [c for c in routable_instance.customers if c.priority == "standard"]
    p_std, p_high, _d_max, fits_int64, weight_proof = compute_hierarchical_penalties(
        dm,
        num_customers=len(routable_instance.customers),
        num_vehicles=len(fleet),
        n_high=len(high_routable),
        n_std=len(std_routable),
    )

    warnings: list[str] = list(dm.routing_warnings)
    if fits_int64:
        weight_mode = "hierarchical_penalty"
        penalties: dict[str, int] = {
            **{c.id: p_high for c in high_routable},
            **{c.id: p_std for c in std_routable},
        }
        cand, dropped_ids, penalty_cost, solver_status = _solve_ortools_disjunction_model(
            instance=routable_instance,
            fleet=fleet,
            dm=dm,
            penalties_by_cust_id=penalties,
            time_limit_seconds=time_limit_seconds,
        )
    else:
        weight_mode = "staged_lexicographic"
        warnings.append(weight_proof)
        # Stage 1: pure priority coverage without distance overflow (High penalty = n_std + 2, Standard = 1).
        stage_penalties = {
            **{c.id: len(std_routable) + 2 for c in high_routable},
            **{c.id: 1 for c in std_routable},
        }
        cand, dropped_ids, penalty_cost, solver_status = _solve_ortools_disjunction_model(
            instance=routable_instance,
            fleet=fleet,
            dm=dm,
            penalties_by_cust_id=stage_penalties,
            time_limit_seconds=max(0.5, time_limit_seconds * 0.5),
            zero_distance_cost=True,
        )
        if cand is not None:
            # Stage 2: minimize exact physical distance on the selected served subset (mandatory hard).
            served_subset_ids = {c.id for c in routable_instance.customers} - dropped_ids
            if served_subset_ids:
                sub_inst = routable_instance.model_copy(
                    update={"customers": [c for c in routable_instance.customers if c.id in served_subset_ids]}
                )
                cand_dist, _, _, status_s2 = _solve_ortools_disjunction_model(
                    instance=sub_inst,
                    fleet=fleet,
                    dm=dm,
                    penalties_by_cust_id={},
                    time_limit_seconds=max(0.5, time_limit_seconds * 0.5),
                )
                if cand_dist is not None:
                    cand = cand_dist
                    solver_status = status_s2

    if cand is None:
        if solver_status == "ROUTING_FAIL_TIMEOUT":
            raise ManagedFleetError(
                code="SOLVER_TIMEOUT",
                status_code=504,
                message=(
                    f"Partial dispatch solver timed out after {time_limit_seconds:.1f}s "
                    "without finding a valid packing for mandatory orders."
                ),
            )
        raise ManagedFleetError(
            code="MANDATORY_ORDERS_INFEASIBLE",
            status_code=422,
            message=(
                f"Aggregate capacity ({total_cap}) covers mandatory demand ({mandatory_demand}), "
                "but mandatory deliveries could not be packed into the available heterogeneous vehicles."
            ),
        )

    served_demand = cand.total_demand
    oversized_ids = {c.id for c in oversized_optional_customers}
    all_dropped_ids = dropped_ids | oversized_ids
    orig_map = {c.id: c for c in all_original_customers}
    priority_rank = {"mandatory": 0, "high": 1, "standard": 2}
    unassigned_orders = [
        UnassignedOrder(
            id=cid,
            name=orig_map[cid].name,
            demand=orig_map[cid].demand,
            priority=orig_map[cid].priority,
            reason=_partial_reason(
                orig_map[cid],
                max_cap=max_cap,
                total_cap=total_cap,
                served_demand=served_demand,
            ),
        )
        for cid in sorted(all_dropped_ids, key=lambda i: (priority_rank[orig_map[i].priority], i))
    ]

    val = validate_partial_managed_solution(
        instance=routable_instance,
        all_original_customers=all_original_customers,
        candidate=cand,
        unassigned_orders=unassigned_orders,
        fleet=fleet,
        dm=dm,
    )
    if not val.is_valid:
        raise ManagedFleetError(
            code="INVALID_PARTIAL_PLAN",
            status_code=500,
            message="Generated partial plan failed independent partial-plan validation.",
            details=val.errors,
        )

    served_ids = {c.id for c in all_original_customers} - all_dropped_ids
    high_served = sum(1 for c in high_all if c.id in served_ids)
    std_served = sum(1 for c in std_all if c.id in served_ids)
    total_demand_all = sum(c.demand for c in all_original_customers)
    unmet_demand = total_demand_all - served_demand

    partial_summary = PartialPlanSummary(
        served_customer_count=len(served_ids),
        total_customer_count=len(all_original_customers),
        served_demand=served_demand,
        unmet_demand=unmet_demand,
        total_demand=total_demand_all,
        mandatory_total=len(mandatory_all),
        mandatory_served=len(mandatory_all),
        high_total=len(high_all),
        high_served=high_served,
        high_unassigned=len(high_all) - high_served,
        standard_total=len(std_all),
        standard_served=std_served,
        standard_unassigned=len(std_all) - std_served,
        unassigned_orders=unassigned_orders,
        solver_penalty_cost=penalty_cost,
        weight_mode=weight_mode,  # type: ignore[arg-type]
        weight_proof=weight_proof,
        coverage_is_proven_optimal=False,
        recovery_options=[
            "Mark additional fleet vehicles available or raise vehicle capacity, then re-optimize for full coverage.",
            "Split or reschedule unassigned orders into a second wave or partner carrier.",
            "Review order priorities (Mandatory / High / Standard) in Deliveries if business urgency changed.",
        ],
    )

    warnings.append(
        f"PARTIAL PLAN: serving {len(served_ids)} of {len(all_original_customers)} orders "
        f"({unmet_demand} demand units unassigned). No distance savings are claimed against full demand."
    )
    if penalty_cost is not None:
        warnings.append(
            f"Internal solver priority penalty ({penalty_cost}) is kept strictly separate from physical travel distance."
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    unit = display_distance_unit(routable_instance.distance_mode)

    # Set baseline == selected partial plan so distance_saved == 0.0 (no false savings from skipped work!).
    metrics = OptimizationMetrics(
        baseline_distance=cand.total_distance,
        total_distance=cand.total_distance,
        distance_saved=0.0,
        percentage_distance_improvement=0.0,
        baseline_trucks=cand.total_trucks,
        total_trucks=cand.total_trucks,
        total_demand=served_demand,
        average_fleet_utilization_percentage=cand.fleet_utilization_percentage,
        individual_truck_utilization={r.vehicle_id: r.utilization_percentage for r in cand.routes},
        individual_route_distance={r.vehicle_id: r.total_distance for r in cand.routes},
        execution_time_ms=round(elapsed_ms, 3),
        customers_reassigned_between_depots=0,
        reassigned_customer_ids=[],
        constraint_violations=val.violation_count,
        baseline_duration_seconds=cand.total_duration_seconds,
        total_duration_seconds=cand.total_duration_seconds,
        duration_saved_seconds=0.0 if cand.total_duration_seconds is not None else None,
    )

    result = OptimizationResult(
        instance_name=routable_instance.name,
        distance_mode=routable_instance.distance_mode,
        distance_unit=unit,
        baseline=cand,
        optimized=cand,
        metrics=metrics,
        validation=val,
        selected_algorithm="ortools_partial_priority",
        execution_time_ms=round(elapsed_ms, 3),
        solver_status=solver_status,
        warnings=warnings,
        candidate_summaries=[
            {
                "algorithm": "ortools_partial_priority",
                "display_name": "OR-Tools Priority Partial Dispatch",
                "stage_order": 1,
                "execution_mode": "partial_dispatch",
                "warm_started_from": None,
                "total_distance": cand.total_distance,
                "total_distance_raw": cand.total_distance_raw,
                "total_trucks": cand.total_trucks,
                "fleet_utilization_percentage": cand.fleet_utilization_percentage,
                "distance_unit": unit,
                "execution_time_ms": round(elapsed_ms, 3),
                "distance_improvement_pct": 0.0,
                "is_valid": val.is_valid,
                "violation_count": val.violation_count,
                "status": solver_status,
                "is_selected": True,
            }
        ],
        routing_source=dm.routing_source,
        source_label=format_source_label(
            routable_instance.distance_mode,
            dm.routing_source,
            dm.routing_source == "haversine_fallback",
        ),
        matrix_id=dm.matrix_id,
        routing_fallback_used=dm.routing_source == "haversine_fallback",
        is_partial_plan=True,
        partial_plan_summary=partial_summary,
    )

    fleet_by_num = {v.vehicle_number: v for v in fleet}
    is_km = routable_instance.distance_mode in {"planar_km", "road_network"}
    breakdown: list[ManagedVehicleCostBreakdown] = []
    used_cap = 0
    total_fuel = 0.0
    total_cost = 0.0
    for route in cand.routes:
        spec = fleet_by_num[route.vehicle_id]
        used_cap += spec.capacity
        is_ev = spec.powertrain == "ev"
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

    has_diesel = any(fleet_by_num[route.vehicle_id].powertrain != "ev" for route in cand.routes)
    fleet_summary = ManagedFleetSummary(
        active_depots_count=len(routable_instance.depots),
        inactive_depots_excluded=inactive_depots_excluded,
        available_vehicles_count=len(fleet),
        unavailable_vehicles_excluded=unavailable_vehicles_excluded,
        total_available_capacity=total_cap,
        used_vehicles_count=cand.total_trucks,
        total_used_capacity=used_cap,
        customer_count=len(all_original_customers),
        total_demand=total_demand_all,
        estimated_total_fuel_liters=round(total_fuel, 2) if (is_km and has_diesel) else None,
        estimated_total_cost_inr=round(total_cost, 2) if (is_km and has_diesel) else None,
        vehicle_capacities={v.vehicle_number: v.capacity for v in fleet},
        vehicle_cost_breakdown=breakdown,
        is_partial_plan=True,
        unassigned_count=len(unassigned_orders),
        unmet_demand=unmet_demand,
    )
    return result, fleet_summary
