"""Fixed-fleet OR-Tools and insertion solvers for pre-dispatch scenario replanning."""

from __future__ import annotations

import time
from collections.abc import Sequence

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.models import CandidateSolution, Route, RoutingInstance
from app.services.distance_matrix import DistanceMatrix
from app.services.local_search import _best_insertion, _removal_delta, two_opt_route
from app.services.metrics_service import (
    compute_fleet_utilization,
    compute_node_demands,
    compute_route_raw_distance,
    display_distance_unit,
    raw_to_display_distance,
)
from app.services.optimization_solver import ORTOOLS_STATUS_MAP

# (vehicle_id, depot_idx)
VehicleSpec = tuple[str, int]
# (vehicle_id, depot_idx, customer_indices)
NamedRoute = tuple[str, int, list[int]]


def build_named_candidate_solution(
    *,
    algorithm: str,
    named_routes: Sequence[NamedRoute],
    instance: RoutingInstance,
    dm: DistanceMatrix,
) -> CandidateSolution:
    """Build a CandidateSolution preserving exact surviving/reserve vehicle IDs."""
    demands = compute_node_demands(instance, dm)
    capacity = instance.vehicle_capacity
    routes: list[Route] = []
    customer_depot_assignments: dict[str, str] = {}
    total_distance_raw = 0
    total_demand = 0

    for vehicle_id, depot_idx, customer_indices in named_routes:
        if not customer_indices:
            continue

        depot_id = dm.index_to_node_id[depot_idx]
        ordered_stops = [
            depot_id,
            *(dm.index_to_node_id[c] for c in customer_indices),
            depot_id,
        ]
        total_load = sum(demands[c] for c in customer_indices)
        remaining_capacity = max(0, capacity - total_load)
        raw_total, raw_legs = compute_route_raw_distance(depot_idx, customer_indices, dm)
        utilization = (
            min(100.0, round((total_load / capacity) * 100.0, 4)) if capacity > 0 else 0.0
        )

        routes.append(
            Route(
                vehicle_id=vehicle_id,
                depot_id=depot_id,
                ordered_stops=ordered_stops,
                total_load=total_load,
                remaining_capacity=remaining_capacity,
                total_distance=raw_to_display_distance(raw_total, instance.distance_mode),
                utilization_percentage=utilization,
                leg_distances=[
                    raw_to_display_distance(leg, instance.distance_mode) for leg in raw_legs
                ],
            )
        )
        total_distance_raw += raw_total
        total_demand += total_load

        for c in customer_indices:
            customer_depot_assignments[dm.index_to_node_id[c]] = depot_id

    total_trucks = len(routes)
    return CandidateSolution(
        algorithm=algorithm,
        routes=routes,
        total_distance=raw_to_display_distance(total_distance_raw, instance.distance_mode),
        total_distance_raw=total_distance_raw,
        total_trucks=total_trucks,
        total_demand=total_demand,
        fleet_utilization_percentage=compute_fleet_utilization(
            total_demand=total_demand,
            total_trucks=total_trucks,
            vehicle_capacity=capacity,
        ),
        distance_unit=display_distance_unit(instance.distance_mode),
        customer_depot_assignments=customer_depot_assignments,
    )


def try_min_cost_insertion(
    *,
    base_routes: Sequence[NamedRoute],
    new_cust_idx: int,
    demands: Sequence[int],
    capacity: int,
    dm: DistanceMatrix,
    allow_empty_routes: bool = True,
) -> list[NamedRoute] | None:
    """Insert new_cust_idx at the minimum additional distance feasible position across routes."""
    new_demand = demands[new_cust_idx]
    matrix = dm.matrix
    best_choice: tuple[int, int, int] | None = None  # (delta, route_idx, insert_pos)

    for r_idx, (_, depot_idx, stops) in enumerate(base_routes):
        if not stops and not allow_empty_routes:
            continue
        load = sum(demands[c] for c in stops)
        if load + new_demand > capacity:
            continue
        delta, pos = _best_insertion(depot_idx, stops, new_cust_idx, matrix)
        if best_choice is None or delta < best_choice[0]:
            best_choice = (delta, r_idx, pos)

    if best_choice is None:
        return None

    _, target_idx, insert_pos = best_choice
    updated: list[NamedRoute] = [(vid, d, list(stops)) for vid, d, stops in base_routes]
    updated[target_idx][2].insert(insert_pos, new_cust_idx)
    return updated


def improve_fixed_fleet_routes(
    routes: Sequence[NamedRoute],
    demands: Sequence[int],
    capacity: int,
    dm: DistanceMatrix,
    *,
    max_iterations: int = 30,
    time_limit_seconds: float = 1.5,
) -> list[NamedRoute]:
    """Bounded 2-opt and cross-route relocation strictly preserving fixed vehicle depots."""
    working: list[NamedRoute] = [(vid, d, list(stops)) for vid, d, stops in routes]
    loads = [sum(demands[c] for c in stops) for _, _, stops in working]
    matrix = dm.matrix
    deadline = time.perf_counter() + max(0.0, time_limit_seconds)

    for _ in range(max_iterations):
        if time.perf_counter() >= deadline:
            break
        improved = False

        # Cross-route / cross-depot relocation without altering any vehicle's home depot.
        best_move: tuple[int, int, int, int, int] | None = None
        for r_from in range(len(working)):
            _, d_from, s_from = working[r_from]
            if not s_from:
                continue
            single_stop = len(s_from) == 1
            for pos_from, cust_idx in enumerate(s_from):
                if time.perf_counter() >= deadline:
                    return working
                c_demand = demands[cust_idx]
                rem_delta = (
                    -compute_route_raw_distance(d_from, s_from, dm)[0]
                    if single_stop
                    else _removal_delta(d_from, s_from, pos_from, matrix)
                )
                for r_to in range(len(working)):
                    if r_to == r_from:
                        continue
                    _, d_to, s_to = working[r_to]
                    if loads[r_to] + c_demand > capacity:
                        continue
                    ins_delta, pos_to = _best_insertion(d_to, s_to, cust_idx, matrix)
                    net_delta = rem_delta + ins_delta
                    if net_delta < 0 or (net_delta == 0 and single_stop and s_to):
                        if best_move is None or net_delta < best_move[0]:
                            best_move = (net_delta, r_from, pos_from, r_to, pos_to)

        if best_move is not None:
            _, r_from, pos_from, r_to, pos_to = best_move
            cust_idx = working[r_from][2].pop(pos_from)
            working[r_to][2].insert(pos_to, cust_idx)
            loads[r_from] -= demands[cust_idx]
            loads[r_to] += demands[cust_idx]
            improved = True

        # Per-route 2-opt preserving each vehicle's home depot.
        for r_idx, (vid, depot_idx, stops) in enumerate(working):
            if time.perf_counter() >= deadline:
                break
            if len(stops) < 2:
                continue
            new_stops, _, did_opt = two_opt_route(depot_idx, stops, dm, deadline=deadline)
            if did_opt:
                working[r_idx] = (vid, depot_idx, new_stops)
                improved = True

        if not improved:
            break

    return working


def solve_fixed_fleet_ortools(
    *,
    instance: RoutingInstance,
    dm: DistanceMatrix,
    fleet_specs: Sequence[VehicleSpec],
    algorithm_label: str,
    warm_start_routes: Sequence[NamedRoute] | None = None,
    time_limit_seconds: float = 5.0,
) -> tuple[CandidateSolution | None, str, list[str]]:
    """Solve mandatory multi-depot routing using strictly the supplied fixed fleet.

    Never creates extra vehicles and never drops customers.
    Returns (candidate_or_none, status_kind, warnings) where status_kind is one of:
    'feasible', 'solver_timeout', 'no_feasible_solution_found'.
    """
    warnings: list[str] = []

    if not fleet_specs:
        return None, "no_feasible_solution_found", ["No available vehicles remain in the fleet."]

    if time_limit_seconds <= 0:
        warnings.append(
            f"Solver time limit ({time_limit_seconds}s) is non-positive; replanning search was skipped."
        )
        return None, "solver_timeout", warnings

    demands = compute_node_demands(instance, dm)
    # OR-Tools treats every non-terminal node as a mandatory visit. Keep
    # only active homes and customers, mapping back to the original matrix.
    nodes = sorted({home for _, home in fleet_specs}) + list(dm.customer_indices)
    local = {node: i for i, node in enumerate(nodes)}
    starts = [local[home] for _, home in fleet_specs]
    num_vehicles = len(fleet_specs)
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
    routing.AddDimensionWithVehicleCapacity(
        demand_idx,
        0,
        [instance.vehicle_capacity] * num_vehicles,
        True,
        "Capacity",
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
    solve_start = time.perf_counter()

    if warm_start_routes is not None:
        routes_by_vid = {vid: stops for vid, _, stops in warm_start_routes}
        assigned = [c for vid, _ in fleet_specs for c in routes_by_vid.get(vid, [])]
        if len(assigned) == len(dm.customer_indices) and set(assigned) == set(dm.customer_indices):
            solver_routes = [
                [manager.NodeToIndex(local[c]) for c in routes_by_vid.get(vid, [])]
                for vid, _ in fleet_specs
            ]
            initial_assignment = routing.ReadAssignmentFromRoutes(solver_routes, True)
            if initial_assignment is not None:
                solution = routing.SolveFromAssignmentWithParameters(
                    initial_assignment, search_params
                )
            else:
                warnings.append(
                    "Could not warm-start fixed-fleet solver from insertion routes; using parallel cheapest insertion."
                )

    if solution is None:
        elapsed_so_far = time.perf_counter() - solve_start
        if elapsed_so_far >= time_limit_seconds * 0.9:
            warnings.append(
                f"OR-Tools reached the {time_limit_seconds:.3f}s time limit before completing search."
            )
            return None, "solver_timeout", warnings
        search_params.time_limit.FromMilliseconds(max(1, int((time_limit_seconds - elapsed_so_far) * 1000)))
        solution = routing.SolveWithParameters(search_params)

    elapsed = time.perf_counter() - solve_start
    status_code = routing.status()
    status_label = ORTOOLS_STATUS_MAP.get(status_code, f"STATUS_{status_code}")

    if solution is None:
        if status_label == "ROUTING_FAIL_TIMEOUT" or elapsed >= time_limit_seconds * 0.9:
            warnings.append(
                f"OR-Tools timed out after {time_limit_seconds:.3f}s without finding a feasible revised plan "
                "(this does not prove mathematical infeasibility)."
            )
            return None, "solver_timeout", warnings

        warnings.append(
            f"OR-Tools could not pack all mandatory deliveries into the fixed fleet (status: {status_label})."
        )
        return None, "no_feasible_solution_found", warnings

    depot_set = set(dm.depot_indices)
    named_routes: list[NamedRoute] = []
    for v_idx, (vehicle_id, depot_idx) in enumerate(fleet_specs):
        idx = routing.Start(v_idx)
        stops: list[int] = []
        while not routing.IsEnd(idx):
            node_idx = nodes[manager.IndexToNode(idx)]
            if node_idx not in depot_set:
                stops.append(node_idx)
            idx = solution.Value(routing.NextVar(idx))
        if stops:
            named_routes.append((vehicle_id, depot_idx, stops))

    candidate = build_named_candidate_solution(
        algorithm=algorithm_label,
        named_routes=named_routes,
        instance=instance,
        dm=dm,
    )
    return candidate, "feasible", warnings
