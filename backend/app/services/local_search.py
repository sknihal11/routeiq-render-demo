"""Reusable local search heuristics for multi-depot CVRP route improvement."""

from __future__ import annotations

import time
from collections.abc import Sequence

from app.models import CandidateSolution, RoutingInstance
from app.services.distance_matrix import DistanceMatrix
from app.services.metrics_service import (
    build_candidate_solution,
    compute_node_demands,
    compute_route_raw_distance,
    compute_total_raw_distance,
)

MutableRoute = tuple[int, list[int]]


def extract_raw_routes_from_solution(
    solution: CandidateSolution,
    dm: DistanceMatrix,
) -> list[MutableRoute]:
    """Convert a CandidateSolution into mutable (depot_idx, customer_indices) routes."""
    raw_routes: list[MutableRoute] = []
    for route in solution.routes:
        if len(route.ordered_stops) < 3:
            continue
        depot_idx = dm.node_id_to_index[route.depot_id]
        customer_indices = [dm.node_id_to_index[stop_id] for stop_id in route.ordered_stops[1:-1]]
        raw_routes.append((depot_idx, customer_indices))
    return raw_routes


def _insertion_delta(
    depot_idx: int,
    stops: Sequence[int],
    cust_idx: int,
    pos: int,
    matrix: list[list[int]],
) -> int:
    """Compute exact incremental distance delta for inserting cust_idx at position pos."""
    prev_node = depot_idx if pos == 0 else stops[pos - 1]
    next_node = depot_idx if pos == len(stops) else stops[pos]
    return matrix[prev_node][cust_idx] + matrix[cust_idx][next_node] - matrix[prev_node][next_node]


def _removal_delta(
    depot_idx: int,
    stops: Sequence[int],
    pos: int,
    matrix: list[list[int]],
) -> int:
    """Compute exact incremental distance delta for removing stops[pos]."""
    cust_idx = stops[pos]
    prev_node = depot_idx if pos == 0 else stops[pos - 1]
    next_node = depot_idx if pos == len(stops) - 1 else stops[pos + 1]
    return matrix[prev_node][next_node] - (matrix[prev_node][cust_idx] + matrix[cust_idx][next_node])


def _best_insertion(
    depot_idx: int,
    stops: Sequence[int],
    cust_idx: int,
    matrix: list[list[int]],
) -> tuple[int, int]:
    """Return (best_delta, best_pos) for inserting cust_idx into stops."""
    best_delta: int | None = None
    best_pos = 0
    for pos in range(len(stops) + 1):
        delta = _insertion_delta(depot_idx, stops, cust_idx, pos, matrix)
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best_pos = pos
    assert best_delta is not None
    return best_delta, best_pos


def _segment_directional_cost(
    prev_node: int,
    segment: Sequence[int],
    next_node: int,
    matrix: list[list[int]],
) -> int:
    """Compute exact directional travel cost prev_node -> segment -> next_node."""
    cost = matrix[prev_node][segment[0]]
    for k in range(len(segment) - 1):
        cost += matrix[segment[k]][segment[k + 1]]
    cost += matrix[segment[-1]][next_node]
    return cost


def two_opt_route(
    depot_idx: int,
    customer_indices: Sequence[int],
    dm: DistanceMatrix,
    *,
    deadline: float | None = None,
) -> tuple[list[int], int, bool]:
    """Optimize a single route via 2-opt segment reversals, preserving start/end depot.

    On symmetric matrices uses the O(1) boundary-edge delta. On asymmetric matrices
    (e.g., OSRM road_network), evaluates the full reversed segment cost directionally
    so one-way streets and asymmetric turns are scored accurately.
    """
    stops = list(customer_indices)
    matrix = dm.matrix
    is_symmetric = dm.is_symmetric
    improved = False

    if len(stops) >= 2:
        keep_searching = True
        while keep_searching:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            keep_searching = False
            n = len(stops)
            for i in range(n - 1):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                prev_node = depot_idx if i == 0 else stops[i - 1]
                first_node = stops[i]
                for j in range(i + 1, n):
                    last_node = stops[j]
                    next_node = depot_idx if j == n - 1 else stops[j + 1]
                    if is_symmetric:
                        old_cost = matrix[prev_node][first_node] + matrix[last_node][next_node]
                        new_cost = matrix[prev_node][last_node] + matrix[first_node][next_node]
                    else:
                        segment = stops[i : j + 1]
                        old_cost = _segment_directional_cost(prev_node, segment, next_node, matrix)
                        new_cost = _segment_directional_cost(
                            prev_node, list(reversed(segment)), next_node, matrix
                        )
                    if new_cost < old_cost:
                        stops[i : j + 1] = reversed(stops[i : j + 1])
                        improved = True
                        keep_searching = True
                        break
                if keep_searching:
                    break

    total_distance, _ = compute_route_raw_distance(depot_idx, stops, dm)
    return stops, total_distance, improved


def relocate_customers(
    routes: list[MutableRoute],
    demands: Sequence[int],
    capacity: int,
    dm: DistanceMatrix,
    *,
    deadline: float | None = None,
) -> tuple[list[MutableRoute], bool]:
    """Relocate customers across routes and depots when total distance improves (or ties with fewer trucks)."""
    matrix = dm.matrix
    loads = [sum(demands[c] for c in stops) for _, stops in routes]
    improved_any = False

    keep_searching = True
    while keep_searching:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        keep_searching = False
        best_move: tuple[int, int, int, int, int, int] | None = None
        # (net_delta, eliminates_route_flag, r_from, pos_from, r_to, pos_to)

        for r_from in range(len(routes)):
            depot_from, stops_from = routes[r_from]
            if not stops_from:
                continue
            eliminates_route = 1 if len(stops_from) == 1 else 0

            for pos_from, cust_idx in enumerate(stops_from):
                if deadline is not None and time.perf_counter() >= deadline:
                    return routes, improved_any
                cust_demand = demands[cust_idx]
                rem_delta = (
                    -compute_route_raw_distance(depot_from, stops_from, dm)[0]
                    if eliminates_route
                    else _removal_delta(depot_from, stops_from, pos_from, matrix)
                )

                for r_to in range(len(routes)):
                    if r_to == r_from:
                        continue
                    depot_to, stops_to = routes[r_to]
                    if not stops_to or loads[r_to] + cust_demand > capacity:
                        continue

                    ins_delta, pos_to = _best_insertion(depot_to, stops_to, cust_idx, matrix)
                    net_delta = rem_delta + ins_delta

                    is_better = net_delta < 0 or (net_delta == 0 and eliminates_route == 1)
                    if not is_better:
                        continue

                    candidate_key = (net_delta, -eliminates_route)
                    if best_move is None or candidate_key < (best_move[0], -best_move[1]):
                        best_move = (
                            net_delta,
                            eliminates_route,
                            r_from,
                            pos_from,
                            r_to,
                            pos_to,
                        )

        if best_move is not None:
            _, _, r_from, pos_from, r_to, pos_to = best_move
            cust_idx = routes[r_from][1].pop(pos_from)
            routes[r_to][1].insert(pos_to, cust_idx)
            loads[r_from] -= demands[cust_idx]
            loads[r_to] += demands[cust_idx]
            improved_any = True
            keep_searching = True

            if not routes[r_from][1]:
                routes.pop(r_from)
                loads.pop(r_from)

    return routes, improved_any


def consolidate_routes(
    routes: list[MutableRoute],
    demands: Sequence[int],
    capacity: int,
    dm: DistanceMatrix,
    *,
    deadline: float | None = None,
) -> tuple[list[MutableRoute], bool]:
    """Attempt to absorb underutilized routes (single-customer first) into remaining routes."""
    matrix = dm.matrix
    improved_any = False

    keep_searching = True
    while keep_searching and len(routes) > 1:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        keep_searching = False
        current_total = compute_total_raw_distance(routes, dm)

        # Prioritize single-customer routes first, then lowest total load.
        donor_order = sorted(
            range(len(routes)),
            key=lambda idx: (
                0 if len(routes[idx][1]) == 1 else 1,
                sum(demands[c] for c in routes[idx][1]),
                len(routes[idx][1]),
                idx,
            ),
        )

        for donor_idx in donor_order:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            donor_customers = list(routes[donor_idx][1])
            if not donor_customers:
                continue

            # Work on a trial copy so infeasible partial consolidations leave routes intact.
            trial_routes: list[MutableRoute] = [
                (d, list(s)) for i, (d, s) in enumerate(routes) if i != donor_idx
            ]
            trial_loads = [sum(demands[c] for c in s) for _, s in trial_routes]

            # Insert heaviest customers first for better bin-packing feasibility.
            customers_to_place = sorted(
                donor_customers,
                key=lambda c: (-demands[c], dm.index_to_node_id[c]),
            )

            placed_all = True
            for cust_idx in customers_to_place:
                if deadline is not None and time.perf_counter() >= deadline:
                    return routes, improved_any
                cust_demand = demands[cust_idx]
                best_choice: tuple[int, int, int] | None = None  # (delta, r_idx, pos)
                for r_idx, (depot_idx, stops) in enumerate(trial_routes):
                    if trial_loads[r_idx] + cust_demand > capacity:
                        continue
                    delta, pos = _best_insertion(depot_idx, stops, cust_idx, matrix)
                    if best_choice is None or delta < best_choice[0]:
                        best_choice = (delta, r_idx, pos)

                if best_choice is None:
                    placed_all = False
                    break

                _, target_r, target_pos = best_choice
                trial_routes[target_r][1].insert(target_pos, cust_idx)
                trial_loads[target_r] += cust_demand

            if not placed_all:
                continue

            new_total = compute_total_raw_distance(trial_routes, dm)
            # Consolidation strictly reduces route count by 1, so <= total distance is accepted.
            if new_total <= current_total:
                routes = trial_routes
                improved_any = True
                keep_searching = True
                break

    return routes, improved_any


def optimize_route_depots(
    routes: list[MutableRoute],
    dm: DistanceMatrix,
) -> tuple[list[MutableRoute], bool]:
    """Reassign any route to a better depot if total round-trip distance strictly decreases."""
    matrix = dm.matrix
    sorted_depots = sorted(dm.depot_indices, key=lambda idx: dm.index_to_node_id[idx])
    improved = False

    for i, (current_depot, stops) in enumerate(routes):
        if not stops:
            continue
        first_stop, last_stop = stops[0], stops[-1]
        best_depot = current_depot
        best_cost = matrix[current_depot][first_stop] + matrix[last_stop][current_depot]

        for depot_idx in sorted_depots:
            cost = matrix[depot_idx][first_stop] + matrix[last_stop][depot_idx]
            if cost < best_cost:
                best_cost = cost
                best_depot = depot_idx

        if best_depot != current_depot:
            routes[i] = (best_depot, stops)
            improved = True

    return routes, improved


def run_local_search(
    instance: RoutingInstance,
    dm: DistanceMatrix,
    initial_solution: CandidateSolution,
    *,
    max_iterations: int = 50,
    time_limit_seconds: float = 2.0,
) -> CandidateSolution:
    """Apply bounded route consolidation, cross-depot relocation, depot swap, and 2-opt."""
    demands = compute_node_demands(instance, dm)
    capacity = instance.vehicle_capacity
    routes = extract_raw_routes_from_solution(initial_solution, dm)
    deadline = time.perf_counter() + max(0.0, time_limit_seconds) if time_limit_seconds >= 0 else None

    for _ in range(max(0, max_iterations)):
        if deadline is not None and time.perf_counter() >= deadline:
            break

        improved = False

        routes, did_consolidate = consolidate_routes(
            routes, demands, capacity, dm, deadline=deadline
        )
        improved = improved or did_consolidate

        routes, did_relocate = relocate_customers(
            routes, demands, capacity, dm, deadline=deadline
        )
        improved = improved or did_relocate

        routes, did_swap_depot = optimize_route_depots(routes, dm)
        improved = improved or did_swap_depot

        for idx, (depot_idx, stops) in enumerate(routes):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            new_stops, _, did_2opt = two_opt_route(depot_idx, stops, dm, deadline=deadline)
            if did_2opt:
                routes[idx] = (depot_idx, new_stops)
                improved = True

        if not improved:
            break

    routes = [(depot_idx, stops) for depot_idx, stops in routes if stops]

    return build_candidate_solution(
        algorithm="local_search",
        raw_routes=routes,
        instance=instance,
        dm=dm,
    )
