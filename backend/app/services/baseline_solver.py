"""Deterministic nearest-depot and nearest-neighbour baseline solver."""

from __future__ import annotations

from app.models import CandidateSolution, RoutingInstance
from app.services.distance_matrix import DistanceMatrix
from app.services.metrics_service import build_candidate_solution, compute_node_demands


def assign_customers_to_nearest_depot(
    dm: DistanceMatrix,
) -> dict[int, list[int]]:
    """Assign each customer index to its nearest depot, breaking ties by node ID."""
    sorted_depot_indices = sorted(dm.depot_indices, key=lambda idx: dm.index_to_node_id[idx])
    assignments: dict[int, list[int]] = {depot_idx: [] for depot_idx in sorted_depot_indices}

    for cust_idx in sorted(dm.customer_indices, key=lambda idx: dm.index_to_node_id[idx]):
        nearest_depot = min(
            sorted_depot_indices,
            key=lambda depot_idx: (
                dm.matrix[depot_idx][cust_idx] + dm.matrix[cust_idx][depot_idx],
                dm.index_to_node_id[depot_idx],
            ),
        )
        assignments[nearest_depot].append(cust_idx)

    return assignments


def run_baseline_solver(
    instance: RoutingInstance,
    dm: DistanceMatrix,
) -> CandidateSolution:
    """Build a deterministic nearest-depot, nearest-neighbour CVRP solution."""
    demands = compute_node_demands(instance, dm)
    capacity = instance.vehicle_capacity
    depot_assignments = assign_customers_to_nearest_depot(dm)
    raw_routes: list[tuple[int, list[int]]] = []

    for depot_idx in sorted(dm.depot_indices, key=lambda idx: dm.index_to_node_id[idx]):
        unvisited = set(depot_assignments[depot_idx])

        while unvisited:
            current_idx = depot_idx
            remaining_capacity = capacity
            route_stops: list[int] = []

            while True:
                feasible = [
                    cust_idx for cust_idx in unvisited if demands[cust_idx] <= remaining_capacity
                ]
                if not feasible:
                    break

                next_customer = min(
                    feasible,
                    key=lambda cust_idx: (
                        dm.matrix[current_idx][cust_idx],
                        dm.index_to_node_id[cust_idx],
                    ),
                )
                route_stops.append(next_customer)
                unvisited.remove(next_customer)
                remaining_capacity -= demands[next_customer]
                current_idx = next_customer

            if not route_stops:
                raise ValueError(
                    f"Baseline solver could not fit any remaining customer at depot "
                    f"'{dm.index_to_node_id[depot_idx]}' within capacity {capacity}."
                )

            raw_routes.append((depot_idx, route_stops))

    return build_candidate_solution(
        algorithm="baseline",
        raw_routes=raw_routes,
        instance=instance,
        dm=dm,
    )
