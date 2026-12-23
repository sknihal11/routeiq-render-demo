"""Route construction and performance metrics service for RouteIQ."""

from __future__ import annotations

from collections.abc import Sequence

from app.models import (
    CandidateSolution,
    DistanceMode,
    OptimizationMetrics,
    Route,
    RoutingInstance,
    ValidationResult,
)
from app.services.distance_matrix import DistanceMatrix


def display_distance_unit(distance_mode: DistanceMode) -> str:
    """Return the human-readable output unit matching the instance distance mode."""
    return "benchmark_units" if distance_mode == "benchmark" else "km"


def format_source_label(
    distance_mode: DistanceMode,
    routing_source: str | None = None,
    routing_fallback_used: bool = False,
) -> str:
    """Return the canonical compact cost source label for UI, analytics, and reports."""
    if distance_mode == "benchmark":
        return "IFAC units"
    if distance_mode == "planar_km":
        return "Straight-line estimate"
    if routing_fallback_used or routing_source in {"haversine_fallback", "haversine_estimate"}:
        return "Straight-line estimate"
    if routing_source == "bundled_cache":
        return "Cached road network"
    if routing_source == "osrm":
        return "Road network"
    return "Road network"


def raw_to_display_distance(raw_distance: int, distance_mode: DistanceMode) -> float:
    """Convert exact integer matrix units to the solution's display unit."""
    if distance_mode == "benchmark":
        return float(raw_distance)
    return round(raw_distance / 1000.0, 6)


def compute_node_demands(instance: RoutingInstance, dm: DistanceMatrix) -> list[int]:
    """Return integer demand aligned with DistanceMatrix indices (0 for depots)."""
    demands = [0] * dm.size
    for customer in instance.customers:
        demands[dm.node_id_to_index[customer.id]] = customer.demand
    return demands


def compute_route_raw_distance(
    depot_idx: int,
    customer_indices: Sequence[int],
    dm: DistanceMatrix,
) -> tuple[int, list[int]]:
    """Compute exact integer route total distance and per-leg distances."""
    if not customer_indices:
        return 0, []

    stops = [depot_idx, *customer_indices, depot_idx]
    legs = [dm.matrix[stops[i]][stops[i + 1]] for i in range(len(stops) - 1)]
    return sum(legs), legs


def compute_route_duration(
    depot_idx: int,
    customer_indices: Sequence[int],
    dm: DistanceMatrix,
) -> tuple[float | None, list[float] | None]:
    """Compute directional travel duration in seconds when duration matrix is present."""
    if dm.durations is None:
        return None, None
    if not customer_indices:
        return 0.0, []
    stops = [depot_idx, *customer_indices, depot_idx]
    legs = [round(dm.durations[stops[i]][stops[i + 1]], 1) for i in range(len(stops) - 1)]
    return round(sum(legs), 1), legs


def compute_total_raw_distance(
    routes: Sequence[tuple[int, Sequence[int]]],
    dm: DistanceMatrix,
) -> int:
    """Compute exact total distance in matrix units across all active routes."""
    return sum(compute_route_raw_distance(depot_idx, stops, dm)[0] for depot_idx, stops in routes)


def compute_fleet_utilization(total_demand: int, total_trucks: int, vehicle_capacity: int) -> float:
    """Compute fleet utilization percentage safely handling zero denominators."""
    denominator = total_trucks * vehicle_capacity
    if denominator <= 0:
        return 0.0
    utilization = (total_demand / denominator) * 100.0
    return min(100.0, round(utilization, 4))


def compute_distance_improvement(baseline_distance_raw: int, selected_distance_raw: int) -> float:
    """Compute percentage distance improvement safely handling zero denominators."""
    if baseline_distance_raw <= 0:
        return 0.0
    saved = baseline_distance_raw - selected_distance_raw
    return round((saved / baseline_distance_raw) * 100.0, 4)


def build_route(
    *,
    vehicle_id: str,
    depot_idx: int,
    customer_indices: Sequence[int],
    instance: RoutingInstance,
    dm: DistanceMatrix,
    demands_by_index: Sequence[int],
) -> Route:
    """Build a typed Route model with exact leg distances, load, and utilization."""
    depot_id = dm.index_to_node_id[depot_idx]
    ordered_stops = [
        depot_id,
        *(dm.index_to_node_id[idx] for idx in customer_indices),
        depot_id,
    ]
    total_load = sum(demands_by_index[idx] for idx in customer_indices)
    capacity = instance.vehicle_capacity
    remaining_capacity = max(0, capacity - total_load)
    raw_total, raw_legs = compute_route_raw_distance(depot_idx, customer_indices, dm)
    total_duration, leg_durations = compute_route_duration(depot_idx, customer_indices, dm)
    utilization = (
        min(100.0, round((total_load / capacity) * 100.0, 4)) if capacity > 0 else 0.0
    )

    return Route(
        vehicle_id=vehicle_id,
        depot_id=depot_id,
        ordered_stops=ordered_stops,
        total_load=total_load,
        remaining_capacity=remaining_capacity,
        total_distance=raw_to_display_distance(raw_total, instance.distance_mode),
        utilization_percentage=utilization,
        leg_distances=[raw_to_display_distance(leg, instance.distance_mode) for leg in raw_legs],
        total_duration_seconds=total_duration,
        leg_durations_seconds=leg_durations,
    )


def build_candidate_solution(
    *,
    algorithm: str,
    raw_routes: Sequence[tuple[int, Sequence[int]]],
    instance: RoutingInstance,
    dm: DistanceMatrix,
) -> CandidateSolution:
    """Assemble a CandidateSolution from internal (depot_idx, customer_indices) routes."""
    demands_by_index = compute_node_demands(instance, dm)
    depot_counters: dict[str, int] = {}
    routes: list[Route] = []
    customer_depot_assignments: dict[str, str] = {}
    total_distance_raw = 0
    total_demand = 0

    for depot_idx, customer_indices in raw_routes:
        if not customer_indices:
            continue

        depot_id = dm.index_to_node_id[depot_idx]
        depot_counters[depot_id] = depot_counters.get(depot_id, 0) + 1
        vehicle_id = f"V-{depot_id}-{depot_counters[depot_id]}"

        route_raw_dist, _ = compute_route_raw_distance(depot_idx, customer_indices, dm)
        total_distance_raw += route_raw_dist

        route = build_route(
            vehicle_id=vehicle_id,
            depot_idx=depot_idx,
            customer_indices=customer_indices,
            instance=instance,
            dm=dm,
            demands_by_index=demands_by_index,
        )
        routes.append(route)
        total_demand += route.total_load

        for cust_idx in customer_indices:
            customer_id = dm.index_to_node_id[cust_idx]
            customer_depot_assignments[customer_id] = depot_id

    total_trucks = len(routes)
    unit = display_distance_unit(instance.distance_mode)
    total_distance = raw_to_display_distance(total_distance_raw, instance.distance_mode)
    fleet_utilization = compute_fleet_utilization(
        total_demand=total_demand,
        total_trucks=total_trucks,
        vehicle_capacity=instance.vehicle_capacity,
    )
    total_duration: float | None = None
    if dm.durations is not None:
        total_duration = round(
            sum(r.total_duration_seconds or 0.0 for r in routes),
            1,
        )

    return CandidateSolution(
        algorithm=algorithm,
        routes=routes,
        total_distance=total_distance,
        total_distance_raw=total_distance_raw,
        total_trucks=total_trucks,
        total_demand=total_demand,
        fleet_utilization_percentage=fleet_utilization,
        distance_unit=unit,
        customer_depot_assignments=customer_depot_assignments,
        total_duration_seconds=total_duration,
        routing_source=dm.routing_source,
        matrix_id=dm.matrix_id,
    )


def compute_metrics(
    *,
    baseline: CandidateSolution,
    selected: CandidateSolution,
    validation: ValidationResult,
    execution_time_ms: float,
    distance_mode: DistanceMode,
) -> OptimizationMetrics:
    """Compute comparison and operational metrics for the selected solution vs baseline."""
    raw_saved = max(0, baseline.total_distance_raw - selected.total_distance_raw)
    distance_saved = raw_to_display_distance(raw_saved, distance_mode)
    pct_improvement = compute_distance_improvement(
        baseline.total_distance_raw,
        selected.total_distance_raw,
    )
    if pct_improvement < 0:
        pct_improvement = 0.0

    reassigned_ids = sorted(
        customer_id
        for customer_id, baseline_depot in baseline.customer_depot_assignments.items()
        if selected.customer_depot_assignments.get(customer_id) not in (None, baseline_depot)
    )

    base_dur = baseline.total_duration_seconds
    sel_dur = selected.total_duration_seconds
    dur_saved = (
        round(base_dur - sel_dur, 1)
        if base_dur is not None and sel_dur is not None
        else None
    )

    return OptimizationMetrics(
        baseline_distance=baseline.total_distance,
        total_distance=selected.total_distance,
        distance_saved=distance_saved,
        percentage_distance_improvement=pct_improvement,
        baseline_trucks=baseline.total_trucks,
        total_trucks=selected.total_trucks,
        total_demand=selected.total_demand,
        average_fleet_utilization_percentage=selected.fleet_utilization_percentage,
        individual_truck_utilization={
            route.vehicle_id: route.utilization_percentage for route in selected.routes
        },
        individual_route_distance={
            route.vehicle_id: route.total_distance for route in selected.routes
        },
        execution_time_ms=round(execution_time_ms, 3),
        customers_reassigned_between_depots=len(reassigned_ids),
        reassigned_customer_ids=reassigned_ids,
        constraint_violations=validation.violation_count,
        baseline_duration_seconds=base_dur,
        total_duration_seconds=sel_dur,
        duration_saved_seconds=dur_saved,
    )
