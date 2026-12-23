"""Stateless pre-dispatch scenario evaluation services (vehicle unavailable & new delivery)."""

from __future__ import annotations

import time
from collections.abc import Sequence

from app.models import CandidateSolution, Customer, RoutingInstance, ScenarioResult
from app.services.data_validator import DatasetValidationError, validate_routing_instance
from app.services.distance_matrix import DistanceMatrix, build_distance_matrix
from app.services.metrics_service import (
    compute_node_demands,
    format_source_label,
    raw_to_display_distance,
)


def _cost_basis_compatible(
    mode: str,
    orig_source: str | None,
    new_source: str | None,
) -> bool:
    """Return False when comparing road-network distances against straight-line estimates."""
    if mode != "road_network":
        return True
    if not orig_source or not new_source:
        return True
    road_sources = {"osrm", "bundled_cache"}
    if orig_source in road_sources and new_source in road_sources:
        return True
    return orig_source == new_source
from app.services.road_distance_service import resolve_road_distance_matrix
from app.services.scenario_solver import (
    NamedRoute,
    VehicleSpec,
    build_named_candidate_solution,
    improve_fixed_fleet_routes,
    solve_fixed_fleet_ortools,
    try_min_cost_insertion,
)
from app.services.solution_validator import validate_solution


def _next_reserve_vehicle_id(depot_id: str, existing_ids: set[str]) -> str:
    idx = 1
    while True:
        candidate = f"V-{depot_id}-R{idx}"
        if candidate not in existing_ids:
            return candidate
        idx += 1


def _customer_assignment_map(plan: CandidateSolution) -> dict[str, tuple[str, str]]:
    """Map customer_id -> (vehicle_id, depot_id)."""
    mapping: dict[str, tuple[str, str]] = {}
    for route in plan.routes:
        for stop_id in route.ordered_stops[1:-1]:
            mapping[stop_id] = (route.vehicle_id, route.depot_id)
    return mapping


def _compute_route_diffs(
    original_plan: CandidateSolution,
    revised_plan: CandidateSolution,
) -> tuple[list[str], list[str]]:
    """Return (reassigned_customer_ids, changed_vehicle_ids)."""
    orig_assignments = _customer_assignment_map(original_plan)
    rev_assignments = _customer_assignment_map(revised_plan)

    reassigned = sorted(
        cid
        for cid, (rev_vid, rev_did) in rev_assignments.items()
        if cid in orig_assignments and orig_assignments[cid] != (rev_vid, rev_did)
    )

    orig_stops = {r.vehicle_id: r.ordered_stops for r in original_plan.routes}
    rev_stops = {r.vehicle_id: r.ordered_stops for r in revised_plan.routes}

    changed_vehicles = sorted(
        vid
        for vid in set(orig_stops) | set(rev_stops)
        if orig_stops.get(vid) != rev_stops.get(vid)
    )
    return reassigned, changed_vehicles


def _resolve_scenario_dm(
    instance: RoutingInstance,
    *,
    allow_straight_line_fallback: bool = False,
) -> DistanceMatrix:
    if instance.distance_mode == "road_network":
        return resolve_road_distance_matrix(
            instance,
            allow_straight_line_fallback=allow_straight_line_fallback,
        )
    return build_distance_matrix(instance)


def _validate_base_instance_and_plan(
    instance: RoutingInstance,
    original_plan: CandidateSolution,
    *,
    dm: DistanceMatrix | None = None,
) -> None:
    validate_routing_instance(instance)
    if instance.has_schedule or original_plan.algorithm == "ortools_vrptw":
        raise DatasetValidationError("Scheduled deliveries require a fresh time-window optimization.")
    validation = validate_solution(instance, original_plan, dm=dm)
    if not validation.is_valid:
        raise DatasetValidationError(
            [
                "Original plan failed validation against the provided routing instance.",
                *validation.errors,
            ]
        )


def _validate_reserve_depot(
    instance: RoutingInstance,
    add_reserve_truck: bool,
    reserve_depot_id: str | None,
) -> str | None:
    if not add_reserve_truck:
        return None
    depot_ids = {d.id for d in instance.depots}
    cleaned = (reserve_depot_id or "").strip()
    if not cleaned:
        raise DatasetValidationError(
            "reserve_depot_id must be specified when add_reserve_truck is enabled."
        )
    if cleaned not in depot_ids:
        raise DatasetValidationError(
            f"Unknown reserve depot ID '{cleaned}'. Available depots: {', '.join(sorted(depot_ids))}."
        )
    return cleaned


def run_vehicle_unavailable_scenario(
    *,
    instance: RoutingInstance,
    original_plan: CandidateSolution,
    unavailable_vehicle_id: str,
    add_reserve_truck: bool = False,
    reserve_depot_id: str | None = None,
    time_limit_seconds: float = 5.0,
    allow_straight_line_fallback: bool = False,
) -> ScenarioResult:
    """Evaluate removing one active truck before departure using a fixed surviving fleet."""
    start_time = time.perf_counter()
    base_dm = (
        _resolve_scenario_dm(
            instance, allow_straight_line_fallback=allow_straight_line_fallback
        )
        if instance.distance_mode == "road_network"
        else None
    )
    _validate_base_instance_and_plan(instance, original_plan, dm=base_dm)
    chosen_reserve_depot = _validate_reserve_depot(instance, add_reserve_truck, reserve_depot_id)

    unavailable_route = next(
        (r for r in original_plan.routes if r.vehicle_id == unavailable_vehicle_id),
        None,
    )
    if unavailable_route is None:
        raise DatasetValidationError(
            f"Vehicle '{unavailable_vehicle_id}' is not an active route in the original plan."
        )

    affected_customers = list(unavailable_route.ordered_stops[1:-1])
    surviving_routes = [r for r in original_plan.routes if r.vehicle_id != unavailable_vehicle_id]
    total_demand = sum(c.demand for c in instance.customers)
    remaining_capacity = (len(surviving_routes) + int(chosen_reserve_depot is not None)) * instance.vehicle_capacity
    shortfall = max(0, total_demand - remaining_capacity)
    total_customers = len(instance.customers)

    if shortfall > 0:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        suggestion = (
            "Enable a reserve truck at one of the depots to cover the shortfall."
            if not add_reserve_truck
            else f"One reserve truck is still short by {shortfall} units of capacity."
        )
        return ScenarioResult(
            scenario_type="vehicle_unavailable",
            scenario_status="insufficient_capacity",
            original_plan=original_plan,
            revised_plan=None,
            revised_instance=None,
            affected_customers=affected_customers,
            unavailable_vehicle_id=unavailable_vehicle_id,
            reserve_truck_depot_id=chosen_reserve_depot,
            total_demand=total_demand,
            remaining_fleet_capacity=remaining_capacity,
            capacity_shortfall=shortfall,
            min_additional_capacity_required=shortfall,
            delivery_coverage=f"0 / {total_customers} revised (original plan preserved)",
            validation_results=None,
            execution_time_ms=round(elapsed_ms, 3),
            message=(
                f"Removing truck {unavailable_vehicle_id} leaves {remaining_capacity} capacity "
                f"for {total_demand} total demand (shortfall: {shortfall} units, "
                f"{len(affected_customers)} affected deliver{'y' if len(affected_customers) == 1 else 'ies'}). "
                f"{suggestion}"
            ),
        )

    # Attempt OR-Tools fixed-fleet optimization across all surviving (+ explicit reserve) trucks.
    dm = base_dm if base_dm is not None else build_distance_matrix(instance)
    fleet_specs: list[VehicleSpec] = [
        (r.vehicle_id, dm.node_id_to_index[r.depot_id]) for r in surviving_routes
    ]

    if chosen_reserve_depot is not None:
        existing_ids = {r.vehicle_id for r in original_plan.routes}
        reserve_id = _next_reserve_vehicle_id(chosen_reserve_depot, existing_ids)
        fleet_specs.append((reserve_id, dm.node_id_to_index[chosen_reserve_depot]))

    revised_candidate, status_kind, warnings = solve_fixed_fleet_ortools(
        instance=instance,
        dm=dm,
        fleet_specs=fleet_specs,
        algorithm_label="scenario_ortools_fixed_fleet",
        time_limit_seconds=time_limit_seconds,
    )

    if revised_candidate is None:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        message = (
            f"Aggregate capacity ({remaining_capacity}) is sufficient for total demand ({total_demand}), "
            f"but the solver reached its {time_limit_seconds:.1f}s time limit without finding a feasible reassignment. "
            "This does not prove infeasibility — retry with a higher time limit or enable a reserve truck."
            if status_kind == "solver_timeout"
            else f"Aggregate capacity ({remaining_capacity}) covers total demand ({total_demand}), "
            "but no valid packing of all mandatory deliveries was found within the remaining fixed fleet. "
            "Try enabling a reserve truck."
        )
        return ScenarioResult(
            scenario_type="vehicle_unavailable",
            scenario_status=status_kind,  # type: ignore[arg-type]
            original_plan=original_plan,
            revised_plan=None,
            revised_instance=None,
            affected_customers=affected_customers,
            unavailable_vehicle_id=unavailable_vehicle_id,
            reserve_truck_depot_id=chosen_reserve_depot,
            total_demand=total_demand,
            remaining_fleet_capacity=remaining_capacity,
            capacity_shortfall=0,
            min_additional_capacity_required=0,
            delivery_coverage=f"0 / {total_customers} revised (original plan preserved)",
            validation_results=None,
            execution_time_ms=round(elapsed_ms, 3),
            message=message,
            warnings=warnings,
        )

    validation = validate_solution(instance, revised_candidate, dm=dm)
    if not validation.is_valid:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return ScenarioResult(
            scenario_type="vehicle_unavailable",
            scenario_status="no_feasible_solution_found",
            original_plan=original_plan,
            revised_plan=None,
            revised_instance=None,
            affected_customers=affected_customers,
            unavailable_vehicle_id=unavailable_vehicle_id,
            reserve_truck_depot_id=chosen_reserve_depot,
            total_demand=total_demand,
            remaining_fleet_capacity=remaining_capacity,
            capacity_shortfall=0,
            min_additional_capacity_required=0,
            delivery_coverage=f"0 / {total_customers} revised (original plan preserved)",
            validation_results=validation,
            execution_time_ms=round(elapsed_ms, 3),
            message="Revised plan failed independent validation; original plan preserved.",
            warnings=[*warnings, *validation.errors],
        )

    reassigned, changed_vehicles = _compute_route_diffs(original_plan, revised_candidate)
    basis_matched = _cost_basis_compatible(
        instance.distance_mode, original_plan.routing_source, dm.routing_source
    )
    if basis_matched:
        add_raw: int | None = revised_candidate.total_distance_raw - original_plan.total_distance_raw
        add_display: float | None = (
            float(add_raw)
            if instance.distance_mode == "benchmark"
            else round(add_raw / 1000.0, 6)
        )
    else:
        add_raw = None
        add_display = None
        warnings.append(
            "Cost basis mismatch: original plan used a different distance source "
            f"('{original_plan.routing_source}') than the revised plan ('{dm.routing_source}'). "
            "Savings/delta comparisons are disabled."
        )
    truck_change = revised_candidate.total_trucks - original_plan.total_trucks
    util_change = round(
        revised_candidate.fleet_utilization_percentage
        - original_plan.fleet_utilization_percentage,
        4,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    reserve_note = (
        f" with 1 reserve truck at depot {chosen_reserve_depot}"
        if chosen_reserve_depot is not None
        else " using only surviving trucks"
    )
    return ScenarioResult(
        scenario_type="vehicle_unavailable",
        scenario_status="feasible",
        original_plan=original_plan,
        revised_plan=revised_candidate,
        revised_instance=instance,
        affected_customers=affected_customers,
        reassigned_customers=reassigned,
        changed_vehicle_ids=changed_vehicles,
        unavailable_vehicle_id=unavailable_vehicle_id,
        reserve_truck_depot_id=chosen_reserve_depot,
        additional_distance=add_display,
        additional_distance_raw=add_raw,
        truck_count_change=truck_change,
        utilization_change=util_change,
        total_demand=total_demand,
        remaining_fleet_capacity=remaining_capacity,
        capacity_shortfall=0,
        min_additional_capacity_required=0,
        delivery_coverage=f"{total_customers} / {total_customers} deliveries",
        validation_results=validation,
        execution_time_ms=round(elapsed_ms, 3),
        message=(
            f"Pre-dispatch replan succeeded after removing {unavailable_vehicle_id}{reserve_note}. "
            f"{len(reassigned)} customer(s) reassigned across {len(changed_vehicles)} changed route(s)."
        ),
        warnings=warnings,
        routing_source=dm.routing_source,
        original_routing_source=original_plan.routing_source,
        source_label=format_source_label(
            instance.distance_mode,
            dm.routing_source,
            dm.routing_source == "haversine_fallback",
        ),
        matrix_id=dm.matrix_id,
        cost_basis_matched=basis_matched,
    )


def run_new_delivery_scenario(
    *,
    instance: RoutingInstance,
    original_plan: CandidateSolution,
    new_customer: Customer,
    add_reserve_truck: bool = False,
    reserve_depot_id: str | None = None,
    time_limit_seconds: float = 5.0,
    allow_straight_line_fallback: bool = False,
) -> ScenarioResult:
    """Evaluate inserting a new pre-dispatch delivery request into the active fleet."""
    start_time = time.perf_counter()
    base_dm = (
        _resolve_scenario_dm(
            instance, allow_straight_line_fallback=allow_straight_line_fallback
        )
        if instance.distance_mode == "road_network"
        else None
    )
    _validate_base_instance_and_plan(instance, original_plan, dm=base_dm)
    chosen_reserve_depot = _validate_reserve_depot(instance, add_reserve_truck, reserve_depot_id)

    existing_ids = {d.id for d in instance.depots} | {c.id for c in instance.customers}
    if new_customer.id in existing_ids:
        raise DatasetValidationError(
            f"Duplicate customer ID '{new_customer.id}': already exists in the current dataset."
        )
    if new_customer.demand > instance.vehicle_capacity:
        raise DatasetValidationError(
            f"New customer '{new_customer.id}' demand ({new_customer.demand}) exceeds "
            f"vehicle capacity ({instance.vehicle_capacity})."
        )

    revised_instance = RoutingInstance(
        name=instance.name,
        depots=list(instance.depots),
        customers=[*instance.customers, new_customer],
        vehicle_capacity=instance.vehicle_capacity,
        distance_mode=instance.distance_mode,
    )
    total_demand = sum(c.demand for c in revised_instance.customers)
    remaining_capacity = (len(original_plan.routes) + int(chosen_reserve_depot is not None)) * revised_instance.vehicle_capacity
    shortfall = max(0, total_demand - remaining_capacity)
    total_customers = len(revised_instance.customers)

    if shortfall > 0:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        suggestion = (
            "Activate a reserve truck at a depot to accommodate the new order."
            if not add_reserve_truck
            else f"One reserve truck is still short by {shortfall} units."
        )
        return ScenarioResult(
            scenario_type="new_delivery",
            scenario_status="insufficient_capacity",
            original_plan=original_plan,
            revised_plan=None,
            revised_instance=revised_instance,
            affected_customers=[new_customer.id],
            new_customer_id=new_customer.id,
            reserve_truck_depot_id=chosen_reserve_depot,
            total_demand=total_demand,
            remaining_fleet_capacity=remaining_capacity,
            capacity_shortfall=shortfall,
            min_additional_capacity_required=shortfall,
            delivery_coverage=f"0 / {total_customers} revised (original plan preserved)",
            validation_results=None,
            execution_time_ms=round(elapsed_ms, 3),
            message=(
                f"Adding customer {new_customer.id} (demand {new_customer.demand}) raises total "
                f"demand to {total_demand}, exceeding current fleet capacity ({remaining_capacity}) "
                f"by {shortfall} units. {suggestion}"
            ),
        )

    dm = _resolve_scenario_dm(
        revised_instance, allow_straight_line_fallback=allow_straight_line_fallback
    )
    demands = compute_node_demands(revised_instance, dm)
    new_cust_idx = dm.node_id_to_index[new_customer.id]

    base_named_routes: list[NamedRoute] = [
        (
            r.vehicle_id,
            dm.node_id_to_index[r.depot_id],
            [dm.node_id_to_index[stop_id] for stop_id in r.ordered_stops[1:-1]],
        )
        for r in original_plan.routes
    ]
    fleet_specs: list[VehicleSpec] = [(vid, d_idx) for vid, d_idx, _ in base_named_routes]

    if chosen_reserve_depot is not None:
        existing_vids = {r.vehicle_id for r in original_plan.routes}
        reserve_id = _next_reserve_vehicle_id(chosen_reserve_depot, existing_vids)
        reserve_depot_idx = dm.node_id_to_index[chosen_reserve_depot]
        fleet_specs.append((reserve_id, reserve_depot_idx))
        base_named_routes.append((reserve_id, reserve_depot_idx, []))

    # Step 1: check every feasible minimum-additional-distance insertion position
    inserted_routes = try_min_cost_insertion(
        base_routes=base_named_routes,
        new_cust_idx=new_cust_idx,
        demands=demands,
        capacity=revised_instance.vehicle_capacity,
        dm=dm,
        allow_empty_routes=True,
    )

    candidates: list[tuple[CandidateSolution, Sequence[str]]] = []
    warnings: list[str] = []
    warm_start: list[NamedRoute] | None = None

    if inserted_routes is not None:
        improved_routes = improve_fixed_fleet_routes(
            inserted_routes,
            demands,
            revised_instance.vehicle_capacity,
            dm,
            max_iterations=30,
            time_limit_seconds=min(1.5, max(0.2, time_limit_seconds * 0.3)),
        )
        warm_start = improved_routes
        ls_candidate = build_named_candidate_solution(
            algorithm="scenario_insertion_local_search",
            named_routes=improved_routes,
            instance=revised_instance,
            dm=dm,
        )
        candidates.append((ls_candidate, []))
    else:
        warnings.append(
            f"Customer {new_customer.id} (demand {new_customer.demand}) could not fit into any "
            "single existing route without repacking; attempting full fixed-fleet OR-Tools search."
        )

    # Step 2: run bounded OR-Tools fixed-fleet optimization for potential repacking / distance savings
    ortools_budget = max(0.0, time_limit_seconds)
    ortools_candidate, status_kind, solver_warnings = solve_fixed_fleet_ortools(
        instance=revised_instance,
        dm=dm,
        fleet_specs=fleet_specs,
        algorithm_label="scenario_ortools_fixed_fleet",
        warm_start_routes=warm_start,
        time_limit_seconds=ortools_budget,
    )
    warnings.extend(solver_warnings)
    if ortools_candidate is not None:
        candidates.append((ortools_candidate, []))

    # Validate every candidate independently and choose lowest exact distance, then fewest trucks
    valid_candidates: list[tuple[CandidateSolution, object]] = []
    for cand, _ in candidates:
        val = validate_solution(revised_instance, cand, dm=dm)
        if val.is_valid:
            valid_candidates.append((cand, val))

    if not valid_candidates:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        final_status = (
            "solver_timeout"
            if status_kind == "solver_timeout"
            else "no_feasible_solution_found"
        )
        message = (
            f"No feasible route packing was found within the {time_limit_seconds:.1f}s time limit "
            f"for new customer {new_customer.id}. This does not prove infeasibility — retry with "
            "a longer time limit or activate a reserve truck."
            if final_status == "solver_timeout"
            else f"No existing route has room for customer {new_customer.id} (demand {new_customer.demand}) "
            "even after checking repacking. Activate a reserve truck to serve the new order."
        )
        return ScenarioResult(
            scenario_type="new_delivery",
            scenario_status=final_status,  # type: ignore[arg-type]
            original_plan=original_plan,
            revised_plan=None,
            revised_instance=revised_instance,
            affected_customers=[new_customer.id],
            new_customer_id=new_customer.id,
            reserve_truck_depot_id=chosen_reserve_depot,
            total_demand=total_demand,
            remaining_fleet_capacity=remaining_capacity,
            capacity_shortfall=0,
            min_additional_capacity_required=0,
            delivery_coverage=f"0 / {total_customers} revised (original plan preserved)",
            validation_results=None,
            execution_time_ms=round(elapsed_ms, 3),
            message=message,
            warnings=warnings,
        )

    best_plan, best_validation = min(
        valid_candidates,
        key=lambda item: (item[0].total_distance_raw, item[0].total_trucks),
    )

    reassigned, changed_vehicles = _compute_route_diffs(original_plan, best_plan)
    basis_matched = _cost_basis_compatible(
        revised_instance.distance_mode, original_plan.routing_source, dm.routing_source
    )
    if basis_matched:
        add_raw = best_plan.total_distance_raw - original_plan.total_distance_raw
        add_display = (
            float(add_raw)
            if revised_instance.distance_mode == "benchmark"
            else round(add_raw / 1000.0, 6)
        )
        delta_msg = (
            f"additional distance: {raw_to_display_distance(add_raw, revised_instance.distance_mode) if add_raw >= 0 else add_display} "
            f"{best_plan.distance_unit}"
        )
    else:
        add_raw = None
        add_display = None
        delta_msg = "savings comparison disabled due to mixed road vs straight-line cost basis"
        warnings.append(
            "Cost basis mismatch: original plan used "
            f"'{original_plan.routing_source}' while revised plan used '{dm.routing_source}'. "
            "Savings/delta comparisons are disabled."
        )
    truck_change = best_plan.total_trucks - original_plan.total_trucks
    util_change = round(
        best_plan.fleet_utilization_percentage - original_plan.fleet_utilization_percentage,
        4,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    # Locate which truck took the new customer for clear manager messaging
    assigned_vehicle = next(
        (r.vehicle_id for r in best_plan.routes if new_customer.id in r.ordered_stops),
        "unknown",
    )

    return ScenarioResult(
        scenario_type="new_delivery",
        scenario_status="feasible",
        original_plan=original_plan,
        revised_plan=best_plan,
        revised_instance=revised_instance,
        affected_customers=[new_customer.id],
        reassigned_customers=reassigned,
        changed_vehicle_ids=changed_vehicles,
        new_customer_id=new_customer.id,
        reserve_truck_depot_id=chosen_reserve_depot,
        additional_distance=add_display,
        additional_distance_raw=add_raw,
        truck_count_change=truck_change,
        utilization_change=util_change,
        total_demand=total_demand,
        remaining_fleet_capacity=remaining_capacity,
        capacity_shortfall=0,
        min_additional_capacity_required=0,
        delivery_coverage=f"{total_customers} / {total_customers} deliveries",
        validation_results=best_validation,  # type: ignore[arg-type]
        execution_time_ms=round(elapsed_ms, 3),
        message=(
            f"Customer {new_customer.id} (demand {new_customer.demand}) assigned to truck {assigned_vehicle} "
            f"({delta_msg})."
        ),
        warnings=warnings,
        routing_source=dm.routing_source,
        original_routing_source=original_plan.routing_source,
        source_label=format_source_label(
            revised_instance.distance_mode,
            dm.routing_source,
            dm.routing_source == "haversine_fallback",
        ),
        matrix_id=dm.matrix_id,
        cost_basis_matched=basis_matched,
    )
