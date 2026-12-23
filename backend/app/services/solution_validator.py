"""Independent routing solution validator for RouteIQ.

Validates any CandidateSolution or list of Routes directly against the original
RoutingInstance without relying on solver internals or cached calculations.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from app.models import CandidateSolution, Route, RoutingInstance, ValidationResult
from app.services.distance_matrix import DistanceMatrix, compute_pair_distance
from app.services.metrics_service import raw_to_display_distance

DISTANCE_TOLERANCE = 1e-5
UTILIZATION_TOLERANCE = 0.000051


def validate_routes(
    instance: RoutingInstance,
    routes: Sequence[Route],
    *,
    dm: DistanceMatrix | None = None,
) -> ValidationResult:
    """Independently verify routes against every problem constraint."""
    if instance.distance_mode == "road_network" and dm is None:
        raise ValueError(
            "A resolved road_network DistanceMatrix is required to validate road_network routes."
        )
    coords = {n.id: (n.x, n.y) for n in (*instance.depots, *instance.customers)}
    depot_ids = {depot.id for depot in instance.depots}
    customer_demands = {customer.id: customer.demand for customer in instance.customers}
    expected_total_demand = sum(customer_demands.values())
    capacity = instance.vehicle_capacity

    errors: list[str] = []
    unknown_customers: list[str] = []
    overloaded_vehicles: list[str] = []
    invalid_depot_returns: list[str] = []
    invalid_intermediate_depots: list[str] = []
    load_mismatches: list[str] = []
    distance_mismatches: list[str] = []
    duplicate_vehicle_ids: list[str] = []

    seen_vehicle_ids: Counter[str] = Counter()
    visit_counts: Counter[str] = Counter()
    actual_total_demand = 0

    for route in routes:
        seen_vehicle_ids[route.vehicle_id] += 1
        stops = route.ordered_stops

        if route.depot_id not in depot_ids:
            msg = f"Vehicle '{route.vehicle_id}' references unknown depot '{route.depot_id}'."
            invalid_depot_returns.append(msg)
            errors.append(msg)

        if len(stops) < 3:
            msg = (
                f"Vehicle '{route.vehicle_id}' has invalid stop sequence {stops}: "
                "must start at depot, visit at least one customer, and return to depot."
            )
            invalid_depot_returns.append(msg)
            errors.append(msg)
        else:
            if stops[0] != route.depot_id or stops[-1] != route.depot_id:
                msg = (
                    f"Vehicle '{route.vehicle_id}' must start and end at depot '{route.depot_id}', "
                    f"got start='{stops[0]}' and end='{stops[-1]}'."
                )
                invalid_depot_returns.append(msg)
                errors.append(msg)

        intermediate_stops = stops[1:-1] if len(stops) >= 2 else []
        route_load = 0

        for stop_id in intermediate_stops:
            if stop_id in depot_ids:
                msg = (
                    f"Vehicle '{route.vehicle_id}' performs invalid intermediate depot visit "
                    f"at '{stop_id}'."
                )
                invalid_intermediate_depots.append(msg)
                errors.append(msg)
                continue

            if stop_id not in customer_demands:
                unknown_customers.append(stop_id)
                errors.append(
                    f"Vehicle '{route.vehicle_id}' references unknown customer ID '{stop_id}'."
                )
                continue

            visit_counts[stop_id] += 1
            route_load += customer_demands[stop_id]

        actual_total_demand += route_load

        if route.capacity is not None and route.capacity != capacity:
            errors.append(f"Vehicle '{route.vehicle_id}' capacity differs from the instance.")
        # Load & capacity verification
        if route_load != route.total_load:
            msg = (
                f"Vehicle '{route.vehicle_id}' load mismatch: reported {route.total_load}, "
                f"recomputed {route_load}."
            )
            load_mismatches.append(msg)
            errors.append(msg)

        expected_remaining = capacity - route_load
        if route_load > capacity or route.total_load > capacity:
            msg = (
                f"Vehicle '{route.vehicle_id}' exceeds capacity ({capacity}): "
                f"actual load={route_load}, reported load={route.total_load}."
            )
            overloaded_vehicles.append(msg)
            errors.append(msg)
        elif route.remaining_capacity != expected_remaining:
            msg = (
                f"Vehicle '{route.vehicle_id}' remaining_capacity mismatch: "
                f"reported {route.remaining_capacity}, expected {expected_remaining}."
            )
            load_mismatches.append(msg)
            errors.append(msg)

        expected_util = min(100.0, (route_load / capacity) * 100.0) if capacity > 0 else 0.0
        if route_load <= capacity and abs(route.utilization_percentage - expected_util) > UTILIZATION_TOLERANCE:
            msg = (
                f"Vehicle '{route.vehicle_id}' utilization mismatch: "
                f"reported {route.utilization_percentage:.4f}%, expected {expected_util:.4f}%."
            )
            load_mismatches.append(msg)
            errors.append(msg)

        # Independent distance verification
        all_nodes_known = all(stop in coords for stop in stops)
        if len(stops) >= 2 and all_nodes_known:
            if dm is not None and instance.distance_mode == "road_network":
                expected_raw_legs = [
                    dm.get_distance(a, b) for a, b in zip(stops, stops[1:])
                ]
            else:
                expected_raw_legs = [
                    compute_pair_distance(*coords[a], *coords[b], instance.distance_mode)
                    for a, b in zip(stops, stops[1:])
                ]
            expected_legs = [
                raw_to_display_distance(leg, instance.distance_mode) for leg in expected_raw_legs
            ]
            expected_total = raw_to_display_distance(sum(expected_raw_legs), instance.distance_mode)

            if not math.isclose(route.total_distance, expected_total, rel_tol=0, abs_tol=DISTANCE_TOLERANCE):
                msg = (
                    f"Vehicle '{route.vehicle_id}' total_distance mismatch: "
                    f"reported {route.total_distance}, recomputed {expected_total}."
                )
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
                for leg_idx, (reported_leg, expected_leg) in enumerate(
                    zip(route.leg_distances, expected_legs)
                ):
                    if not math.isclose(reported_leg, expected_leg, rel_tol=0, abs_tol=DISTANCE_TOLERANCE):
                        msg = (
                            f"Vehicle '{route.vehicle_id}' leg {leg_idx} distance mismatch: "
                            f"reported {reported_leg}, expected {expected_leg}."
                        )
                        distance_mismatches.append(msg)
                        errors.append(msg)

    # Duplicate vehicle IDs
    for vehicle_id, count in sorted(seen_vehicle_ids.items()):
        if count > 1:
            duplicate_vehicle_ids.append(vehicle_id)
            errors.append(f"Duplicate vehicle ID '{vehicle_id}' appears {count} times.")

    # Missing / duplicate customer deliveries
    missing_customers = sorted(cid for cid in customer_demands if visit_counts[cid] == 0)
    duplicate_customers = sorted(cid for cid, count in visit_counts.items() if count > 1)

    if missing_customers:
        errors.append(f"Missing customer delivery(ies): {', '.join(missing_customers)}.")
    if duplicate_customers:
        details = ", ".join(f"{cid} (x{visit_counts[cid]})" for cid in duplicate_customers)
        errors.append(f"Duplicate customer delivery(ies): {details}.")

    if actual_total_demand != expected_total_demand:
        errors.append(
            f"Total demand served mismatch: served {actual_total_demand}, "
            f"expected {expected_total_demand}."
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        violation_count=len(errors),
        missing_customers=missing_customers,
        duplicate_customers=duplicate_customers,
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


def validate_solution(
    instance: RoutingInstance,
    candidate: CandidateSolution,
    *,
    dm: DistanceMatrix | None = None,
) -> ValidationResult:
    """Validate a CandidateSolution including aggregate totals and route integrity."""
    result = validate_routes(instance, candidate.routes, dm=dm)
    extra_errors: list[str] = []
    extra_distance_mismatches: list[str] = []

    if candidate.total_demand != result.expected_total_demand:
        extra_errors.append("Candidate total_demand mismatch with dataset.")
    capacity = len(candidate.routes) * instance.vehicle_capacity
    utilization = round(result.expected_total_demand / capacity * 100, 4) if capacity else 0.0
    if not math.isclose(candidate.fleet_utilization_percentage, utilization, abs_tol=1e-8):
        extra_errors.append("Candidate fleet_utilization_percentage mismatch.")
    expected_unit = "benchmark_units" if instance.distance_mode == "benchmark" else "km"
    if candidate.distance_unit != expected_unit:
        extra_errors.append(f"Candidate distance_unit mismatch, expected {expected_unit}.")
    assignments = {
        customer: route.depot_id
        for route in candidate.routes
        for customer in route.ordered_stops[1:-1]
    }
    if candidate.customer_depot_assignments != assignments:
        extra_errors.append("Candidate customer_depot_assignments mismatch with routes.")

    expected_total_distance = math.fsum(route.total_distance for route in candidate.routes)
    if not math.isclose(candidate.total_distance, expected_total_distance, rel_tol=0, abs_tol=DISTANCE_TOLERANCE):
        msg = (
            f"Candidate '{candidate.algorithm}' total_distance mismatch: "
            f"reported {candidate.total_distance}, sum of routes is {expected_total_distance}."
        )
        extra_distance_mismatches.append(msg)
        extra_errors.append(msg)

    expected_raw_distance = (
        round(expected_total_distance)
        if instance.distance_mode == "benchmark"
        else round(expected_total_distance * 1000.0)
    )
    if candidate.total_distance_raw != expected_raw_distance:
        msg = (
            f"Candidate '{candidate.algorithm}' total_distance_raw mismatch: "
            f"reported {candidate.total_distance_raw}, expected {expected_raw_distance}."
        )
        extra_distance_mismatches.append(msg)
        extra_errors.append(msg)

    if candidate.total_trucks != len(candidate.routes):
        extra_errors.append(
            f"Candidate '{candidate.algorithm}' total_trucks mismatch: "
            f"reported {candidate.total_trucks}, actual route count is {len(candidate.routes)}."
        )

    if not extra_errors:
        return result

    all_errors = [*result.errors, *extra_errors]
    return result.model_copy(
        update={
            "is_valid": False,
            "errors": all_errors,
            "violation_count": len(all_errors),
            "distance_mismatches": [*result.distance_mismatches, *extra_distance_mismatches],
        }
    )
