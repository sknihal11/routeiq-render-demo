"""Hybrid multi-depot CVRP optimizer combining baseline, local search, and OR-Tools GLS."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.models import (
    CandidateSolution,
    CandidateSummary,
    OptimizationResult,
    RoutingInstance,
    ValidationResult,
)
from app.services.baseline_solver import run_baseline_solver
from app.services.data_validator import validate_routing_instance
from app.services.distance_matrix import DistanceMatrix, build_distance_matrix
from app.services.local_search import extract_raw_routes_from_solution, run_local_search
from app.services.metrics_service import (
    build_candidate_solution,
    compute_metrics,
    compute_node_demands,
    display_distance_unit,
    format_source_label,
)
from app.services.solution_validator import validate_solution

ORTOOLS_STATUS_MAP: dict[int, str] = {
    0: "ROUTING_NOT_SOLVED",
    1: "ROUTING_SUCCESS",
    2: "ROUTING_PARTIAL_SUCCESS_LOCAL_OPTIMUM_NOT_REACHED",
    3: "ROUTING_FAIL",
    4: "ROUTING_FAIL_TIMEOUT",
    5: "ROUTING_INVALID",
    6: "ROUTING_INFEASIBLE",
}

ALGORITHM_DISPLAY_NAMES: dict[str, str] = {
    "baseline": "Greedy Nearest Depot + Nearest Neighbour",
    "local_search": "Local Search (2-opt & Customer Relocation)",
    "ortools_gls": "Google OR-Tools Guided Local Search",
}

ALGORITHM_STAGE_ORDER: dict[str, int] = {
    "baseline": 1,
    "local_search": 2,
    "ortools_gls": 3,
}


def _compute_signed_improvement_pct(
    baseline_raw: int | None,
    candidate_raw: int | None,
) -> float | None:
    """Return signed % distance reduction vs baseline (None when baseline is zero or missing)."""
    if baseline_raw is None or candidate_raw is None or baseline_raw <= 0:
        return None
    return round(((baseline_raw - candidate_raw) / baseline_raw) * 100.0, 4)


def _build_candidate_summary(
    *,
    algorithm: str,
    distance_unit: str,
    baseline_raw: int | None,
    candidate: CandidateSolution | None,
    validation: ValidationResult | None,
    execution_time_ms: float | None,
    warm_started_from: str | None,
    status: str,
    is_selected: bool,
    stage_order: int,
) -> dict[str, object]:
    """Create a schema-validated CandidateSummary dict for API backward compatibility."""
    display_name = ALGORITHM_DISPLAY_NAMES.get(algorithm, algorithm)
    summary = CandidateSummary(
        algorithm=algorithm,
        display_name=display_name,
        stage_order=stage_order,
        execution_mode="sequential",
        warm_started_from=warm_started_from,
        total_distance=candidate.total_distance if candidate is not None else None,
        total_distance_raw=candidate.total_distance_raw if candidate is not None else None,
        total_trucks=candidate.total_trucks if candidate is not None else None,
        fleet_utilization_percentage=(
            candidate.fleet_utilization_percentage if candidate is not None else None
        ),
        distance_unit=distance_unit,
        execution_time_ms=round(execution_time_ms, 3) if execution_time_ms is not None else None,
        distance_improvement_pct=(
            _compute_signed_improvement_pct(baseline_raw, candidate.total_distance_raw)
            if candidate is not None
            else None
        ),
        is_valid=validation.is_valid if validation is not None else False,
        violation_count=validation.violation_count if validation is not None else None,
        status=status,
        is_selected=is_selected,
    )
    return summary.model_dump()


def _compute_vehicle_depot_plan(
    dm: DistanceMatrix,
    baseline: CandidateSolution,
    warm_start: CandidateSolution,
) -> list[int]:
    """Allocate enough vehicle slots per depot for warm-start routes plus spare slots.

    This slot count is strictly a solver search heuristic, never a hard fleet restriction.
    """
    sorted_depots = sorted(dm.depot_indices, key=lambda idx: dm.index_to_node_id[idx])
    # Each active vehicle serves at least one unique customer. N slots at
    # each depot cover every feasible homogeneous benchmark allocation.
    if dm.distance_mode == "benchmark":
        return [home for home in sorted_depots for _ in dm.customer_indices]
    num_depots = len(sorted_depots)
    num_customers = len(dm.customer_indices)

    baseline_counts = Counter(
        dm.node_id_to_index[route.depot_id] for route in baseline.routes
    )
    warm_counts = Counter(
        dm.node_id_to_index[route.depot_id] for route in warm_start.routes
    )

    spare_per_depot = max(2, math.ceil(baseline.total_trucks / max(1, num_depots)))
    vehicle_depots: list[int] = []

    for depot_idx in sorted_depots:
        required_slots = max(baseline_counts[depot_idx], warm_counts[depot_idx])
        target_slots = min(num_customers, max(required_slots + spare_per_depot, 1))
        vehicle_depots.extend([depot_idx] * target_slots)

    return vehicle_depots


def _build_initial_ortools_routes(
    warm_start: CandidateSolution,
    vehicle_depots: Sequence[int],
    dm: DistanceMatrix,
    manager: pywrapcp.RoutingIndexManager,
) -> list[list[int]] | None:
    """Map warm-start routes onto OR-Tools vehicle indices for ReadAssignmentFromRoutes."""
    available_by_depot: dict[int, list[int]] = {}
    for vehicle_idx, depot_idx in enumerate(vehicle_depots):
        available_by_depot.setdefault(depot_idx, []).append(vehicle_idx)

    routes_for_solver: list[list[int]] = [[] for _ in range(len(vehicle_depots))]
    for depot_idx, customer_indices in extract_raw_routes_from_solution(warm_start, dm):
        pool = available_by_depot.get(depot_idx, [])
        if not pool:
            return None
        vehicle_idx = pool.pop(0)
        routes_for_solver[vehicle_idx] = [manager.NodeToIndex(c) for c in customer_indices]

    return routes_for_solver


def _extract_ortools_solution(
    assignment: pywrapcp.Assignment,
    routing: pywrapcp.RoutingModel,
    manager: pywrapcp.RoutingIndexManager,
    vehicle_depots: Sequence[int],
    instance: RoutingInstance,
    dm: DistanceMatrix,
) -> CandidateSolution:
    """Extract active routes from an OR-Tools assignment into a CandidateSolution."""
    depot_set = set(dm.depot_indices)
    raw_routes: list[tuple[int, list[int]]] = []

    for vehicle_idx, depot_idx in enumerate(vehicle_depots):
        index = routing.Start(vehicle_idx)
        stops: list[int] = []

        while not routing.IsEnd(index):
            node_idx = manager.IndexToNode(index)
            if node_idx not in depot_set:
                stops.append(node_idx)
            index = assignment.Value(routing.NextVar(index))

        if stops:
            raw_routes.append((depot_idx, stops))

    return build_candidate_solution(
        algorithm="ortools_gls",
        raw_routes=raw_routes,
        instance=instance,
        dm=dm,
    )


def run_ortools_solver(
    instance: RoutingInstance,
    dm: DistanceMatrix,
    baseline: CandidateSolution,
    warm_start: CandidateSolution,
    *,
    time_limit_seconds: float = 5.0,
) -> tuple[CandidateSolution | None, str, list[str]]:
    """Solve the joint multi-depot CVRP model with OR-Tools Guided Local Search."""
    warnings: list[str] = []

    if time_limit_seconds <= 0:
        warnings.append(
            f"OR-Tools time limit ({time_limit_seconds}s) is non-positive; skipped solver search."
        )
        return None, "ROUTING_FAIL_TIMEOUT", warnings

    demands = compute_node_demands(instance, dm)
    vehicle_depots = _compute_vehicle_depot_plan(dm, baseline, warm_start)
    num_vehicles = len(vehicle_depots)

    manager = pywrapcp.RoutingIndexManager(
        dm.size,
        num_vehicles,
        list(vehicle_depots),
        list(vehicle_depots),
    )
    routing = pywrapcp.RoutingModel(manager)

    matrix = dm.matrix

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def demand_callback(from_index: int) -> int:
        return demands[manager.IndexToNode(from_index)]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # Zero slack
        [instance.vehicle_capacity] * num_vehicles,
        True,  # Start cumul at zero
        "Capacity",
    )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.FromMilliseconds(max(1, int(time_limit_seconds * 1000)))
    search_parameters.log_search = False

    # Close model before attempting ReadAssignmentFromRoutes.
    routing.CloseModelWithParameters(search_parameters)

    initial_routes = _build_initial_ortools_routes(warm_start, vehicle_depots, dm, manager)
    initial_assignment: pywrapcp.Assignment | None = None
    if initial_routes is not None:
        initial_assignment = routing.ReadAssignmentFromRoutes(initial_routes, True)
        if initial_assignment is None:
            warnings.append(
                "OR-Tools could not initialize from local-search routes; "
                "falling back to parallel cheapest insertion."
            )
    else:
        warnings.append(
            "Warm-start routes did not fit depot vehicle slots; "
            "falling back to parallel cheapest insertion."
        )

    solution: pywrapcp.Assignment | None = None
    if initial_assignment is not None:
        deadline = time.perf_counter() + time_limit_seconds
        solution = routing.SolveFromAssignmentWithParameters(
            initial_assignment, search_parameters
        )
        if solution is None:
            status_before = ORTOOLS_STATUS_MAP.get(routing.status(), f"STATUS_{routing.status()}")
            remaining = deadline - time.perf_counter()
            if status_before == "ROUTING_FAIL_TIMEOUT" or remaining <= 0:
                warnings.append(
                    "OR-Tools timed out during guided local search from warm start."
                )
            else:
                warnings.append(
                    f"OR-Tools warm-start search returned no solution ({status_before}); "
                    "retrying with parallel cheapest insertion."
                )
                search_parameters.time_limit.FromMilliseconds(max(1, int(remaining * 1000)))
                solution = routing.SolveWithParameters(search_parameters)
    else:
        solution = routing.SolveWithParameters(search_parameters)

    status_code = routing.status()
    status_label = ORTOOLS_STATUS_MAP.get(status_code, f"STATUS_{status_code}")

    if solution is None:
        if status_label == "ROUTING_FAIL_TIMEOUT":
            warnings.append(
                f"OR-Tools reached its {time_limit_seconds:.3f}s time limit without returning a solution; "
                "retaining best verified fallback."
            )
        else:
            warnings.append(
                f"OR-Tools did not produce a feasible solution (status: {status_label}); "
                "retaining best verified fallback."
            )
        return None, status_label, warnings

    candidate = _extract_ortools_solution(
        solution, routing, manager, vehicle_depots, instance, dm
    )
    return candidate, status_label, warnings


def select_best_candidate(
    instance: RoutingInstance,
    candidates: Sequence[CandidateSolution],
    *,
    baseline_fallback: CandidateSolution,
    dm: DistanceMatrix | None = None,
    prevalidated: dict[int, ValidationResult] | None = None,
    stage_timings_ms: dict[int, float] | None = None,
    warm_starts: dict[int, str | None] | None = None,
    stage_statuses: dict[int, str] | None = None,
) -> tuple[CandidateSolution, ValidationResult, list[dict[str, object]], list[str]]:
    """Validate every candidate independently and choose the best feasible solution.

    Selection rule:
    1. Lowest exact total_distance_raw.
    2. Fewest active trucks when distances tie.
    Always falls back to the verified baseline if all other candidates fail validation.
    """
    warnings: list[str] = []
    evaluated: list[tuple[CandidateSolution, ValidationResult]] = []
    valid_entries: list[tuple[CandidateSolution, ValidationResult]] = []

    # The baseline remains eligible even if the caller only supplies alternatives.
    if not any(candidate is baseline_fallback for candidate in candidates):
        candidates = [baseline_fallback, *candidates]

    for candidate in candidates:
        # Only reuse checks for this exact object within the current solve.
        validation = (
            prevalidated[id(candidate)]
            if prevalidated and id(candidate) in prevalidated
            else validate_solution(instance, candidate, dm=dm)
        )
        evaluated.append((candidate, validation))
        if validation.is_valid:
            valid_entries.append((candidate, validation))
        else:
            warnings.append(
                f"Rejected invalid candidate '{candidate.algorithm}' with "
                f"{validation.violation_count} violation(s): {'; '.join(validation.errors[:3])}"
            )

    if not valid_entries:
        raise RuntimeError("No valid routing solution found, including the baseline fallback.")

    best_candidate, best_validation = min(
        valid_entries,
        key=lambda item: (item[0].total_distance_raw, item[0].total_trucks),
    )

    distance_unit = display_distance_unit(instance.distance_mode)
    baseline_raw = baseline_fallback.total_distance_raw
    summaries: list[dict[str, object]] = []
    for idx, (candidate, validation) in enumerate(evaluated, start=1):
        cand_id = id(candidate)
        default_status = "VALID" if validation.is_valid else "INVALID"
        summaries.append(
            _build_candidate_summary(
                algorithm=candidate.algorithm,
                distance_unit=distance_unit,
                baseline_raw=baseline_raw,
                candidate=candidate,
                validation=validation,
                execution_time_ms=stage_timings_ms.get(cand_id) if stage_timings_ms else None,
                warm_started_from=warm_starts.get(cand_id) if warm_starts else None,
                status=stage_statuses.get(cand_id, default_status) if stage_statuses else default_status,
                is_selected=candidate is best_candidate,
                stage_order=ALGORITHM_STAGE_ORDER.get(candidate.algorithm, idx),
            )
        )

    return best_candidate, best_validation, summaries, warnings


def solve_instance(
    instance: RoutingInstance,
    *,
    time_limit_seconds: float = 5.0,
    local_search_time_limit_seconds: float = 2.0,
    local_search_max_iterations: int = 50,
    dm: DistanceMatrix | None = None,
) -> OptimizationResult:
    """Run baseline, local search, and OR-Tools GLS; validate and return best feasible result."""
    start_time = time.perf_counter()
    validated_instance = validate_routing_instance(instance)
    resolved_dm = dm if dm is not None else build_distance_matrix(validated_instance)

    # 1. Deterministic nearest-depot + nearest-neighbour baseline
    t0 = time.perf_counter()
    baseline = run_baseline_solver(validated_instance, resolved_dm)
    baseline_time_ms = (time.perf_counter() - t0) * 1000.0
    baseline_validation = validate_solution(validated_instance, baseline, dm=resolved_dm)
    if not baseline_validation.is_valid:
        raise RuntimeError(
            "Baseline solver generated an invalid solution: "
            + "; ".join(baseline_validation.errors)
        )

    # 2. Local search improvement (2-opt, cross-depot relocation, route consolidation, depot swap)
    t0 = time.perf_counter()
    local_error = None
    try:
        local_search_candidate = run_local_search(
            validated_instance,
            resolved_dm,
            baseline,
            max_iterations=local_search_max_iterations,
            time_limit_seconds=local_search_time_limit_seconds,
        )
    except (RuntimeError, ValueError, OverflowError) as exc:
        local_search_candidate = None
        local_error = f"Local search failed ({type(exc).__name__}). Using the verified baseline as the seed."
    local_search_time_ms = (time.perf_counter() - t0) * 1000.0

    # Choose valid warm-start for OR-Tools (prefer local search when valid and not worse than baseline)
    ls_validation = (validate_solution(validated_instance, local_search_candidate, dm=resolved_dm)
                     if local_search_candidate is not None else None)
    warm_start = (
        local_search_candidate
        if local_search_candidate is not None and ls_validation is not None and ls_validation.is_valid
        and (
            local_search_candidate.total_distance_raw,
            local_search_candidate.total_trucks,
        )
        <= (baseline.total_distance_raw, baseline.total_trucks)
        else baseline
    )

    # 3. Joint multi-depot OR-Tools GLS optimization
    t0 = time.perf_counter()
    try:
        ortools_candidate, solver_status, warnings = run_ortools_solver(
            validated_instance,
            resolved_dm,
            baseline,
            warm_start,
            time_limit_seconds=time_limit_seconds,
        )
    except (RuntimeError, ValueError, OverflowError) as exc:
        ortools_candidate, solver_status = None, "ROUTING_FAIL"
        warnings = [f"OR-Tools search failed ({type(exc).__name__}). Using verified alternatives."]
    ortools_time_ms = (time.perf_counter() - t0) * 1000.0
    used_parallel_fallback = any(
        "parallel cheapest insertion" in warning.lower() for warning in warnings
    )
    ortools_warm_source = (
        None
        if (ortools_candidate is None or used_parallel_fallback)
        else warm_start.algorithm
    )

    candidates = [baseline]
    stage_timings_ms = {id(baseline): baseline_time_ms}
    warm_starts: dict[int, str | None] = {id(baseline): None}
    stage_statuses = {id(baseline): "VALID"}
    prevalidated = {id(baseline): baseline_validation}
    if local_search_candidate is not None and ls_validation is not None:
        candidates.append(local_search_candidate)
        key = id(local_search_candidate)
        stage_timings_ms[key] = local_search_time_ms
        warm_starts[key] = baseline.algorithm
        stage_statuses[key] = "VALID" if ls_validation.is_valid else "INVALID"
        prevalidated[key] = ls_validation

    if ortools_candidate is not None:
        candidates.append(ortools_candidate)
        stage_timings_ms[id(ortools_candidate)] = ortools_time_ms
        warm_starts[id(ortools_candidate)] = ortools_warm_source
        stage_statuses[id(ortools_candidate)] = solver_status

    selected, selected_validation, summaries, selection_warnings = select_best_candidate(
        validated_instance,
        candidates,
        baseline_fallback=baseline,
        dm=resolved_dm,
        prevalidated=prevalidated,
        stage_timings_ms=stage_timings_ms,
        warm_starts=warm_starts,
        stage_statuses=stage_statuses,
    )

    if local_error:
        warnings.append(local_error)
        summaries.insert(1, _build_candidate_summary(
            algorithm="local_search", distance_unit=display_distance_unit(validated_instance.distance_mode),
            baseline_raw=baseline.total_distance_raw, candidate=None, validation=None,
            execution_time_ms=local_search_time_ms, warm_started_from=baseline.algorithm,
            status="SEARCH_FAILED", is_selected=False, stage_order=ALGORITHM_STAGE_ORDER["local_search"],
        ))

    if ortools_candidate is None:
        summaries.append(
            _build_candidate_summary(
                algorithm="ortools_gls",
                distance_unit=display_distance_unit(validated_instance.distance_mode),
                baseline_raw=baseline.total_distance_raw,
                candidate=None,
                validation=None,
                execution_time_ms=ortools_time_ms,
                warm_started_from=ortools_warm_source,
                status=solver_status,
                is_selected=False,
                stage_order=ALGORITHM_STAGE_ORDER["ortools_gls"],
            )
        )

    all_warnings = [*resolved_dm.routing_warnings, *warnings, *selection_warnings]

    # Note: never claim guaranteed global optimality.
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    metrics = compute_metrics(
        baseline=baseline,
        selected=selected,
        validation=selected_validation,
        execution_time_ms=elapsed_ms,
        distance_mode=validated_instance.distance_mode,
    )

    return OptimizationResult(
        instance_name=validated_instance.name,
        distance_mode=validated_instance.distance_mode,
        distance_unit=display_distance_unit(validated_instance.distance_mode),
        baseline=baseline,
        optimized=selected,
        metrics=metrics,
        validation=selected_validation,
        selected_algorithm=selected.algorithm,
        execution_time_ms=round(elapsed_ms, 3),
        solver_status=solver_status,
        warnings=all_warnings,
        candidate_summaries=summaries,
        routing_source=resolved_dm.routing_source,
        source_label=format_source_label(
            validated_instance.distance_mode,
            resolved_dm.routing_source,
            resolved_dm.routing_source == "haversine_fallback",
        ),
        matrix_id=resolved_dm.matrix_id,
        routing_fallback_used=resolved_dm.routing_source == "haversine_fallback",
    )
