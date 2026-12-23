"""Optional VRPTW (delivery time windows) OR-Tools solver and independent validator."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.models import (
    CandidateSolution,
    OptimizationResult,
    Route,
    RoutingInstance,
    StopSchedule,
    ValidationResult,
)
from app.services.data_validator import validate_routing_instance
from app.services.distance_matrix import DistanceMatrix
from app.services.metrics_service import (
    compute_fleet_utilization,
    compute_metrics,
    compute_node_demands,
    compute_route_raw_distance,
    display_distance_unit,
    format_source_label,
    raw_to_display_distance,
)
from app.services.optimization_solver import ORTOOLS_STATUS_MAP
from app.services.solution_validator import validate_solution

DEFAULT_DISPATCH_MINUTES = 8 * 60  # 08:00
DEFAULT_HORIZON_MINUTES = 22 * 60  # 22:00
DEFAULT_PLANAR_SPEED_KMH = 40.0
MAX_WAIT_SECONDS = 12 * 3600


class TimeWindowError(RuntimeError):
    """Structured error raised for invalid or infeasible time-window routing requests."""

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


def build_time_matrix_seconds(
    dm: DistanceMatrix,
    *,
    assumed_speed_kmh: float = DEFAULT_PLANAR_SPEED_KMH,
) -> tuple[list[list[int]], str]:
    """Build exact integer travel-time matrix in seconds without touching benchmark mode."""
    if dm.distance_mode == "benchmark":
        raise TimeWindowError(
            code="TIME_WINDOWS_NOT_SUPPORTED_IN_BENCHMARK",
            status_code=400,
            message=(
                "Delivery time windows cannot be applied to official IFAC benchmark mode "
                "because benchmark grid units have no physical speed or clock assumptions."
            ),
        )
    if not math.isfinite(assumed_speed_kmh) or assumed_speed_kmh <= 0:
        raise TimeWindowError(
            code="INVALID_SPEED_ASSUMPTION",
            status_code=400,
            message="Assumed vehicle speed (km/h) must be a positive finite number.",
        )

    n = dm.size
    if dm.durations is not None:
        return (
            [[0 if i == j else round(dm.durations[i][j]) for j in range(n)] for i in range(n)],
            "OSRM road travel durations (no live traffic)",
        )

    meters_per_sec = (assumed_speed_kmh * 1000.0) / 3600.0
    return (
        [
            [0 if i == j else round(dm.matrix[i][j] / meters_per_sec) for j in range(n)]
            for i in range(n)
        ],
        f"Assumed constant speed {assumed_speed_kmh:.1f} km/h (not live traffic)",
    )


def _node_windows_seconds(
    instance: RoutingInstance,
    dm: DistanceMatrix,
    dispatch_start_sec: int,
    default_horizon_sec: int,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Return per-node (window_start_sec, window_end_sec) and service_duration_sec arrays."""
    windows: list[tuple[int, int]] = [(0, default_horizon_sec)] * dm.size
    services: list[int] = [0] * dm.size

    for depot in instance.depots:
        idx = dm.node_id_to_index[depot.id]
        open_sec = (
            depot.operating_hours_start * 60
            if depot.operating_hours_start is not None
            else dispatch_start_sec
        )
        close_sec = (
            depot.operating_hours_end * 60
            if depot.operating_hours_end is not None
            else default_horizon_sec
        )
        start_eff = max(dispatch_start_sec, open_sec)
        if start_eff > close_sec:
            raise TimeWindowError(
                code="INVALID_OPERATING_HOURS",
                status_code=400,
                message=(
                    f"Depot '{depot.id}' closes ({close_sec // 60} min) before effective "
                    f"dispatch start ({start_eff // 60} min)."
                ),
            )
        windows[idx] = (start_eff, close_sec)

    for customer in instance.customers:
        idx = dm.node_id_to_index[customer.id]
        w_start = (
            customer.delivery_window_start * 60
            if customer.delivery_window_start is not None
            else dispatch_start_sec
        )
        w_end = (
            customer.delivery_window_end * 60
            if customer.delivery_window_end is not None
            else default_horizon_sec
        )
        if w_start > w_end:
            raise TimeWindowError(
                code="INVALID_TIME_WINDOW",
                status_code=400,
                message=f"Customer '{customer.id}' window start exceeds window end.",
            )
        windows[idx] = (w_start, w_end)
        services[idx] = customer.service_duration_minutes * 60

    return windows, services


def compute_route_schedule(
    *,
    depot_idx: int,
    customer_indices: Sequence[int],
    dm: DistanceMatrix,
    time_matrix: Sequence[Sequence[int]],
    windows: Sequence[tuple[int, int]],
    services: Sequence[int],
    dispatch_start_sec: int,
) -> tuple[list[StopSchedule], int, int, int]:
    """Compute earliest feasible stop-by-stop schedule in exact seconds since midnight."""
    depot_id = dm.index_to_node_id[depot_idx]
    depot_open, depot_close = windows[depot_idx]
    depart_sec = max(dispatch_start_sec, depot_open)

    # Shift depot departure later if waiting at the very first customer can be avoided cleanly.
    if customer_indices:
        first_c = customer_indices[0]
        first_w_start, _ = windows[first_c]
        ideal_depart = first_w_start - time_matrix[depot_idx][first_c]
        if ideal_depart > depart_sec:
            depart_sec = min(ideal_depart, depot_close)

    schedules: list[StopSchedule] = [
        StopSchedule(
            stop_id=depot_id,
            role="depart_depot",
            arrival_seconds=depart_sec,
            window_start_seconds=depot_open,
            window_end_seconds=depot_close,
            waiting_seconds=0,
            service_seconds=0,
            departure_seconds=depart_sec,
        )
    ]

    clock = depart_sec
    prev_idx = depot_idx
    total_wait = 0
    total_service = 0

    for cust_idx in customer_indices:
        cust_id = dm.index_to_node_id[cust_idx]
        raw_arrival = clock + time_matrix[prev_idx][cust_idx]
        w_start, w_end = windows[cust_idx]
        wait_sec = max(0, w_start - raw_arrival)
        service_sec = services[cust_idx]
        departure = raw_arrival + wait_sec + service_sec

        total_wait += wait_sec
        total_service += service_sec
        schedules.append(
            StopSchedule(
                stop_id=cust_id,
                role="delivery",
                arrival_seconds=raw_arrival,
                window_start_seconds=w_start,
                window_end_seconds=w_end,
                waiting_seconds=wait_sec,
                service_seconds=service_sec,
                departure_seconds=departure,
            )
        )
        clock = departure
        prev_idx = cust_idx

    return_arrival = clock + time_matrix[prev_idx][depot_idx]
    schedules.append(
        StopSchedule(
            stop_id=depot_id,
            role="return_depot",
            arrival_seconds=return_arrival,
            window_start_seconds=depot_open,
            window_end_seconds=depot_close,
            waiting_seconds=0,
            service_seconds=0,
            departure_seconds=return_arrival,
        )
    )
    return schedules, return_arrival, total_wait, total_service


def validate_time_windows(
    instance: RoutingInstance,
    solution: CandidateSolution,
    dm: DistanceMatrix,
    time_matrix: Sequence[Sequence[int]],
    *,
    dispatch_start_minutes: int | None = None,
    default_horizon_minutes: int = DEFAULT_HORIZON_MINUTES,
) -> ValidationResult:
    """Independently verify capacity, routing, AND every delivery window & depot operating hour."""
    base_val = validate_solution(instance, solution, dm=dm)
    errors = list(base_val.errors)

    dispatch_sec = (
        dispatch_start_minutes
        if dispatch_start_minutes is not None
        else (instance.dispatch_start_minutes if instance.dispatch_start_minutes is not None else DEFAULT_DISPATCH_MINUTES)
    ) * 60
    max_window_end = max(
        [
            default_horizon_minutes * 60,
            dispatch_sec + 12 * 3600,
            *(
                d.operating_hours_end * 60
                for d in instance.depots
                if d.operating_hours_end is not None
            ),
            *(
                c.delivery_window_end * 60
                for c in instance.customers
                if c.delivery_window_end is not None
            ),
        ]
    )
    windows, services = _node_windows_seconds(instance, dm, dispatch_sec, max_window_end)

    for route in solution.routes:
        if len(route.ordered_stops) < 3 or route.depot_id not in dm.node_id_to_index:
            continue
        depot_idx = dm.node_id_to_index[route.depot_id]
        depot_open, depot_close = windows[depot_idx]
        if not route.stop_schedules:
            errors.append(f"Vehicle '{route.vehicle_id}' is missing stop_schedules for time-window validation.")
            continue

        expected_stops = route.ordered_stops
        if [s.stop_id for s in route.stop_schedules] != expected_stops:
            errors.append(f"Vehicle '{route.vehicle_id}' stop_schedules do not match ordered_stops.")
            continue

        # Check depot departure bounds and propagate travel + wait + service independently.
        depart = route.stop_schedules[0].departure_seconds
        if depart < max(dispatch_sec, depot_open) or depart > depot_close:
            errors.append(
                f"Vehicle '{route.vehicle_id}' departs depot '{route.depot_id}' at "
                f"{depart}s outside operating window [{max(dispatch_sec, depot_open)}s, {depot_close}s]."
            )

        for i, entry in enumerate(route.stop_schedules):
            role = "depart_depot" if i == 0 else "return_depot" if i == len(expected_stops) - 1 else "delivery"
            if entry.role != role:
                errors.append(f"Wrong stop role at {entry.stop_id}.")
            if entry.stop_id in dm.node_id_to_index:
                bounds = windows[dm.node_id_to_index[entry.stop_id]]
                if (entry.window_start_seconds, entry.window_end_seconds) != bounds:
                    errors.append(f"Incorrect window at {entry.stop_id}.")
            if role != "delivery" and (entry.arrival_seconds != entry.departure_seconds
                                       or entry.waiting_seconds or entry.service_seconds):
                errors.append(f"Inconsistent depot timing for {route.vehicle_id}.")

        clock = depart
        prev_idx = depot_idx
        total_wait_check = 0
        total_svc_check = 0
        for stop_sched in route.stop_schedules[1:-1]:
            if stop_sched.stop_id not in dm.node_id_to_index:
                continue
            cust_idx = dm.node_id_to_index[stop_sched.stop_id]
            w_start, w_end = windows[cust_idx]
            arrival = clock + time_matrix[prev_idx][cust_idx]
            wait_sec = max(0, w_start - arrival)
            svc_sec = services[cust_idx]
            service_start = arrival + wait_sec
            departure = service_start + svc_sec
            total_wait_check += wait_sec
            total_svc_check += svc_sec
            if service_start < w_start or service_start > w_end:
                errors.append(
                    f"Customer '{stop_sched.stop_id}' served at {service_start}s outside window "
                    f"[{w_start}s, {w_end}s] on vehicle '{route.vehicle_id}'."
                )
            if abs(stop_sched.arrival_seconds - arrival) > 1:
                errors.append(
                    f"Customer '{stop_sched.stop_id}' arrival mismatch: reported {stop_sched.arrival_seconds}s, expected {arrival}s."
                )
            if abs(stop_sched.waiting_seconds - wait_sec) > 1:
                errors.append(
                    f"Customer '{stop_sched.stop_id}' waiting_seconds mismatch: reported {stop_sched.waiting_seconds}s, expected {wait_sec}s."
                )
            if abs(stop_sched.service_seconds - svc_sec) > 1:
                errors.append(
                    f"Customer '{stop_sched.stop_id}' service_seconds mismatch: reported {stop_sched.service_seconds}s, expected {svc_sec}s."
                )
            if abs(stop_sched.departure_seconds - departure) > 1:
                errors.append(
                    f"Customer '{stop_sched.stop_id}' departure_seconds mismatch: reported {stop_sched.departure_seconds}s, expected {departure}s."
                )
            clock = departure
            prev_idx = cust_idx

        return_arr = clock + time_matrix[prev_idx][depot_idx]
        if route.total_duration_seconds != return_arr - depart:
            errors.append(f"Incorrect elapsed time for {route.vehicle_id}.")
        if all(stop in dm.node_id_to_index for stop in expected_stops):
            expected_legs = [time_matrix[dm.node_id_to_index[a]][dm.node_id_to_index[b]]
                             for a, b in zip(expected_stops, expected_stops[1:])]
            if route.leg_durations_seconds != expected_legs:
                errors.append(f"Incorrect travel times for {route.vehicle_id}.")
        if return_arr > depot_close:
            errors.append(
                f"Vehicle '{route.vehicle_id}' returns to depot '{route.depot_id}' at "
                f"{return_arr}s after closing time ({depot_close}s)."
            )
        if abs(route.stop_schedules[-1].arrival_seconds - return_arr) > 1:
            errors.append(
                f"Vehicle '{route.vehicle_id}' return depot arrival mismatch: "
                f"reported {route.stop_schedules[-1].arrival_seconds}s, expected {return_arr}s."
            )
        if route.route_completion_seconds is not None and abs(route.route_completion_seconds - return_arr) > 1:
            errors.append(
                f"Vehicle '{route.vehicle_id}' route_completion_seconds mismatch: "
                f"reported {route.route_completion_seconds}s, expected {return_arr}s."
            )
        if route.total_waiting_seconds is not None and abs(route.total_waiting_seconds - total_wait_check) > 1:
            errors.append(
                f"Vehicle '{route.vehicle_id}' total_waiting_seconds mismatch: "
                f"reported {route.total_waiting_seconds}s, expected {total_wait_check}s."
            )
        if route.total_service_seconds is not None and abs(route.total_service_seconds - total_svc_check) > 1:
            errors.append(
                f"Vehicle '{route.vehicle_id}' total_service_seconds mismatch: "
                f"reported {route.total_service_seconds}s, expected {total_svc_check}s."
            )

    if solution.total_duration_seconds != sum(r.total_duration_seconds or 0 for r in solution.routes):
        errors.append("Incorrect total fleet duration.")
    return base_val.model_copy(
        update={
            "is_valid": len(errors) == 0,
            "errors": errors,
            "violation_count": len(errors),
        }
    )


def solve_with_time_windows(
    instance: RoutingInstance,
    *,
    dm: DistanceMatrix,
    assumed_speed_kmh: float = DEFAULT_PLANAR_SPEED_KMH,
    dispatch_start_minutes: int | None = None,
    time_limit_seconds: float = 5.0,
) -> OptimizationResult:
    """Solve multi-depot VRPTW using OR-Tools capacity AND time dimensions."""
    t_start = time.perf_counter()
    validated = validate_routing_instance(instance)
    time_matrix, time_assumption = build_time_matrix_seconds(
        dm, assumed_speed_kmh=assumed_speed_kmh
    )

    dispatch_min = (
        dispatch_start_minutes
        if dispatch_start_minutes is not None
        else (validated.dispatch_start_minutes if validated.dispatch_start_minutes is not None else DEFAULT_DISPATCH_MINUTES)
    )
    dispatch_sec = dispatch_min * 60
    horizon_sec = max(
        [
            DEFAULT_HORIZON_MINUTES * 60,
            dispatch_sec + 12 * 3600,
            *(
                d.operating_hours_end * 60
                for d in validated.depots
                if d.operating_hours_end is not None
            ),
            *(
                c.delivery_window_end * 60
                for c in validated.customers
                if c.delivery_window_end is not None
            ),
        ]
    )
    windows, services = _node_windows_seconds(validated, dm, dispatch_sec, horizon_sec)
    demands = compute_node_demands(validated, dm)

    # Allow enough vehicles per depot (up to customer count across depots) to satisfy tight windows.
    sorted_depots = sorted(dm.depot_indices, key=lambda idx: dm.index_to_node_id[idx])
    per_depot = len(dm.customer_indices)
    vehicle_depots: list[int] = []
    for d_idx in sorted_depots:
        vehicle_depots.extend([d_idx] * per_depot)
    num_vehicles = len(vehicle_depots)

    manager = pywrapcp.RoutingIndexManager(
        dm.size, num_vehicles, list(vehicle_depots), list(vehicle_depots)
    )
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(from_index: int, to_index: int) -> int:
        return dm.matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    dist_idx = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(dist_idx)

    def demand_cb(from_index: int) -> int:
        return demands[manager.IndexToNode(from_index)]

    demand_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        demand_idx,
        0,
        [validated.vehicle_capacity] * num_vehicles,
        True,
        "Capacity",
    )

    def time_cb(from_index: int, to_index: int) -> int:
        f_node = manager.IndexToNode(from_index)
        t_node = manager.IndexToNode(to_index)
        return services[f_node] + time_matrix[f_node][t_node]

    time_idx = routing.RegisterTransitCallback(time_cb)
    routing.AddDimension(
        time_idx,
        MAX_WAIT_SECONDS,
        horizon_sec,
        False,
        "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    for cust_idx in dm.customer_indices:
        idx = manager.NodeToIndex(cust_idx)
        w_start, w_end = windows[cust_idx]
        time_dim.CumulVar(idx).SetRange(w_start, w_end)

    for v_idx, d_idx in enumerate(vehicle_depots):
        d_open, d_close = windows[d_idx]
        time_dim.CumulVar(routing.Start(v_idx)).SetRange(d_open, d_close)
        time_dim.CumulVar(routing.End(v_idx)).SetRange(d_open, d_close)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromMilliseconds(max(1, int(time_limit_seconds * 1000)))
    params.log_search = False

    solution = routing.SolveWithParameters(params)
    status_code = routing.status()
    status_label = ORTOOLS_STATUS_MAP.get(status_code, f"STATUS_{status_code}")

    if solution is None:
        if status_label == "ROUTING_FAIL_TIMEOUT":
            raise TimeWindowError(
                code="SOLVER_TIMEOUT",
                status_code=504,
                message=(
                    f"Time-window solver timed out after {time_limit_seconds:.1f}s without "
                    "finding a feasible schedule."
                ),
            )
        raise TimeWindowError(
            code="TIME_WINDOW_INFEASIBLE",
            status_code=422,
            message=(
                "No feasible route satisfies all delivery time windows, service durations, "
                "depot operating hours, and vehicle capacities."
            ),
        )

    depot_set = set(dm.depot_indices)
    depot_counters: dict[str, int] = {}
    routes: list[Route] = []
    assignments: dict[str, str] = {}
    total_raw = 0
    total_demand = 0
    total_dur = 0

    for v_idx, depot_idx in enumerate(vehicle_depots):
        idx = routing.Start(v_idx)
        stops: list[int] = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node not in depot_set:
                stops.append(node)
            idx = solution.Value(routing.NextVar(idx))
        if not stops:
            continue

        depot_id = dm.index_to_node_id[depot_idx]
        depot_counters[depot_id] = depot_counters.get(depot_id, 0) + 1
        vid = f"V-{depot_id}-{depot_counters[depot_id]}"
        load = sum(demands[c] for c in stops)
        raw_dist, raw_legs = compute_route_raw_distance(depot_idx, stops, dm)
        schedules, completion_sec, wait_sec, svc_sec = compute_route_schedule(
            depot_idx=depot_idx,
            customer_indices=stops,
            dm=dm,
            time_matrix=time_matrix,
            windows=windows,
            services=services,
            dispatch_start_sec=dispatch_sec,
        )
        route_dur = max(0, completion_sec - schedules[0].departure_seconds)
        leg_durs = [
            float(time_matrix[s_from][s_to])
            for s_from, s_to in zip([depot_idx, *stops], [*stops, depot_idx])
        ]

        routes.append(
            Route(
                vehicle_id=vid,
                depot_id=depot_id,
                ordered_stops=[depot_id, *(dm.index_to_node_id[c] for c in stops), depot_id],
                total_load=load,
                remaining_capacity=max(0, validated.vehicle_capacity - load),
                total_distance=raw_to_display_distance(raw_dist, validated.distance_mode),
                utilization_percentage=min(
                    100.0, round((load / validated.vehicle_capacity) * 100.0, 4)
                ),
                leg_distances=[
                    raw_to_display_distance(leg, validated.distance_mode) for leg in raw_legs
                ],
                total_duration_seconds=float(route_dur),
                leg_durations_seconds=leg_durs,
                stop_schedules=schedules,
                route_completion_seconds=completion_sec,
                total_waiting_seconds=wait_sec,
                total_service_seconds=svc_sec,
            )
        )
        total_raw += raw_dist
        total_demand += load
        total_dur += route_dur
        for c in stops:
            assignments[dm.index_to_node_id[c]] = depot_id

    unit = display_distance_unit(validated.distance_mode)
    cand = CandidateSolution(
        algorithm="ortools_vrptw",
        routes=routes,
        total_distance=raw_to_display_distance(total_raw, validated.distance_mode),
        total_distance_raw=total_raw,
        total_trucks=len(routes),
        total_demand=total_demand,
        fleet_utilization_percentage=compute_fleet_utilization(
            total_demand=total_demand,
            total_trucks=len(routes),
            vehicle_capacity=validated.vehicle_capacity,
        ),
        distance_unit=unit,
        customer_depot_assignments=assignments,
        total_duration_seconds=float(total_dur),
        routing_source=dm.routing_source,
        matrix_id=dm.matrix_id,
    )

    val = validate_time_windows(
        validated,
        cand,
        dm,
        time_matrix,
        dispatch_start_minutes=dispatch_min,
    )
    if not val.is_valid:
        raise TimeWindowError(
            code="TIME_WINDOW_VALIDATION_FAILED",
            status_code=422,
            message="Generated VRPTW schedule failed independent time-window verification.",
            details=val.errors,
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    metrics = compute_metrics(
        baseline=cand,
        selected=cand,
        validation=val,
        execution_time_ms=elapsed_ms,
        distance_mode=validated.distance_mode,
    )
    return OptimizationResult(
        instance_name=validated.name,
        distance_mode=validated.distance_mode,
        distance_unit=unit,
        baseline=cand,
        optimized=cand,
        metrics=metrics,
        validation=val,
        selected_algorithm="ortools_vrptw",
        execution_time_ms=round(elapsed_ms, 3),
        solver_status=status_label,
        warnings=[
            *dm.routing_warnings,
            f"Time-window schedule uses: {time_assumption}.",
        ],
        candidate_summaries=[
            {
                "algorithm": "ortools_vrptw",
                "display_name": "Google OR-Tools VRPTW (Time Windows)",
                "stage_order": 1,
                "execution_mode": "single_stage",
                "warm_started_from": None,
                "total_distance": cand.total_distance,
                "total_distance_raw": cand.total_distance_raw,
                "total_trucks": cand.total_trucks,
                "fleet_utilization_percentage": cand.fleet_utilization_percentage,
                "distance_unit": unit,
                "execution_time_ms": round(elapsed_ms, 3),
                "distance_improvement_pct": 0.0,
                "is_valid": True,
                "violation_count": 0,
                "status": status_label,
                "is_selected": True,
            }
        ],
        routing_source=dm.routing_source,
        source_label=format_source_label(
            validated.distance_mode,
            dm.routing_source,
            dm.routing_source == "haversine_fallback",
        ),
        matrix_id=dm.matrix_id,
        routing_fallback_used=dm.routing_source == "haversine_fallback",
    )
