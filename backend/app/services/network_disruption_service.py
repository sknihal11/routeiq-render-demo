"""Simulated blocked-connection and traffic-delay replanning over a copied matrix."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from app.models import RoutingInstance, StopSchedule
from app.schemas.phase6 import (
    RevisedActiveRoute,
    SimulationDisruptionRequest,
    SimulationDisruptionResponse,
    SimulationVehicleSnapshot,
)
from app.services.distance_matrix import DistanceMatrix, build_distance_matrix
from app.services.metrics_service import (
    display_distance_unit,
    format_source_label,
    raw_to_display_distance,
)
from app.services.road_distance_service import RoadRoutingError, resolve_road_distance_matrix
from app.services.time_window_service import (
    DEFAULT_DISPATCH_MINUTES,
    DEFAULT_HORIZON_MINUTES,
    TimeWindowError,
    _node_windows_seconds,
    build_time_matrix_seconds,
)

from decimal import ROUND_FLOOR, Decimal

EXACT_STOP_LIMIT = 8


def _ev_remaining_total_km(snap: SimulationVehicleSnapshot) -> float | None:
    """Return remaining total EV range in km without double-subtracting distance already travelled."""
    if snap.powertrain != "ev":
        return None
    candidates: list[Decimal] = []
    if snap.remaining_ev_range is not None:
        candidates.append(Decimal(str(snap.remaining_ev_range)))
    if snap.available_range_km is not None:
        travelled = Decimal(str(snap.distance_already_travelled_km or 0.0))
        candidates.append(Decimal(str(snap.available_range_km)) - travelled)
    if not candidates:
        return None
    return float(min(candidates))


def _ev_remaining_usable_meters(snap: SimulationVehicleSnapshot, distance_mode: str) -> int | None:
    """Return conservative remaining usable EV range in metres (subtracting reserve once, never benchmark)."""
    if distance_mode == "benchmark" or snap.powertrain != "ev":
        return None
    rem_total = _ev_remaining_total_km(snap)
    if rem_total is None:
        return None
    reserve = Decimal(str(snap.reserve_range_km or 0.0))
    usable_m = (Decimal(str(rem_total)) - reserve) * Decimal("1000")
    return int(usable_m.to_integral_value(rounding=ROUND_FLOOR))


@dataclass
class _VehiclePlanState:
    snap: SimulationVehicleSnapshot
    anchor_id: str
    depot_id: str
    committed_from_id: str | None
    committed_to_id: str | None
    committed_stop_id: str | None
    committed_dist_raw: int
    committed_dur_sec: int
    committed_dwell_sec: int
    free_pending_ids: list[str]
    orig_seq_after_anchor: list[str]
    start_clock_sec: int


def _error_cls():
    from app.services.dynamic_reroute_service import DynamicRerouteError

    return DynamicRerouteError


def _resolve_matrix_and_time(
    request: SimulationDisruptionRequest,
) -> tuple[DistanceMatrix, list[list[int]] | None, str | None]:
    instance = request.instance
    mode = instance.distance_mode
    DynamicRerouteError = _error_cls()

    if mode == "benchmark":
        if request.disruption_type == "traffic_delay":
            raise DynamicRerouteError(
                code="NO_TRAVEL_TIME_MODEL",
                message=(
                    "Traffic delay simulation is disabled in IFAC benchmark mode because "
                    "benchmark grid units have no travel-time model."
                ),
                status_code=400,
            )
        return build_distance_matrix(instance), None, None

    if mode == "road_network":
        try:
            dm = resolve_road_distance_matrix(instance)
        except RoadRoutingError as exc:
            raise DynamicRerouteError(
                code=exc.code,
                message=exc.message,
                status_code=exc.status_code,
            ) from exc
        if dm.durations is None:
            if request.disruption_type == "traffic_delay":
                raise DynamicRerouteError(
                    code="NO_TRAVEL_TIME_MODEL",
                    message="No road travel-duration matrix is available for traffic delay simulation.",
                    status_code=400,
                )
            return dm, None, None
        time_matrix, note = build_time_matrix_seconds(
            dm, assumed_speed_kmh=request.assumed_speed_kmh
        )
        return dm, time_matrix, note

    dm = build_distance_matrix(instance)
    time_matrix, note = build_time_matrix_seconds(
        dm, assumed_speed_kmh=request.assumed_speed_kmh
    )
    return dm, time_matrix, note


def _build_windows_if_scheduled(
    request: SimulationDisruptionRequest,
    dm: DistanceMatrix,
    decision_clock_sec: int,
) -> tuple[bool, list[tuple[int, int]] | None, list[int] | None, int]:
    instance = request.instance
    if instance.distance_mode == "benchmark" or not instance.has_schedule:
        return False, None, None, decision_clock_sec

    dispatch_min = (
        request.dispatch_start_minutes
        if request.dispatch_start_minutes is not None
        else (
            instance.dispatch_start_minutes
            if instance.dispatch_start_minutes is not None
            else DEFAULT_DISPATCH_MINUTES
        )
    )
    dispatch_sec = dispatch_min * 60
    max_horizon = max(
        [
            DEFAULT_HORIZON_MINUTES * 60,
            dispatch_sec + 12 * 3600,
            decision_clock_sec + 12 * 3600,
            *(d.operating_hours_end * 60 for d in instance.depots if d.operating_hours_end is not None),
            *(c.delivery_window_end * 60 for c in instance.customers if c.delivery_window_end is not None),
        ]
    )
    try:
        windows, services = _node_windows_seconds(instance, dm, dispatch_sec, max_horizon)
    except TimeWindowError as exc:
        raise _error_cls()(code=exc.code, message=exc.message, status_code=exc.status_code) from exc
    return True, windows, services, dispatch_sec


def _validate_and_capture_states(
    request: SimulationDisruptionRequest,
    dm: DistanceMatrix,
    base_time: list[list[int]] | None,
    has_tw: bool,
    windows: list[tuple[int, int]] | None,
    origin_sec: int,
) -> tuple[list[_VehiclePlanState], list[str], set[str], set[str], set[tuple[str, str]], list[str]]:
    DynamicRerouteError = _error_cls()
    instance = request.instance
    depot_ids = {d.id for d in instance.depots}
    cust_map = {c.id: c for c in instance.customers}
    all_nodes = depot_ids | set(cust_map)

    seen_vehicles: set[str] = set()
    seen_completed: set[str] = set()
    seen_pending: set[str] = set()
    completed_all: list[str] = []
    committed_legs: set[tuple[str, str]] = set()
    states: list[_VehiclePlanState] = []
    warnings: list[str] = []
    decision_clock_sec = int(round(origin_sec + request.elapsed_seconds))

    for v in request.vehicles:
        if v.vehicle_id in seen_vehicles:
            raise DynamicRerouteError(code="DUPLICATE_VEHICLE", message="Duplicate vehicle ID.")
        seen_vehicles.add(v.vehicle_id)

        if v.depot_id not in depot_ids:
            raise DynamicRerouteError(
                code="UNKNOWN_DEPOT",
                message=f"Vehicle '{v.vehicle_id}' references unknown depot '{v.depot_id}'.",
            )
        if v.departure_depot_id and v.departure_depot_id != v.depot_id:
            raise DynamicRerouteError(
                code="DEPOT_MISMATCH",
                message=f"Vehicle '{v.vehicle_id}' departure_depot_id must match depot_id '{v.depot_id}'.",
            )
        if v.remaining_load < 0 or v.remaining_load > v.capacity:
            raise DynamicRerouteError(
                code="INVALID_VEHICLE_LOAD",
                message=(
                    f"Vehicle '{v.vehicle_id}' remaining_load ({v.remaining_load}) must be "
                    f"between 0 and capacity ({v.capacity})."
                ),
            )
        if not math.isfinite(v.current_x) or not math.isfinite(v.current_y):
            raise DynamicRerouteError(code="INVALID_POSITION", message="Invalid vehicle coordinates.")
        if instance.distance_mode == "road_network" and (abs(v.current_y) > 90 or abs(v.current_x) > 180):
            raise DynamicRerouteError(code="INVALID_POSITION", message="Invalid geographic vehicle coordinates.")

        for cid in v.completed_customer_ids:
            if cid not in cust_map:
                raise DynamicRerouteError(
                    code="UNKNOWN_CUSTOMER",
                    message=f"Completed customer '{cid}' does not exist in routing instance.",
                )
            if cid in seen_completed:
                raise DynamicRerouteError(
                    code="DUPLICATE_COMPLETED_DELIVERY",
                    message=f"Completed customer '{cid}' appears on more than one vehicle.",
                )
            seen_completed.add(cid)
            completed_all.append(cid)

        for pid in v.pending_customer_ids:
            if pid not in cust_map:
                raise DynamicRerouteError(
                    code="UNKNOWN_CUSTOMER",
                    message=f"Pending customer '{pid}' does not exist in routing instance.",
                )
            if pid in seen_pending:
                raise DynamicRerouteError(
                    code="DUPLICATE_PENDING_DELIVERY",
                    message=f"Pending customer '{pid}' appears on more than one vehicle.",
                )
            seen_pending.add(pid)

        required_load = sum(cust_map[pid].demand for pid in v.pending_customer_ids)
        if required_load > v.remaining_load:
            raise DynamicRerouteError(
                code="INVALID_CARGO",
                message=f"Pending deliveries exceed remaining cargo on {v.vehicle_id}.",
            )
        if v.pending_customer_ids and v.status in {"returning", "completed"}:
            raise DynamicRerouteError(
                code="INVALID_CARGO",
                message=f"Pending deliveries conflict with '{v.status}' status on {v.vehicle_id}.",
            )

        committed_from: str | None = None
        committed_to: str | None = None
        committed_stop: str | None = None
        committed_dist_raw = 0
        committed_dur_sec = 0
        committed_dwell_sec = 0
        anchor_id = v.depot_id
        free_pending: list[str] = []

        rem_frac = max(0.0, min(1.0, 1.0 - v.current_leg_progress))

        if v.status == "completed":
            anchor_id = v.depot_id
            free_pending = []
        elif v.status == "at_depot":
            anchor_id = v.depot_id
            free_pending = list(v.pending_customer_ids)
        elif v.status == "delivering":
            cur_stop = v.current_leg_to_id or (v.pending_customer_ids[0] if v.pending_customer_ids else v.depot_id)
            if cur_stop not in all_nodes:
                raise DynamicRerouteError(
                    code="INVALID_POSITION",
                    message=f"Vehicle '{v.vehicle_id}' references unknown stop '{cur_stop}'.",
                )
            anchor_id = cur_stop
            if cur_stop in v.pending_customer_ids:
                committed_stop = cur_stop
                free_pending = [pid for pid in v.pending_customer_ids if pid != cur_stop]
                committed_dwell_sec = int(
                    round(v.remaining_dwell_seconds if v.remaining_dwell_seconds is not None else request.dwell_seconds)
                )
            else:
                free_pending = list(v.pending_customer_ids)
        elif v.status == "in_transit":
            to_id = v.current_leg_to_id or (v.pending_customer_ids[0] if v.pending_customer_ids else None)
            from_id = v.current_leg_from_id or (
                v.completed_customer_ids[-1] if v.completed_customer_ids else v.depot_id
            )
            if not to_id or to_id not in all_nodes or from_id not in all_nodes:
                raise DynamicRerouteError(
                    code="INVALID_LEG",
                    message=f"Vehicle '{v.vehicle_id}' has invalid in-progress leg '{from_id}' -> '{to_id}'.",
                )
            committed_from = from_id
            committed_to = to_id
            committed_legs.add((from_id, to_id))
            anchor_id = to_id
            full_dist = dm.get_distance(from_id, to_id)
            committed_dist_raw = int(round(full_dist * rem_frac))
            if base_time is not None:
                f_idx = dm.node_id_to_index[from_id]
                t_idx = dm.node_id_to_index[to_id]
                committed_dur_sec = int(round(base_time[f_idx][t_idx] * rem_frac))
            if to_id in v.pending_customer_ids:
                committed_stop = to_id
                free_pending = [pid for pid in v.pending_customer_ids if pid != to_id]
            else:
                free_pending = list(v.pending_customer_ids)
        else:  # returning
            from_id = v.current_leg_from_id or (
                v.completed_customer_ids[-1] if v.completed_customer_ids else v.depot_id
            )
            to_id = v.current_leg_to_id or v.depot_id
            if to_id != v.depot_id or from_id not in all_nodes:
                raise DynamicRerouteError(
                    code="INVALID_LEG",
                    message=f"Vehicle '{v.vehicle_id}' return leg must end at depot '{v.depot_id}'.",
                )
            committed_from = from_id
            committed_to = v.depot_id
            committed_legs.add((from_id, v.depot_id))
            anchor_id = v.depot_id
            full_dist = dm.get_distance(from_id, v.depot_id)
            committed_dist_raw = int(round(full_dist * rem_frac))
            if base_time is not None:
                f_idx = dm.node_id_to_index[from_id]
                t_idx = dm.node_id_to_index[v.depot_id]
                committed_dur_sec = int(round(base_time[f_idx][t_idx] * rem_frac))

        start_clock = decision_clock_sec
        if v.status == "at_depot":
            if v.route_departure_seconds is not None and v.route_departure_seconds > start_clock:
                start_clock = v.route_departure_seconds
            if has_tw and windows is not None:
                depot_open = windows[dm.node_id_to_index[v.depot_id]][0]
                if depot_open > start_clock:
                    start_clock = depot_open

        states.append(
            _VehiclePlanState(
                snap=v,
                anchor_id=anchor_id,
                depot_id=v.depot_id,
                committed_from_id=committed_from,
                committed_to_id=committed_to,
                committed_stop_id=committed_stop,
                committed_dist_raw=committed_dist_raw,
                committed_dur_sec=committed_dur_sec,
                committed_dwell_sec=committed_dwell_sec,
                free_pending_ids=free_pending,
                orig_seq_after_anchor=list(free_pending),
                start_clock_sec=start_clock,
            )
        )

    overlap = sorted(seen_completed & seen_pending)
    if overlap:
        raise DynamicRerouteError(
            code="STOP_BOTH_COMPLETED_AND_PENDING",
            message=f"Customer(s) marked both completed and pending: {', '.join(overlap)}.",
        )
    missing = set(cust_map) - seen_completed - seen_pending
    if missing and request.require_complete_snapshot:
        raise DynamicRerouteError(
            code="INCOMPLETE_SNAPSHOT",
            message="Missing customers: " + ", ".join(sorted(missing)),
        )
    if missing:
        warnings.append("Partial fleet snapshot. Outside this calculation: " + ", ".join(sorted(missing)))

    return states, completed_all, seen_completed, seen_pending, committed_legs, warnings


def _validate_target_edges(
    *,
    request: SimulationDisruptionRequest,
    from_id: str | None,
    to_id: str | None,
    include_reverse: bool,
    all_nodes: set[str],
    seen_completed: set[str],
    active_anchors: set[str],
    committed_legs: set[tuple[str, str]],
) -> list[tuple[str, str]]:
    DynamicRerouteError = _error_cls()
    f_id = (from_id or "").strip()
    t_id = (to_id or "").strip()
    if not f_id or not t_id:
        raise DynamicRerouteError(
            code="MISSING_LEG_ENDPOINTS",
            message="Select both origin and destination stop IDs for the directed connection.",
            status_code=400,
        )
    if f_id == t_id:
        raise DynamicRerouteError(
            code="INVALID_LEG",
            message="Origin and destination of a directed connection must differ.",
            status_code=400,
        )
    if f_id not in all_nodes or t_id not in all_nodes:
        raise DynamicRerouteError(
            code="UNKNOWN_NODE",
            message=f"Connection '{f_id} -> {t_id}' references an unknown depot or customer ID.",
            status_code=400,
        )

    pairs = [(f_id, t_id)]
    if include_reverse:
        pairs.append((t_id, f_id))

    is_block = request.disruption_type == "blocked_connection"
    for u, v in pairs:
        if (u, v) in committed_legs:
            raise DynamicRerouteError(
                code="COMMITTED_LEG_CANNOT_BE_BLOCKED" if is_block else "COMMITTED_LEG_NOT_DELAYABLE",
                message=(
                    f"Connection '{u} -> {v}' is currently in progress (committed). "
                    "Finish the committed leg before blocking or altering future connections."
                ),
                status_code=400,
            )
        if v in seen_completed or (u in seen_completed and u not in active_anchors):
            raise DynamicRerouteError(
                code="COMPLETED_LEG_CANNOT_BE_MODIFIED",
                message=(
                    f"Connection '{u} -> {v}' involves an already completed delivery and cannot be modified."
                ),
                status_code=400,
            )
    return pairs


def _eval_vehicle_sequence(
    *,
    state: _VehiclePlanState,
    ordered_free_ids: list[str],
    dm: DistanceMatrix,
    time_matrix: list[list[int]] | None,
    has_tw: bool,
    windows: list[tuple[int, int]] | None,
    services: list[int] | None,
    dwell_seconds: int,
) -> tuple[int, list[float], list[float] | None, float | None, list[StopSchedule] | None, list[dict[str, object]]]:
    """Recompute exact remaining distance, per-leg durations, schedule, and late stops."""
    mode = dm.distance_mode
    leg_raws: list[int] = []
    leg_durs: list[float] | None = [] if time_matrix is not None else None
    late_stops: list[dict[str, object]] = []
    schedules: list[StopSchedule] | None = [] if has_tw else None

    clock = state.start_clock_sec
    if state.committed_to_id is not None:
        leg_raws.append(state.committed_dist_raw)
        if leg_durs is not None:
            leg_durs.append(float(state.committed_dur_sec))
        clock += state.committed_dur_sec

    if state.committed_stop_id is not None:
        c_idx = dm.node_id_to_index[state.committed_stop_id]
        if has_tw and windows is not None and services is not None and schedules is not None:
            w_start, w_end = windows[c_idx]
            if state.snap.status == "delivering":
                wait_sec = 0
                svc_sec = state.committed_dwell_sec
                arrival = clock
            else:
                arrival = clock
                wait_sec = max(0, w_start - arrival)
                svc_sec = services[c_idx]
                if arrival > w_end:
                    late_stops.append(
                        {
                            "stop_id": state.committed_stop_id,
                            "vehicle_id": state.snap.vehicle_id,
                            "expected_arrival_seconds": arrival,
                            "window_end_seconds": w_end,
                            "late_by_seconds": arrival - w_end,
                        }
                    )
            dep = arrival + wait_sec + svc_sec
            schedules.append(
                StopSchedule(
                    stop_id=state.committed_stop_id,
                    role="delivery",
                    arrival_seconds=arrival,
                    window_start_seconds=w_start,
                    window_end_seconds=w_end,
                    waiting_seconds=wait_sec,
                    service_seconds=svc_sec,
                    departure_seconds=dep,
                )
            )
            clock = dep
        elif time_matrix is not None:
            clock += state.committed_dwell_sec if state.snap.status == "delivering" else dwell_seconds
    elif has_tw and schedules is not None and windows is not None and state.snap.status == "at_depot":
        d_idx = dm.node_id_to_index[state.depot_id]
        d_open, d_close = windows[d_idx]
        schedules.append(
            StopSchedule(
                stop_id=state.depot_id,
                role="depart_depot",
                arrival_seconds=clock,
                window_start_seconds=d_open,
                window_end_seconds=d_close,
                waiting_seconds=0,
                service_seconds=0,
                departure_seconds=clock,
            )
        )

    prev_id = state.anchor_id
    seq_tail = (
        []
        if state.snap.status in {"completed", "returning"}
        else [*ordered_free_ids, state.depot_id]
    )

    for nxt_id in seq_tail:
        is_return = nxt_id == state.depot_id and len(seq_tail) > 0 and nxt_id == seq_tail[-1]
        leg_raw = 0 if (prev_id == nxt_id and is_return) else dm.get_distance(prev_id, nxt_id)
        leg_raws.append(leg_raw)
        if time_matrix is not None and leg_durs is not None:
            p_idx = dm.node_id_to_index[prev_id]
            n_idx = dm.node_id_to_index[nxt_id]
            t_sec = 0 if (prev_id == nxt_id and is_return) else time_matrix[p_idx][n_idx]
            leg_durs.append(float(t_sec))
            clock += t_sec
            if has_tw and windows is not None and services is not None and schedules is not None:
                w_start, w_end = windows[n_idx]
                if is_return:
                    if clock > w_end:
                        late_stops.append(
                            {
                                "stop_id": nxt_id,
                                "vehicle_id": state.snap.vehicle_id,
                                "expected_arrival_seconds": clock,
                                "window_end_seconds": w_end,
                                "late_by_seconds": clock - w_end,
                            }
                        )
                    schedules.append(
                        StopSchedule(
                            stop_id=nxt_id,
                            role="return_depot",
                            arrival_seconds=clock,
                            window_start_seconds=w_start,
                            window_end_seconds=w_end,
                            waiting_seconds=0,
                            service_seconds=0,
                            departure_seconds=clock,
                        )
                    )
                else:
                    wait_sec = max(0, w_start - clock)
                    svc_sec = services[n_idx]
                    if clock > w_end:
                        late_stops.append(
                            {
                                "stop_id": nxt_id,
                                "vehicle_id": state.snap.vehicle_id,
                                "expected_arrival_seconds": clock,
                                "window_end_seconds": w_end,
                                "late_by_seconds": clock - w_end,
                            }
                        )
                    dep = clock + wait_sec + svc_sec
                    schedules.append(
                        StopSchedule(
                            stop_id=nxt_id,
                            role="delivery",
                            arrival_seconds=clock,
                            window_start_seconds=w_start,
                            window_end_seconds=w_end,
                            waiting_seconds=wait_sec,
                            service_seconds=svc_sec,
                            departure_seconds=dep,
                        )
                    )
                    clock = dep
            elif not is_return:
                clock += dwell_seconds
        prev_id = nxt_id

    if state.snap.status == "returning" and has_tw and windows is not None and schedules is not None:
        d_idx = dm.node_id_to_index[state.depot_id]
        d_open, d_close = windows[d_idx]
        if clock > d_close:
            late_stops.append(
                {
                    "stop_id": state.depot_id,
                    "vehicle_id": state.snap.vehicle_id,
                    "expected_arrival_seconds": clock,
                    "window_end_seconds": d_close,
                    "late_by_seconds": clock - d_close,
                }
            )
        schedules.append(
            StopSchedule(
                stop_id=state.depot_id,
                role="return_depot",
                arrival_seconds=clock,
                window_start_seconds=d_open,
                window_end_seconds=d_close,
                waiting_seconds=0,
                service_seconds=0,
                departure_seconds=clock,
            )
        )

    total_raw = sum(leg_raws)
    leg_display = [raw_to_display_distance(r, mode) for r in leg_raws]
    completion_sec = float(clock) if time_matrix is not None else None
    return total_raw, leg_display, leg_durs, completion_sec, schedules, late_stops


def _initial_clock_after_committed(
    state: _VehiclePlanState,
    dm: DistanceMatrix,
    has_tw: bool,
    windows: list[tuple[int, int]] | None,
    services: list[int] | None,
    dwell_seconds: int,
) -> int:
    clock = state.start_clock_sec + state.committed_dur_sec
    if state.committed_stop_id is not None:
        if has_tw and windows is not None and services is not None:
            c_idx = dm.node_id_to_index[state.committed_stop_id]
            w_start, _w_end = windows[c_idx]
            if state.snap.status == "delivering":
                clock += state.committed_dwell_sec
            else:
                wait_sec = max(0, w_start - clock)
                clock += wait_sec + services[c_idx]
        else:
            clock += state.committed_dwell_sec if state.snap.status == "delivering" else dwell_seconds
    return clock


def _solve_single_vehicle_open_path(
    *,
    state: _VehiclePlanState,
    dm: DistanceMatrix,
    time_matrix: list[list[int]] | None,
    blocked_pairs: set[tuple[str, str]],
    has_tw: bool,
    windows: list[tuple[int, int]] | None,
    services: list[int] | None,
    dwell_seconds: int,
    time_limit_seconds: float,
) -> tuple[str, list[str] | None, str]:
    """Return (status, ordered_free_ids, detail). status in {'feasible', 'proven_infeasible', 'solver_timeout'}."""
    anchor_id = state.anchor_id
    depot_id = state.depot_id
    free_ids = list(state.free_pending_ids)
    ev_limit_m = _ev_remaining_usable_meters(state.snap, dm.distance_mode)

    if state.snap.status == "completed":
        return "feasible", [], ""
    if state.snap.status == "returning":
        if ev_limit_m is not None and state.committed_dist_raw > ev_limit_m:
            return (
                "proven_infeasible",
                None,
                f"Returning EV '{state.snap.vehicle_id}' leg ({state.committed_dist_raw / 1000.0:.3f} km) "
                f"exceeds remaining usable range ({max(0, ev_limit_m) / 1000.0:.3f} km above reserve).",
            )
        return "feasible", [], ""

    if not free_ids:
        if anchor_id != depot_id and (anchor_id, depot_id) in blocked_pairs:
            return (
                "proven_infeasible",
                None,
                f"Last return leg '{anchor_id} -> {depot_id}' is blocked with no alternative stops remaining.",
            )
        if ev_limit_m is not None and (state.snap.status != "at_depot" or state.committed_stop_id is not None):
            rem_raw, _ld, _ldur, _comp, _sch, _late = _eval_vehicle_sequence(
                state=state,
                ordered_free_ids=[],
                dm=dm,
                time_matrix=time_matrix,
                has_tw=has_tw,
                windows=windows,
                services=services,
                dwell_seconds=dwell_seconds,
            )
            if rem_raw > ev_limit_m:
                return (
                    "proven_infeasible",
                    None,
                    f"EV '{state.snap.vehicle_id}' remaining route ({rem_raw / 1000.0:.3f} km) "
                    f"exceeds remaining usable range ({max(0, ev_limit_m) / 1000.0:.3f} km above reserve).",
                )
        if has_tw and windows is not None and time_matrix is not None:
            _r, _ld, _ldur, _comp, _sch, late = _eval_vehicle_sequence(
                state=state,
                ordered_free_ids=[],
                dm=dm,
                time_matrix=time_matrix,
                has_tw=True,
                windows=windows,
                services=services,
                dwell_seconds=dwell_seconds,
            )
            if late:
                return (
                    "proven_infeasible",
                    None,
                    f"Committed stop/return on {state.snap.vehicle_id} misses time window.",
                )
        return "feasible", [], ""

    # Quick structural proof checks before search.
    if all((anchor_id, cid) in blocked_pairs for cid in free_ids):
        return (
            "proven_infeasible",
            None,
            f"All outgoing connections from '{anchor_id}' to pending stops on {state.snap.vehicle_id} are blocked.",
        )
    if all((cid, depot_id) in blocked_pairs for cid in free_ids):
        return (
            "proven_infeasible",
            None,
            f"All return connections to depot '{depot_id}' from pending stops on {state.snap.vehicle_id} are blocked.",
        )
    if len(free_ids) == 1:
        only = free_ids[0]
        if (anchor_id, only) in blocked_pairs:
            return (
                "proven_infeasible",
                None,
                f"Connection '{anchor_id} -> {only}' is blocked with no alternate path.",
            )
        if (only, depot_id) in blocked_pairs:
            return (
                "proven_infeasible",
                None,
                f"Last return leg '{only} -> {depot_id}' is blocked with no alternate route.",
            )

    anchor_idx = dm.node_id_to_index[anchor_id]
    depot_idx = dm.node_id_to_index[depot_id]
    free_node_indices = [dm.node_id_to_index[cid] for cid in free_ids]
    depot_close = windows[depot_idx][1] if (has_tw and windows is not None) else 0
    clock_after_committed = _initial_clock_after_committed(
        state, dm, has_tw, windows, services, dwell_seconds
    )

    if len(free_ids) <= EXACT_STOP_LIMIT:
        # Check committed stop itself wasn't already late under TW.
        if has_tw and windows is not None and state.committed_stop_id is not None and state.snap.status != "delivering":
            c_idx = dm.node_id_to_index[state.committed_stop_id]
            arr_committed = state.start_clock_sec + state.committed_dur_sec
            if arr_committed > windows[c_idx][1]:
                return (
                    "proven_infeasible",
                    None,
                    f"Committed stop '{state.committed_stop_id}' on {state.snap.vehicle_id} cannot meet its delivery window.",
                )

        deadline = time.perf_counter() + max(0.2, time_limit_seconds)
        timed_out = False
        best_key: tuple[int, int] | None = None
        best_order: list[str] | None = None
        n = len(free_ids)
        used = [False] * n
        path: list[str] = []

        def dfs(prev_id: str, prev_idx: int, dist_acc: int, clock_acc: int, depth: int) -> None:
            nonlocal timed_out, best_key, best_order
            if timed_out:
                return
            if time.perf_counter() >= deadline:
                timed_out = True
                return
            if ev_limit_m is not None and state.committed_dist_raw + dist_acc > ev_limit_m:
                return
            if best_key is not None and dist_acc > best_key[0]:
                return
            if depth == n:
                if (prev_id, depot_id) in blocked_pairs:
                    return
                total_dist = dist_acc + dm.matrix[prev_idx][depot_idx]
                if ev_limit_m is not None and state.committed_dist_raw + total_dist > ev_limit_m:
                    return
                end_clock = clock_acc + (time_matrix[prev_idx][depot_idx] if time_matrix is not None else 0)
                if has_tw and end_clock > depot_close:
                    return
                cand_key = (total_dist, end_clock)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_order = list(path)
                return

            for i in range(n):
                if used[i]:
                    continue
                nxt_id = free_ids[i]
                if (prev_id, nxt_id) in blocked_pairs:
                    continue
                nxt_idx = free_node_indices[i]
                nxt_clock = clock_acc
                if time_matrix is not None:
                    nxt_clock += time_matrix[prev_idx][nxt_idx]
                    if has_tw and windows is not None and services is not None:
                        w_start, w_end = windows[nxt_idx]
                        if nxt_clock > w_end:
                            continue
                        nxt_clock = max(nxt_clock, w_start) + services[nxt_idx]
                    else:
                        nxt_clock += dwell_seconds
                used[i] = True
                path.append(nxt_id)
                dfs(nxt_id, nxt_idx, dist_acc + dm.matrix[prev_idx][nxt_idx], nxt_clock, depth + 1)
                path.pop()
                used[i] = False

        dfs(anchor_id, anchor_idx, 0, clock_after_committed, 0)
        if timed_out:
            return (
                "solver_timeout",
                None,
                f"Search hit the {time_limit_seconds:.1f}s budget on {state.snap.vehicle_id}; infeasibility is not proven.",
            )
        if best_order is None:
            if ev_limit_m is not None:
                return (
                    "proven_infeasible",
                    None,
                    f"No feasible sequence on EV '{state.snap.vehicle_id}' fits within its remaining usable range "
                    f"({max(0, ev_limit_m) / 1000.0:.3f} km above reserve, including committed leg and return to depot).",
                )
            return (
                "proven_infeasible",
                None,
                f"No feasible stop sequence remains on {state.snap.vehicle_id} under the current constraints.",
            )
        return "feasible", best_order, ""

    # Larger routes (> 8 free stops): OR-Tools with hard NextVar domain prohibition (never big-M!).
    # Local node numbering: 0=anchor_start, 1=depot_end, 2..k+1=free_ids
    local_node_ids = [anchor_id, depot_id, *free_ids]
    n_local = len(local_node_ids)
    local_dist = [
        [dm.get_distance(local_node_ids[a], local_node_ids[b]) for b in range(n_local)]
        for a in range(n_local)
    ]

    manager = pywrapcp.RoutingIndexManager(n_local, 1, [0], [1])
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(from_index: int, to_index: int) -> int:
        return local_dist[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    cb_idx = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(cb_idx)

    # Hard arc domain prohibitions — blocked directed edges CANNOT be selected.
    start_idx = routing.Start(0)
    end_idx = routing.End(0)
    for (u_id, v_id) in blocked_pairs:
        u_positions = [0] if u_id == anchor_id else []
        for pos, cid in enumerate(free_ids):
            if cid == u_id:
                u_positions.append(2 + pos)
        v_positions = [1] if v_id == depot_id else []
        for pos, cid in enumerate(free_ids):
            if cid == v_id:
                v_positions.append(2 + pos)
        for u_pos in u_positions:
            u_var_idx = start_idx if u_pos == 0 else manager.NodeToIndex(u_pos)
            for v_pos in v_positions:
                v_var_idx = end_idx if v_pos == 1 else manager.NodeToIndex(v_pos)
                if u_var_idx != v_var_idx:
                    routing.NextVar(u_var_idx).RemoveValue(v_var_idx)

    if has_tw and time_matrix is not None and windows is not None and services is not None:
        local_time = [
            [
                time_matrix[dm.node_id_to_index[local_node_ids[a]]][dm.node_id_to_index[local_node_ids[b]]]
                + (0 if a < 2 else services[dm.node_id_to_index[local_node_ids[a]]])
                for b in range(n_local)
            ]
            for a in range(n_local)
        ]

        def time_cb(from_index: int, to_index: int) -> int:
            return local_time[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

        t_cb_idx = routing.RegisterTransitCallback(time_cb)
        horizon = max(depot_close, clock_after_committed + 1) + 24 * 3600
        routing.AddDimension(t_cb_idx, 12 * 3600, horizon, False, "Time")
        t_dim = routing.GetDimensionOrDie("Time")
        t_dim.CumulVar(start_idx).SetRange(clock_after_committed, depot_close)
        t_dim.CumulVar(end_idx).SetRange(clock_after_committed, depot_close)
        for pos, cid in enumerate(free_ids):
            w_s, w_e = windows[dm.node_id_to_index[cid]]
            t_dim.CumulVar(manager.NodeToIndex(2 + pos)).SetRange(w_s, w_e)

    if ev_limit_m is not None:
        usable_after_committed = ev_limit_m - state.committed_dist_raw
        if usable_after_committed < 0:
            return (
                "proven_infeasible",
                None,
                f"EV '{state.snap.vehicle_id}' committed leg ({state.committed_dist_raw / 1000.0:.3f} km) "
                f"already exceeds remaining usable range ({max(0, ev_limit_m) / 1000.0:.3f} km above reserve).",
            )
        routing.AddDimensionWithVehicleCapacity(
            cb_idx,
            0,
            [usable_after_committed],
            True,
            "DistanceRange",
        )

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(max(200, int(time_limit_seconds * 1000)))
    params.log_search = False

    t0 = time.perf_counter()
    sol = routing.SolveWithParameters(params)
    elapsed = time.perf_counter() - t0
    if sol is None:
        status_code = routing.status()
        if status_code == 4 or elapsed >= 0.9 * time_limit_seconds:
            return (
                "solver_timeout",
                None,
                f"OR-Tools reached the {time_limit_seconds:.1f}s time limit on {state.snap.vehicle_id}; infeasibility is not proven.",
            )
        return (
            "proven_infeasible",
            None,
            f"OR-Tools found no feasible sequence on {state.snap.vehicle_id} after forbidding blocked connections.",
        )

    ordered: list[str] = []
    idx = start_idx
    while not routing.IsEnd(idx):
        nxt = sol.Value(routing.NextVar(idx))
        node = manager.IndexToNode(nxt)
        if node >= 2:
            ordered.append(free_ids[node - 2])
        idx = nxt
    return "feasible", ordered, ""


def _try_same_depot_at_depot_reassignment(
    *,
    depot_states: list[_VehiclePlanState],
    dm: DistanceMatrix,
    instance: RoutingInstance,
    time_matrix: list[list[int]] | None,
    blocked_pairs: set[tuple[str, str]],
    has_tw: bool,
    windows: list[tuple[int, int]] | None,
    services: list[int] | None,
    time_limit_seconds: float,
) -> tuple[str, dict[str, list[str]] | None]:
    """Reassign unstarted orders ONLY among at_depot vehicles sharing the same depot."""
    if len(depot_states) < 2:
        return "proven_infeasible", None
    depot_id = depot_states[0].depot_id
    pooled_ids = [cid for st in depot_states for cid in st.free_pending_ids]
    if not pooled_ids:
        return "feasible", {st.snap.vehicle_id: [] for st in depot_states}

    cust_demand = {c.id: c.demand for c in instance.customers}
    local_node_ids = [depot_id, *pooled_ids]
    n_local = len(local_node_ids)
    n_veh = len(depot_states)
    local_dist = [
        [dm.get_distance(local_node_ids[a], local_node_ids[b]) for b in range(n_local)]
        for a in range(n_local)
    ]

    manager = pywrapcp.RoutingIndexManager(n_local, n_veh, [0] * n_veh, [0] * n_veh)
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(from_index: int, to_index: int) -> int:
        return local_dist[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    cb_idx = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(cb_idx)

    def demand_cb(from_index: int) -> int:
        node = manager.IndexToNode(from_index)
        return 0 if node == 0 else cust_demand[pooled_ids[node - 1]]

    dem_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        dem_idx,
        0,
        [st.snap.capacity for st in depot_states],
        True,
        "Capacity",
    )

    range_limits = [_ev_remaining_usable_meters(st.snap, dm.distance_mode) for st in depot_states]
    if any(lim is not None for lim in range_limits):
        nonbinding_m = max(sum(max(row) for row in local_dist), 1) * max(1, n_local)
        vehicle_range_caps = [
            max(0, lim) if lim is not None else nonbinding_m
            for lim in range_limits
        ]
        routing.AddDimensionWithVehicleCapacity(
            cb_idx,
            0,
            vehicle_range_caps,
            True,
            "DistanceRange",
        )

    for (u_id, v_id) in blocked_pairs:
        u_vars: list[int] = []
        if u_id == depot_id:
            u_vars = [routing.Start(k) for k in range(n_veh)]
        elif u_id in pooled_ids:
            u_vars = [manager.NodeToIndex(1 + pooled_ids.index(u_id))]
        v_vars: list[int] = []
        if v_id == depot_id:
            v_vars = [routing.End(k) for k in range(n_veh)]
        elif v_id in pooled_ids:
            v_vars = [manager.NodeToIndex(1 + pooled_ids.index(v_id))]
        for u_v in u_vars:
            for v_v in v_vars:
                if u_v != v_v:
                    routing.NextVar(u_v).RemoveValue(v_v)

    if has_tw and time_matrix is not None and windows is not None and services is not None:
        d_idx = dm.node_id_to_index[depot_id]
        d_open, d_close = windows[d_idx]
        local_time = [
            [
                time_matrix[dm.node_id_to_index[local_node_ids[a]]][dm.node_id_to_index[local_node_ids[b]]]
                + (0 if a == 0 else services[dm.node_id_to_index[local_node_ids[a]]])
                for b in range(n_local)
            ]
            for a in range(n_local)
        ]

        def time_cb(from_index: int, to_index: int) -> int:
            return local_time[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

        t_cb_idx = routing.RegisterTransitCallback(time_cb)
        horizon = max(d_close, max(st.start_clock_sec for st in depot_states) + 1) + 24 * 3600
        routing.AddDimension(t_cb_idx, 12 * 3600, horizon, False, "Time")
        t_dim = routing.GetDimensionOrDie("Time")
        for k, st in enumerate(depot_states):
            t_dim.CumulVar(routing.Start(k)).SetRange(st.start_clock_sec, d_close)
            t_dim.CumulVar(routing.End(k)).SetRange(st.start_clock_sec, d_close)
        for pos, cid in enumerate(pooled_ids):
            w_s, w_e = windows[dm.node_id_to_index[cid]]
            t_dim.CumulVar(manager.NodeToIndex(1 + pos)).SetRange(w_s, w_e)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(max(200, int(time_limit_seconds * 1000)))
    params.log_search = False

    t0 = time.perf_counter()
    sol = routing.SolveWithParameters(params)
    elapsed = time.perf_counter() - t0
    if sol is None:
        if routing.status() == 4 or elapsed >= 0.9 * time_limit_seconds:
            return "solver_timeout", None
        return "proven_infeasible", None

    assignments: dict[str, list[str]] = {}
    for k, st in enumerate(depot_states):
        seq: list[str] = []
        idx = routing.Start(k)
        while not routing.IsEnd(idx):
            nxt = sol.Value(routing.NextVar(idx))
            node = manager.IndexToNode(nxt)
            if node >= 1:
                seq.append(pooled_ids[node - 1])
            idx = nxt
        assignments[st.snap.vehicle_id] = seq
    return "feasible", assignments


def _validate_network_replan(
    *,
    request: SimulationDisruptionRequest,
    states: list[_VehiclePlanState],
    assignments: dict[str, list[str]],
    blocked_pairs: set[tuple[str, str]],
    dm: DistanceMatrix,
    time_matrix: list[list[int]] | None,
    has_tw: bool,
    windows: list[tuple[int, int]] | None,
    services: list[int] | None,
    completed_set: set[str],
) -> None:
    """Independently reject any revised plan violating blocked arcs, ownership, cargo, coverage, or windows."""
    DynamicRerouteError = _error_cls()
    cust_map = {c.id: c for c in request.instance.customers}
    expected_pending = {pid for st in states for pid in st.snap.pending_customer_ids}
    seen_out: list[str] = []

    for st in states:
        free_out = assignments[st.snap.vehicle_id]
        full_pending = ([st.committed_stop_id] if st.committed_stop_id else []) + free_out

        # Never redeliver completed stops.
        for cid in full_pending:
            if cid in completed_set:
                raise DynamicRerouteError(code="INVALID_REPLAN", message=f"Completed customer '{cid}' re-added.")
        seen_out.extend(full_pending)

        # Cargo ownership: in-progress vehicles keep their own assigned onboard orders.
        if st.snap.status != "at_depot" and set(full_pending) != set(st.snap.pending_customer_ids):
            raise DynamicRerouteError(
                code="INVALID_REPLAN",
                message=f"Cargo ownership violated on in-progress vehicle '{st.snap.vehicle_id}'.",
            )
        max_allowed_load = st.snap.capacity if st.snap.status == "at_depot" else st.snap.remaining_load
        if sum(cust_map[c].demand for c in full_pending) > max_allowed_load:
            raise DynamicRerouteError(
                code="INVALID_REPLAN",
                message=f"Assigned load exceeds remaining cargo/capacity on '{st.snap.vehicle_id}'.",
            )

        # Hard blocked-edge prohibition check across every directed leg after anchor.
        if st.snap.status not in {"completed", "returning"}:
            seq = [st.anchor_id, *free_out, st.depot_id]
            for a, b in zip(seq, seq[1:]):
                if a != b and (a, b) in blocked_pairs:
                    raise DynamicRerouteError(
                        code="INVALID_REPLAN",
                        message=f"Revised plan still uses blocked directed connection '{a} -> {b}'.",
                    )

        # Time window check when scheduled.
        if has_tw and time_matrix is not None:
            _r, _ld, _ldur, _comp, _sch, late = _eval_vehicle_sequence(
                state=st,
                ordered_free_ids=free_out,
                dm=dm,
                time_matrix=time_matrix,
                has_tw=True,
                windows=windows,
                services=services,
                dwell_seconds=request.dwell_seconds,
            )
            if late:
                raise DynamicRerouteError(
                    code="INVALID_REPLAN",
                    message=f"Revised plan still violates time window at '{late[0]['stop_id']}'.",
                )

        ev_lim = _ev_remaining_usable_meters(st.snap, dm.distance_mode)
        if ev_lim is not None and (st.snap.status != "at_depot" or bool(full_pending)):
            rem_raw, _ld, _ldur, _comp, _sch, _late = _eval_vehicle_sequence(
                state=st,
                ordered_free_ids=free_out,
                dm=dm,
                time_matrix=time_matrix,
                has_tw=has_tw,
                windows=windows,
                services=services,
                dwell_seconds=request.dwell_seconds,
            )
            if rem_raw > ev_lim:
                raise DynamicRerouteError(
                    code="INVALID_REPLAN",
                    message=(
                        f"EV '{st.snap.vehicle_id}' remaining route ({rem_raw / 1000.0:.3f} km) "
                        f"exceeds remaining usable range ({max(0, ev_lim) / 1000.0:.3f} km above reserve)."
                    ),
                )

    if set(seen_out) != expected_pending or len(seen_out) != len(expected_pending):
        raise DynamicRerouteError(
            code="INVALID_REPLAN",
            message="Revised plan does not preserve exact pending delivery coverage.",
        )


def run_network_disruption(request: SimulationDisruptionRequest) -> SimulationDisruptionResponse:
    """Handle simulated blocked_connection and traffic_delay disruptions deterministically."""
    instance = request.instance
    mode = instance.distance_mode
    unit = display_distance_unit(mode)

    dm, base_time, time_note = _resolve_matrix_and_time(request)
    # Determine consistent schedule origin clock.
    origin_sec = request.schedule_origin_seconds
    if origin_sec is None:
        dep_candidates = [v.route_departure_seconds for v in request.vehicles if v.route_departure_seconds is not None]
        if dep_candidates:
            origin_sec = min(dep_candidates)
        elif instance.distance_mode != "benchmark" and instance.has_schedule:
            origin_sec = (
                request.dispatch_start_minutes
                if request.dispatch_start_minutes is not None
                else (instance.dispatch_start_minutes or DEFAULT_DISPATCH_MINUTES)
            ) * 60
        else:
            origin_sec = 0

    decision_clock_sec = int(round(origin_sec + request.elapsed_seconds))
    has_tw, windows, services, _dispatch_sec = _build_windows_if_scheduled(request, dm, decision_clock_sec)

    states, completed_all, seen_completed, _seen_pending, committed_legs, warnings = (
        _validate_and_capture_states(request, dm, base_time, has_tw, windows, origin_sec)
    )
    all_nodes = {d.id for d in instance.depots} | {c.id for c in instance.customers}
    active_anchors = {st.anchor_id for st in states if st.snap.status not in {"completed", "returning"}}
    source_label = format_source_label(mode, dm.routing_source, dm.routing_source == "haversine_fallback")

    if mode == "road_network" and dm.routing_source in {"osrm", "bundled_cache"}:
        warnings.append(
            "Future stop-to-stop costs use the exact directed road matrix "
            f"({dm.matrix_id}); newly reordered legs show direct connectors on the simulation map."
        )
    if time_note:
        warnings.append(f"Travel-time model: {time_note}.")

    committed_legs_info = [
        {"vehicle_id": st.snap.vehicle_id, "from_id": st.committed_from_id, "to_id": st.committed_to_id}
        for st in states
        if st.committed_from_id and st.committed_to_id
    ]
    if committed_legs_info:
        warnings.append(
            "In-progress committed leg(s) finish before replanning later stops (no mid-leg turning or teleporting)."
        )

    # Evaluate ORIGINAL remaining plan from exact decision point using ORIGINAL durations.
    prev_raw_total = 0
    prev_completions: dict[str, float | None] = {}
    for st in states:
        raw_d, _ld, _ldur, comp_s, _sch, _late = _eval_vehicle_sequence(
            state=st,
            ordered_free_ids=st.orig_seq_after_anchor,
            dm=dm,
            time_matrix=base_time,
            has_tw=has_tw,
            windows=windows,
            services=services,
            dwell_seconds=request.dwell_seconds,
        )
        prev_raw_total += raw_d
        prev_completions[st.snap.vehicle_id] = comp_s
    prev_comp_values = [c for c in prev_completions.values() if c is not None]
    prev_max_comp = max(prev_comp_values) if prev_comp_values else None

    blocked_pairs: set[tuple[str, str]] = set()
    blocked_edges_payload: list[dict[str, str]] = []
    delay_minutes_applied: float | None = None
    eval_time = [list(row) for row in base_time] if base_time is not None else None

    if request.disruption_type == "blocked_connection":
        target_pairs = _validate_target_edges(
            request=request,
            from_id=request.blocked_from_id,
            to_id=request.blocked_to_id,
            include_reverse=request.block_reverse_direction,
            all_nodes=all_nodes,
            seen_completed=seen_completed,
            active_anchors=active_anchors,
            committed_legs=committed_legs,
        )
        blocked_pairs = set(target_pairs)
        blocked_edges_payload = [{"from_id": u, "to_id": v} for u, v in target_pairs]
        warnings.append(
            "Simulated stop-to-stop blocked connection only — NOT a physical street closure across alternate road geometry."
        )
    else:  # traffic_delay
        DynamicRerouteError = _error_cls()
        if request.delay_minutes is None or not math.isfinite(request.delay_minutes) or request.delay_minutes <= 0:
            raise DynamicRerouteError(
                code="INVALID_DELAY",
                message="Traffic delay must be a positive number of minutes.",
                status_code=400,
            )
        if eval_time is None:
            raise DynamicRerouteError(
                code="NO_TRAVEL_TIME_MODEL",
                message="Traffic delay simulation requires an active travel-time model.",
                status_code=400,
            )
        target_pairs = _validate_target_edges(
            request=request,
            from_id=request.delay_from_id,
            to_id=request.delay_to_id,
            include_reverse=request.delay_reverse_direction,
            all_nodes=all_nodes,
            seen_completed=seen_completed,
            active_anchors=active_anchors,
            committed_legs=committed_legs,
        )
        delay_sec = int(round(request.delay_minutes * 60.0))
        delay_minutes_applied = float(request.delay_minutes)
        for u, v in target_pairs:
            u_i = dm.node_id_to_index[u]
            v_i = dm.node_id_to_index[v]
            eval_time[u_i][v_i] += delay_sec
        blocked_edges_payload = [{"from_id": u, "to_id": v} for u, v in target_pairs]
        warnings.append(
            f"Simulated +{delay_minutes_applied:g} min delay applied to a copied duration matrix (not live traffic)."
        )

    # Check if the original remaining plan is ALREADY valid under the new constraints/durations.
    assignments: dict[str, list[str]] = {}
    late_on_original: list[dict[str, object]] = []
    needs_replan_states: list[_VehiclePlanState] = []

    for st in states:
        uses_blocked = False
        if blocked_pairs and st.snap.status not in {"completed", "returning"}:
            seq = [st.anchor_id, *st.orig_seq_after_anchor, st.depot_id]
            uses_blocked = any(a != b and (a, b) in blocked_pairs for a, b in zip(seq, seq[1:]))
        rem_orig, _ld, _ldur, _comp, _sch, late_orig = _eval_vehicle_sequence(
            state=st,
            ordered_free_ids=st.orig_seq_after_anchor,
            dm=dm,
            time_matrix=eval_time,
            has_tw=has_tw,
            windows=windows,
            services=services,
            dwell_seconds=request.dwell_seconds,
        )
        ev_lim_orig = _ev_remaining_usable_meters(st.snap, mode)
        exceeds_ev = (
            ev_lim_orig is not None
            and (st.snap.status != "at_depot" or bool(st.orig_seq_after_anchor))
            and rem_orig > ev_lim_orig
        )
        if late_orig:
            late_on_original.extend(late_orig)
        if not uses_blocked and not late_orig and not exceeds_ev:
            assignments[st.snap.vehicle_id] = list(st.orig_seq_after_anchor)
        else:
            needs_replan_states.append(st)

    # Solve only vehicles whose existing sequence became blocked or late!
    failed_statuses: dict[str, tuple[str, str]] = {}
    for st in needs_replan_states:
        status, ordered, detail = _solve_single_vehicle_open_path(
            state=st,
            dm=dm,
            time_matrix=eval_time,
            blocked_pairs=blocked_pairs,
            has_tw=has_tw,
            windows=windows,
            services=services,
            dwell_seconds=request.dwell_seconds,
            time_limit_seconds=request.time_limit_seconds,
        )
        if status == "feasible" and ordered is not None:
            assignments[st.snap.vehicle_id] = ordered
        else:
            failed_statuses[st.snap.vehicle_id] = (status, detail)

    # If an at_depot vehicle failed alone (blocked connection), try same-depot at_depot pooling.
    if failed_statuses:
        failed_depots = {
            st.depot_id
            for st in needs_replan_states
            if st.snap.vehicle_id in failed_statuses and st.snap.status == "at_depot"
        }
        if request.disruption_type == "blocked_connection" and failed_depots:
            for d_id in sorted(failed_depots):
                depot_at_depot = [
                    st for st in states if st.depot_id == d_id and st.snap.status == "at_depot"
                ]
                if len(depot_at_depot) < 2:
                    continue
                pool_status, pool_assign = _try_same_depot_at_depot_reassignment(
                    depot_states=depot_at_depot,
                    dm=dm,
                    instance=instance,
                    time_matrix=eval_time,
                    blocked_pairs=blocked_pairs,
                    has_tw=has_tw,
                    windows=windows,
                    services=services,
                    time_limit_seconds=request.time_limit_seconds,
                )
                if pool_status == "feasible" and pool_assign is not None:
                    for vid, seq in pool_assign.items():
                        assignments[vid] = seq
                        failed_statuses.pop(vid, None)
                elif pool_status == "solver_timeout":
                    for st in depot_at_depot:
                        if st.snap.vehicle_id in failed_statuses:
                            failed_statuses[st.snap.vehicle_id] = (
                                "solver_timeout",
                                f"Same-depot reassignment at {d_id} hit the {request.time_limit_seconds:.1f}s budget.",
                            )

    if failed_statuses:
        any_timeout = any(s == "solver_timeout" for s, _ in failed_statuses.values())
        failure_reason = "solver_timeout" if any_timeout else "proven_infeasible"
        details = [msg for _, msg in failed_statuses.values() if msg]
        unresolved = sorted(
            cid
            for st in states
            if st.snap.vehicle_id in failed_statuses
            for cid in st.snap.pending_customer_ids
        )
        recovery_options = (
            [
                "Increase the solver time limit and retry.",
                "Keep the prior simulation snapshot active.",
                "Re-optimize from the Route Optimizer if cargo has not departed.",
            ]
            if any_timeout
            else (
                [
                    "Keep the prior simulation snapshot active.",
                    "Unblock the directed connection or reduce/reroute the affected stop order.",
                    "In pre-dispatch planning, assign another depot or manual recovery carrier.",
                ]
                if request.disruption_type == "blocked_connection"
                else [
                    "Keep the prior simulation snapshot active.",
                    "Extend the affected customer delivery window(s) or reduce the delay.",
                    "Re-optimize from depot with additional fleet capacity before dispatch.",
                ]
            )
        )
        return SimulationDisruptionResponse(
            disruption_type=request.disruption_type,
            feasibility_status="no_feasible_solution_found",
            failure_reason=failure_reason,
            cargo_handling_mode=(
                "blocked_connection_infeasible"
                if request.disruption_type == "blocked_connection"
                else "traffic_delay_window_infeasible"
            ),
            elapsed_seconds_preserved=request.elapsed_seconds,
            snapshot_decision_clock_seconds=float(decision_clock_sec),
            previous_remaining_distance=raw_to_display_distance(prev_raw_total, mode),
            revised_remaining_distance=None,
            additional_distance=None,
            additional_travel_time_seconds=None,
            previous_completion_seconds=prev_max_comp,
            revised_completion_seconds=None,
            completion_time_delta_seconds=None,
            affected_customers=unresolved,
            reassigned_customers=[],
            manual_recovery_customers=unresolved,
            preserved_completed_customers=sorted(completed_all),
            changed_vehicles=[],
            changed_stops=[],
            blocked_edges=blocked_edges_payload,
            committed_legs_preserved=committed_legs_info,
            late_stops=late_on_original,
            delay_minutes_applied=delay_minutes_applied,
            time_window_checked=has_tw,
            route_unchanged=False,
            recovery_options=recovery_options,
            additional_vehicles_required=0,
            capacity_shortfall=0,
            revised_routes=[],
            distance_unit=unit,
            routing_source=dm.routing_source,
            source_label=source_label,
            matrix_id=dm.matrix_id,
            cost_basis_matched=True,
            savings_comparison_disabled=False,
            message=(
                (
                    f"Solver timed out before proving infeasibility: {' '.join(details)}"
                    if any_timeout
                    else f"Proven infeasible under current constraints: {' '.join(details)}"
                )
                + " Prior snapshot preserved; no partial plan returned."
            ),
            warnings=warnings,
        )

    # Mandatory independent post-solve validation!
    _validate_network_replan(
        request=request,
        states=states,
        assignments=assignments,
        blocked_pairs=blocked_pairs,
        dm=dm,
        time_matrix=eval_time,
        has_tw=has_tw,
        windows=windows,
        services=services,
        completed_set=seen_completed,
    )

    # Build exact revised routes & comparison metrics from the same decision point.
    revised_routes: list[RevisedActiveRoute] = []
    rev_raw_total = 0
    rev_completions: list[float] = []
    changed_vehicles: list[str] = []
    changed_stops: set[str] = set()
    reassigned_customers: list[str] = []
    orig_owner = {pid: st.snap.vehicle_id for st in states for pid in st.snap.pending_customer_ids}
    cust_map = {c.id: c for c in instance.customers}

    for st in states:
        free_out = assignments[st.snap.vehicle_id]
        full_pending = ([st.committed_stop_id] if st.committed_stop_id else []) + free_out
        raw_d, leg_disp, leg_durs, comp_s, schedules, _late = _eval_vehicle_sequence(
            state=st,
            ordered_free_ids=free_out,
            dm=dm,
            time_matrix=eval_time,
            has_tw=has_tw,
            windows=windows,
            services=services,
            dwell_seconds=request.dwell_seconds,
        )
        rev_raw_total += raw_d
        if comp_s is not None:
            rev_completions.append(comp_s)

        route_changed = free_out != st.orig_seq_after_anchor
        if route_changed:
            changed_vehicles.append(st.snap.vehicle_id)
            changed_stops.update(full_pending)
            changed_stops.update(st.snap.pending_customer_ids)
        for cid in full_pending:
            if orig_owner.get(cid) != st.snap.vehicle_id:
                reassigned_customers.append(cid)

        # Keep existing remaining_load for on-road trucks; update for at_depot pooled reassignment.
        veh_reassigned = st.snap.status == "at_depot" and set(full_pending) != set(st.snap.pending_customer_ids)
        load_after = (
            sum(cust_map[c].demand for c in full_pending)
            if veh_reassigned
            else st.snap.remaining_load
        )
        rem_dur_total = (
            max(0.0, comp_s - float(decision_clock_sec))
            if comp_s is not None
            else None
        )
        revised_routes.append(
            RevisedActiveRoute(
                leg_distances=leg_disp,
                leg_durations_seconds=leg_durs,
                vehicle_id=st.snap.vehicle_id,
                depot_id=st.depot_id,
                start_x=st.snap.current_x,
                start_y=st.snap.current_y,
                completed_stops_preserved=list(st.snap.completed_customer_ids),
                ordered_pending_stops=full_pending,
                remaining_distance=raw_to_display_distance(raw_d, mode),
                remaining_duration_seconds=rem_dur_total,
                remaining_load_after_pickup=load_after,
                committed_leg_from_id=st.committed_from_id,
                committed_leg_to_id=st.committed_to_id,
                committed_leg_remaining_distance=(
                    raw_to_display_distance(st.committed_dist_raw, mode)
                    if st.committed_to_id is not None
                    else None
                ),
                committed_leg_remaining_duration_seconds=(
                    float(st.committed_dur_sec)
                    if (st.committed_to_id is not None and eval_time is not None)
                    else None
                ),
                stop_schedules=schedules,
                previous_route_completion_seconds=prev_completions[st.snap.vehicle_id],
                route_completion_seconds=comp_s,
                route_changed=route_changed,
                projected_return_range_km=(
                    round(rem_total - raw_to_display_distance(raw_d, mode), 3)
                    if mode != "benchmark"
                    and (rem_total := _ev_remaining_total_km(st.snap)) is not None
                    else None
                ),
            )
        )

    add_raw = rev_raw_total - prev_raw_total
    scale = 1.0 if mode == "benchmark" else 1000.0
    add_display = round(add_raw / scale, 6)
    rev_max_comp = max(rev_completions) if rev_completions else None
    comp_delta = (
        round(rev_max_comp - prev_max_comp, 1)
        if (rev_max_comp is not None and prev_max_comp is not None)
        else None
    )
    route_unchanged = len(changed_vehicles) == 0

    if request.disruption_type == "blocked_connection":
        edge_label = ", ".join(f"{e['from_id']} → {e['to_id']}" for e in blocked_edges_payload)
        if route_unchanged:
            message = (
                f"Blocked connection ({edge_label}) does not affect the current remaining route order. "
                "Distance and completion time are unchanged."
            )
        else:
            message = (
                f"Simulated blocked connection ({edge_label}) replanned {len(changed_vehicles)} vehicle(s) "
                f"using hard arc prohibitions on matrix {dm.matrix_id}. "
                f"Completed deliveries ({len(completed_all)}) preserved."
            )
        cargo_mode = "blocked_connection_rerouted"
    else:
        edge_label = ", ".join(f"{e['from_id']} → {e['to_id']}" for e in blocked_edges_payload)
        if route_unchanged:
            message = (
                f"Simulated +{delay_minutes_applied:g} min delay on {edge_label} absorbed without "
                "violating time windows"
                if has_tw
                else f"Simulated +{delay_minutes_applied:g} min delay applied on {edge_label} (no time windows configured)"
            ) + "; distance remains the objective so the route order is unchanged."
        else:
            message = (
                f"Simulated +{delay_minutes_applied:g} min delay on {edge_label} caused time-window violation(s); "
                f"replanned {len(changed_vehicles)} vehicle(s) to meet all delivery windows."
            )
        cargo_mode = "traffic_delay_rechecked" if route_unchanged else "traffic_delay_rerouted"

    return SimulationDisruptionResponse(
        disruption_type=request.disruption_type,
        feasibility_status="feasible",
        failure_reason=None,
        cargo_handling_mode=cargo_mode,
        elapsed_seconds_preserved=request.elapsed_seconds,
        snapshot_decision_clock_seconds=float(decision_clock_sec),
        previous_remaining_distance=raw_to_display_distance(prev_raw_total, mode),
        revised_remaining_distance=raw_to_display_distance(rev_raw_total, mode),
        additional_distance=add_display,
        additional_travel_time_seconds=comp_delta,
        previous_completion_seconds=prev_max_comp,
        revised_completion_seconds=rev_max_comp,
        completion_time_delta_seconds=comp_delta,
        affected_customers=sorted(changed_stops) if changed_stops else [e["to_id"] for e in blocked_edges_payload if e["to_id"] in cust_map],
        reassigned_customers=sorted(reassigned_customers),
        manual_recovery_customers=[],
        preserved_completed_customers=sorted(completed_all),
        changed_vehicles=sorted(changed_vehicles),
        changed_stops=sorted(changed_stops),
        blocked_edges=blocked_edges_payload,
        committed_legs_preserved=committed_legs_info,
        late_stops=late_on_original if not route_unchanged else [],
        delay_minutes_applied=delay_minutes_applied,
        time_window_checked=has_tw,
        route_unchanged=route_unchanged,
        recovery_options=[],
        additional_vehicles_required=0,
        capacity_shortfall=0,
        revised_routes=revised_routes,
        distance_unit=unit,
        routing_source=dm.routing_source,
        source_label=source_label,
        matrix_id=dm.matrix_id,
        cost_basis_matched=True,
        savings_comparison_disabled=False,
        message=message,
        warnings=warnings,
    )
