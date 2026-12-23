"""Dataset registry, dataset validation summary, and export generation services."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.models import CandidateSolution, DistanceMode, PartialPlanSummary, RoutingInstance, ValidationResult
from app.schemas.responses import (
    DatasetSummary,
    DatasetValidationResponse,
    SampleDatasetInfo,
)
from app.services.data_validator import (
    DatasetValidationError,
    validate_nodes_and_capacity,
    validate_routing_instance,
)
from app.services.dataset_parser import parse_dataset
from app.services.distance_matrix import DistanceMatrix, compute_pair_distance
from app.services.metrics_service import (
    display_distance_unit,
    format_source_label,
    raw_to_display_distance,
)
from app.services.road_distance_service import resolve_road_distance_matrix
from app.services.solution_validator import validate_solution

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class RegisteredSample:
    """Allowlisted sample or benchmark dataset metadata."""

    name: str
    relative_path: str
    recommended_vehicle_capacity: int | None
    distance_mode: DistanceMode
    category: str
    description: str


SAMPLE_REGISTRY: dict[str, RegisteredSample] = {
    "small": RegisteredSample(
        name="small",
        relative_path="datasets/samples/small.csv",
        recommended_vehicle_capacity=50,
        distance_mode="planar_km",
        category="sample",
        description="2 depots, 10 customers clustered with 3 boundary customers (seed 42).",
    ),
    "medium": RegisteredSample(
        name="medium",
        relative_path="datasets/samples/medium.csv",
        recommended_vehicle_capacity=100,
        distance_mode="planar_km",
        category="sample",
        description="3 depots, 30 customers clustered with 8 boundary customers (seed 108).",
    ),
    "large": RegisteredSample(
        name="large",
        relative_path="datasets/samples/large.csv",
        recommended_vehicle_capacity=150,
        distance_mode="planar_km",
        category="sample",
        description="5 depots, 100 customers clustered with 24 boundary customers (seed 2025).",
    ),
    "time_windows": RegisteredSample(
        name="time_windows",
        relative_path="datasets/samples/time_windows.csv",
        recommended_vehicle_capacity=30,
        distance_mode="planar_km",
        category="sample",
        description="1 depot, 3 scheduled deliveries with waiting and five minutes of service per stop.",
    ),
    "blocked_leg_demo": RegisteredSample(
        name="blocked_leg_demo",
        relative_path="datasets/samples/blocked_leg_demo.csv",
        recommended_vehicle_capacity=40,
        distance_mode="planar_km",
        category="sample",
        description="1 depot, 3 deliveries demonstrating directed blocked connections and traffic-delay rerouting offline.",
    ),
    "boundary_test": RegisteredSample(
        name="boundary_test",
        relative_path="datasets/samples/boundary_test.csv",
        recommended_vehicle_capacity=2,
        distance_mode="planar_km",
        category="sample",
        description="2 depots, 4 linear boundary customers demonstrating cross-depot consolidation.",
    ),
    "SCAIL100_4312_01": RegisteredSample(
        name="SCAIL100_4312_01",
        relative_path="datasets/benchmark/SCAIL100_4312_01.vrp",
        recommended_vehicle_capacity=None,
        distance_mode="benchmark",
        category="benchmark",
        description="IFAC MIM 2025 SimMD multi-depot benchmark instance (EUC_2D floored units).",
    ),
    "bengaluru_demo": RegisteredSample(
        name="bengaluru_demo",
        relative_path="datasets/samples/bengaluru_demo.csv",
        recommended_vehicle_capacity=100,
        distance_mode="road_network",
        category="sample",
        description="Synthetic demo data (not live fleet records): 3 depots, 20 customers across Bengaluru (lat/lon, road_network).",
    ),
}


def compute_theoretical_minimum_trucks(total_demand: int, vehicle_capacity: int | None) -> int:
    """Return lower bound ceil(total_demand / vehicle_capacity), or 0 when undefined."""
    if total_demand <= 0 or vehicle_capacity is None or vehicle_capacity <= 0:
        return 0
    return math.ceil(total_demand / vehicle_capacity)


def build_dataset_summary(instance: RoutingInstance) -> DatasetSummary:
    """Compute normalized dataset summary statistics including lower-bound truck count."""
    total_demand = sum(c.demand for c in instance.customers)
    return DatasetSummary(
        name=instance.name,
        depot_count=len(instance.depots),
        customer_count=len(instance.customers),
        total_demand=total_demand,
        vehicle_capacity=instance.vehicle_capacity,
        distance_mode=instance.distance_mode,
        distance_unit=display_distance_unit(instance.distance_mode),
        theoretical_minimum_trucks=compute_theoretical_minimum_trucks(
            total_demand, instance.vehicle_capacity
        ),
    )


def list_registered_samples() -> list[SampleDatasetInfo]:
    """Load metadata for every allowlisted sample/benchmark dataset."""
    items: list[SampleDatasetInfo] = []
    for entry in SAMPLE_REGISTRY.values():
        path = REPO_ROOT / entry.relative_path
        instance = parse_dataset(
            path,
            vehicle_capacity=entry.recommended_vehicle_capacity,
            distance_mode=entry.distance_mode,
        )
        items.append(
            SampleDatasetInfo(
                name=entry.name,
                filename=path.name,
                category=entry.category,  # type: ignore[arg-type]
                depot_count=len(instance.depots),
                customer_count=len(instance.customers),
                total_demand=sum(c.demand for c in instance.customers),
                recommended_vehicle_capacity=instance.vehicle_capacity,
                distance_mode=instance.distance_mode,
                description=entry.description,
            )
        )
    return items


def load_registered_sample(name: str) -> RoutingInstance:
    """Load an allowlisted sample dataset by registered name."""
    entry = SAMPLE_REGISTRY.get(name)
    if entry is None:
        raise KeyError(
            f"Unknown sample dataset '{name}'. Available datasets: {', '.join(SAMPLE_REGISTRY)}."
        )
    path = REPO_ROOT / entry.relative_path
    return parse_dataset(
        path,
        vehicle_capacity=entry.recommended_vehicle_capacity,
        distance_mode=entry.distance_mode,
    )


def validate_dataset_payload(payload: dict[str, Any]) -> DatasetValidationResponse:
    """Validate a raw normalized dataset dictionary and return structured feedback."""
    raw_depots = payload.get("depots") or []
    raw_customers = payload.get("customers") or []
    raw_capacity = payload.get("vehicle_capacity")
    distance_mode = str(payload.get("distance_mode") or "planar_km").strip()

    errors: list[str] = []
    warnings: list[str] = []

    if distance_mode not in {"benchmark", "planar_km", "road_network"}:
        errors.append(
            f"Unsupported distance_mode '{distance_mode}'. Expected 'benchmark', 'planar_km', or 'road_network'."
        )

    if not isinstance(raw_depots, list):
        errors.append("'depots' must be a list of depot objects.")
        raw_depots = []
    if not isinstance(raw_customers, list):
        errors.append("'customers' must be a list of customer objects.")
        raw_customers = []

    # Compute raw best-effort counts & total demand for reporting even on failure
    best_effort_demand = 0
    for c in raw_customers:
        if isinstance(c, dict):
            val = c.get("demand")
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                best_effort_demand += val
            elif isinstance(val, str) and val.strip().isdigit():
                best_effort_demand += int(val.strip())

    parsed_capacity: int | None = None
    if isinstance(raw_capacity, int) and not isinstance(raw_capacity, bool):
        parsed_capacity = raw_capacity
    elif isinstance(raw_capacity, str) and raw_capacity.strip().lstrip("-").isdigit():
        parsed_capacity = int(raw_capacity.strip())

    if errors:
        return DatasetValidationResponse(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            depot_count=len(raw_depots),
            customer_count=len(raw_customers),
            total_demand=best_effort_demand,
            vehicle_capacity=parsed_capacity,
            theoretical_minimum_trucks=0,
        )

    try:
        depots, customers, capacity = validate_nodes_and_capacity(
            raw_depots, raw_customers, raw_capacity, distance_mode=distance_mode
        )
        instance = RoutingInstance(
            name=str(payload.get("name") or "validated_dataset").strip() or "validated_dataset",
            depots=depots,
            customers=customers,
            vehicle_capacity=capacity,
            distance_mode=distance_mode,  # type: ignore[arg-type]
        )
        validate_routing_instance(instance)
    except DatasetValidationError as exc:
        return DatasetValidationResponse(
            is_valid=False,
            errors=exc.errors,
            warnings=warnings,
            depot_count=len(raw_depots),
            customer_count=len(raw_customers),
            total_demand=best_effort_demand,
            vehicle_capacity=parsed_capacity,
            theoretical_minimum_trucks=0,
        )
    except ValueError as exc:
        return DatasetValidationResponse(
            is_valid=False,
            errors=[str(exc)],
            warnings=warnings,
            depot_count=len(raw_depots),
            customer_count=len(raw_customers),
            total_demand=best_effort_demand,
            vehicle_capacity=parsed_capacity,
            theoretical_minimum_trucks=0,
        )

    total_demand = sum(c.demand for c in instance.customers)
    min_trucks = compute_theoretical_minimum_trucks(total_demand, instance.vehicle_capacity)

    if any(c.demand == instance.vehicle_capacity for c in instance.customers):
        warnings.append(
            "One or more customers have demand equal to vehicle capacity and will require dedicated trucks."
        )
    if len(instance.customers) > 150:
        warnings.append(
            f"Dataset contains {len(instance.customers)} customers; consider increasing optimization time limit."
        )

    return DatasetValidationResponse(
        is_valid=True,
        errors=[],
        warnings=warnings,
        depot_count=len(instance.depots),
        customer_count=len(instance.customers),
        total_demand=total_demand,
        vehicle_capacity=instance.vehicle_capacity,
        theoretical_minimum_trucks=min_trucks,
    )


def machine_info() -> list[str]:
    """Report the host that ran the local solver without extra runtime packages."""
    import os
    import platform

    memory = "unavailable"
    try:
        if os.name == "nt":
            import ctypes
            # MEMORYSTATUSEX contains two DWORDs followed by seven DWORDLONGs.
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("values", ctypes.c_uint64 * 7)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                raise OSError("GlobalMemoryStatusEx failed")
            total, free = status.values[:2]
        else:
            page = os.sysconf("SC_PAGE_SIZE")
            total = page * os.sysconf("SC_PHYS_PAGES")
            free = page * os.sysconf("SC_AVPHYS_PAGES")
        memory = f"{total / 2**30:.2f} GiB physical, {free / 2**30:.2f} GiB available at export"
    except (OSError, AttributeError, ValueError):
        pass
    return [
        f"CPU:                  {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs",
        f"Memory:               {memory}",
    ]


def sanitize_export_filename(name: str, suffix: str) -> str:
    """Produce a safe ASCII download filename from an instance name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_") or "routeiq"
    if suffix == "sol":
        return f"sol__{cleaned}.txt"
    return f"{cleaned}_{suffix}"


def _resolve_export_dm(
    instance: RoutingInstance,
    dm: DistanceMatrix | None,
    allow_straight_line_fallback: bool,
) -> DistanceMatrix | None:
    if dm is not None:
        return dm
    if instance.distance_mode == "road_network":
        return resolve_road_distance_matrix(
            instance,
            allow_straight_line_fallback=allow_straight_line_fallback,
        )
    return None


def _require_valid_solution(
    instance: RoutingInstance,
    plan: CandidateSolution,
    *,
    dm: DistanceMatrix | None = None,
) -> ValidationResult:
    """Revalidate a plan against the original instance before allowing export."""
    validation = validate_solution(instance, plan, dm=dm)
    if not validation.is_valid:
        raise DatasetValidationError(
            [
                "Cannot export an invalid routing plan.",
                *validation.errors,
            ]
        )
    return validation


def export_routes_csv(
    instance: RoutingInstance,
    plan: CandidateSolution,
    *,
    dm: DistanceMatrix | None = None,
    allow_straight_line_fallback: bool = False,
    saved_validation: ValidationResult | None = None,
    partial_summary: PartialPlanSummary | None = None,
) -> str:
    """Revalidate a routing plan and serialize stop-level schedule rows as CSV."""
    resolved_dm = None if saved_validation else _resolve_export_dm(instance, dm, allow_straight_line_fallback)
    if not saved_validation:
        _require_valid_solution(instance, plan, dm=resolved_dm)
    unit = display_distance_unit(instance.distance_mode)
    is_geo = instance.distance_mode == "road_network"

    node_coords: dict[str, tuple[float, float]] = {
        depot.id: (depot.x, depot.y) for depot in instance.depots
    }
    node_names: dict[str, str] = {depot.id: depot.name or "" for depot in instance.depots}
    node_demands: dict[str, int] = {depot.id: 0 for depot in instance.depots}
    for customer in instance.customers:
        node_coords[customer.id] = (customer.x, customer.y)
        node_names[customer.id] = customer.name or ""
        node_demands[customer.id] = customer.demand

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    if is_geo:
        writer.writerow(
            [
                "vehicle_id",
                "depot_id",
                "stop_sequence",
                "node_id",
                "name",
                "latitude",
                "longitude",
                "demand",
                "remaining_load",
                "leg_distance",
                "cumulative_distance",
                "distance_unit",
                "leg_duration_seconds",
                "routing_source",
                "source_label",
                "matrix_id",
            ]
        )
    else:
        writer.writerow(
            [
                "vehicle_id",
                "depot_id",
                "stop_sequence",
                "node_id",
                "x",
                "y",
                "demand",
                "remaining_load",
                "leg_distance",
                "cumulative_distance",
                "distance_unit",
                "source_label",
                "matrix_id",
            ]
        )

    for route in plan.routes:
        remaining_load = route.total_load
        cumulative_raw = 0
        stops = route.ordered_stops

        for seq, node_id in enumerate(stops):
            x_val, y_val = node_coords[node_id]
            demand = node_demands[node_id]

            if seq == 0:
                leg_raw = 0
                leg_dur: float | str = 0.0 if (resolved_dm and resolved_dm.durations is not None) else ""
            else:
                prev_id = stops[seq - 1]
                if saved_validation and is_geo:
                    leg_raw = round(route.leg_distances[seq - 1] * 1000)
                    leg_dur = route.leg_durations_seconds[seq - 1] if route.leg_durations_seconds else ""
                elif resolved_dm is not None:
                    leg_raw = resolved_dm.get_distance(prev_id, node_id)
                    dur_val = resolved_dm.get_duration(prev_id, node_id)
                    leg_dur = dur_val if dur_val is not None else ""
                else:
                    leg_raw = compute_pair_distance(*node_coords[prev_id], x_val, y_val, instance.distance_mode)
                    leg_dur = ""
                cumulative_raw += leg_raw
                remaining_load = max(0, remaining_load - demand)

            export_src = resolved_dm.routing_source if resolved_dm else plan.routing_source
            export_label = format_source_label(
                instance.distance_mode, export_src, export_src == "haversine_fallback"
            )
            export_matrix_id = resolved_dm.matrix_id if resolved_dm else (plan.matrix_id or "")
            if is_geo:
                writer.writerow(
                    [
                        route.vehicle_id,
                        route.depot_id,
                        seq,
                        node_id,
                        node_names[node_id],
                        y_val,
                        x_val,
                        demand,
                        remaining_load,
                        raw_to_display_distance(leg_raw, instance.distance_mode),
                        raw_to_display_distance(cumulative_raw, instance.distance_mode),
                        unit,
                        leg_dur,
                        export_src or "",
                        export_label,
                        export_matrix_id,
                    ]
                )
            else:
                writer.writerow(
                    [
                        route.vehicle_id,
                        route.depot_id,
                        seq,
                        node_id,
                        x_val,
                        y_val,
                        demand,
                        remaining_load,
                        raw_to_display_distance(leg_raw, instance.distance_mode),
                        raw_to_display_distance(cumulative_raw, instance.distance_mode),
                        unit,
                        export_label,
                        export_matrix_id,
                    ]
                )

    if partial_summary and partial_summary.unassigned_orders:
        for order in partial_summary.unassigned_orders:
            note = f"UNASSIGNED ({order.priority}): {order.reason}"
            if is_geo:
                writer.writerow(
                    ["UNASSIGNED", "", "", order.id, order.name or "", "", "", order.demand, "", "", "", unit, "", "", note, plan.matrix_id or ""]
                )
            else:
                writer.writerow(
                    ["UNASSIGNED", "", "", order.id, "", "", order.demand, "", "", "", unit, note, plan.matrix_id or ""]
                )

    return buffer.getvalue()


def export_solution_text(
    instance: RoutingInstance,
    plan: CandidateSolution,
    *,
    execution_time_ms: float | None = None,
    dm: DistanceMatrix | None = None,
    allow_straight_line_fallback: bool = False,
    saved_validation: ValidationResult | None = None,
    partial_summary: PartialPlanSummary | None = None,
) -> str:
    """Revalidate a routing plan and render a readable plaintext solution report."""
    resolved_dm = None if saved_validation else _resolve_export_dm(instance, dm, allow_straight_line_fallback)
    validation = saved_validation or _require_valid_solution(instance, plan, dm=resolved_dm)
    unit = display_distance_unit(instance.distance_mode)
    exec_label = f"{execution_time_ms:.2f} ms" if execution_time_ms is not None else "N/A"
    routing_source = resolved_dm.routing_source if resolved_dm else plan.routing_source
    source_label = format_source_label(
        instance.distance_mode, routing_source, routing_source == "haversine_fallback"
    )
    matrix_id = resolved_dm.matrix_id if resolved_dm else (plan.matrix_id or "N/A")

    lines: list[str] = [
        "RouteIQ - Multi-Depot CVRP Solution Report",
        "=" * 46,
        f"Dataset Name:         {instance.name}",
        f"Distance Mode:        {instance.distance_mode}",
        f"Distance Unit:        {unit}",
        f"Source Label:         {source_label}",
        f"Matrix ID:            {matrix_id}",
        *(
            [f"Routing Source:       {routing_source}"]
            if instance.distance_mode == "road_network" and routing_source
            else []
        ),
        f"Algorithm:            {plan.algorithm}",
        ("Vehicle Capacity:     per truck (see routes)" if any(
            r.capacity and r.capacity != instance.vehicle_capacity for r in plan.routes
        ) else f"Vehicle Capacity:     {instance.vehicle_capacity}"),
        f"Total Trucks Used:    {plan.total_trucks}",
        f"Total Load Served:    {plan.total_demand}",
        f"Total Distance:       {plan.total_distance} {unit}",
        *(
            [f"Est. Driving Time:    {plan.total_duration_seconds / 60.0:.1f} min (no live traffic)"]
            if plan.total_duration_seconds is not None
            else []
        ),
        f"Fleet Utilization:    {plan.fleet_utilization_percentage:.2f}%",
        f"Computation Time:     {exec_label}",
        *machine_info(),
        "",
        "Routes",
        "-" * 46,
    ]

    for route in plan.routes:
        stop_chain = " -> ".join(route.ordered_stops)
        legs_text = ", ".join(f"{leg}" for leg in route.leg_distances)
        lines.extend(
            [
                f"Vehicle {route.vehicle_id} (Depot: {route.depot_id})",
                f"  Stops:       {stop_chain}",
                f"  Load:        {route.total_load} / {route.capacity or instance.vehicle_capacity} "
                f"(Remaining: {route.remaining_capacity}, Utilization: {route.utilization_percentage:.2f}%)",
                f"  Distance:    {route.total_distance} {unit}",
                f"  Leg Dist:    [{legs_text}] {unit}",
                *(
                    [
                        f"  EV Range:    distance-budget {route.available_range_km} km "
                        f"(reserve {route.reserve_range_km} km, usable {route.usable_range_km} km, "
                        f"projected return {route.projected_return_range_km} km; diesel fuel N/A)"
                    ]
                    if route.powertrain == "ev" and route.available_range_km is not None
                    else []
                ),
                "",
            ]
        )

    lines.extend(
        [
            "Validation Summary",
            "-" * 46,
            f"Status:               {'VALID (PARTIAL PLAN)' if (validation.is_valid and partial_summary) else 'VALID' if validation.is_valid else 'INVALID'}",
            f"Constraint Violations:{validation.violation_count}",
            f"Demand Verification:  {validation.actual_total_demand} / {validation.expected_total_demand}",
            "",
        ]
    )

    if partial_summary is not None:
        lines.extend(
            [
                "Partial Dispatch Summary (No false savings vs full demand)",
                "-" * 46,
                f"Served Orders:        {partial_summary.served_customer_count} / {partial_summary.total_customer_count}",
                f"Unmet Demand:         {partial_summary.unmet_demand} units",
                f"Mandatory Served:     {partial_summary.mandatory_served} / {partial_summary.mandatory_total}",
                f"High Served:          {partial_summary.high_served} / {partial_summary.high_total}",
                f"Standard Served:      {partial_summary.standard_served} / {partial_summary.standard_total}",
                f"Weight Mode:          {partial_summary.weight_mode}",
                f"Solver Penalty Units: {partial_summary.solver_penalty_cost if partial_summary.solver_penalty_cost is not None else 'N/A'} (NOT physical distance)",
                "Unassigned Orders:",
            ]
        )
        for o in partial_summary.unassigned_orders:
            lines.append(f"  - {o.id} [{o.priority}] demand={o.demand}: {o.reason}")
        lines.append("")

    return "\n".join(lines)
