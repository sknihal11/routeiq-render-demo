"""Dataset parsers for CSV and VRP (including MIM 2025 SimMD format) files."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

from app.models import DistanceMode, RoutingInstance
from pydantic import ValidationError
from app.services.data_validator import (
    DatasetValidationError,
    REQUIRED_CSV_COLUMNS,
    REQUIRED_GEO_CSV_COLUMNS,
    parse_finite_coordinate,
    parse_integer,
    validate_file_format,
    validate_nodes_and_capacity,
    validate_not_empty,
    validate_required_columns,
)

SUPPORTED_VRP_EDGE_WEIGHT_TYPES: frozenset[str] = frozenset({"EUC_2D"})
VRP_SECTION_NAMES: frozenset[str] = frozenset(
    {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}
)


def parse_csv_content(
    content: str,
    *,
    vehicle_capacity: int,
    name: str = "csv_dataset",
    distance_mode: DistanceMode | None = None,
) -> RoutingInstance:
    """Parse a RouteIQ Cartesian or geographic CSV dataset string into a RoutingInstance.

    Supported formats:
    - Cartesian: ``id,kind,x,y,demand`` (optional ``name``) for ``planar_km`` / ``benchmark``.
    - Geographic: ``id,kind,name,latitude,longitude,demand`` (``name`` optional) for ``road_network``.
    """
    validate_not_empty(content, source_name=name)

    reader = csv.reader(io.StringIO(content.lstrip("\ufeff")))
    header: list[str] | None = None
    first_data_row_index = 0

    for line_number, row in enumerate(reader, start=1):
        if not row or all(not cell.strip() for cell in row):
            continue
        header = row
        first_data_row_index = line_number
        break

    if not header:
        raise DatasetValidationError(
            "CSV dataset is empty or missing header row. "
            f"Required columns: {', '.join(REQUIRED_CSV_COLUMNS)} "
            f"(or geographic: {', '.join(REQUIRED_GEO_CSV_COLUMNS)})."
        )

    normalized_preview = [col.strip().lower() if col is not None else "" for col in header]
    is_geo_csv = "latitude" in normalized_preview or "longitude" in normalized_preview

    required_cols = REQUIRED_GEO_CSV_COLUMNS if is_geo_csv else REQUIRED_CSV_COLUMNS
    normalized_headers = validate_required_columns(header, required_cols)
    col_index = {col: idx for idx, col in enumerate(normalized_headers)}

    if is_geo_csv:
        if distance_mode in {"planar_km", "benchmark"}:
            raise DatasetValidationError(
                f"Geographic CSV columns (latitude, longitude) cannot be used with distance_mode='{distance_mode}'. "
                "Use distance_mode='road_network'."
            )
        resolved_mode: DistanceMode = "road_network"
    else:
        if distance_mode == "road_network":
            raise DatasetValidationError(
                "Cartesian CSV columns (x, y) cannot be interpreted as latitude/longitude for "
                "distance_mode='road_network'. Upload a CSV with latitude and longitude columns."
            )
        resolved_mode = distance_mode or "planar_km"

    raw_depots: list[dict[str, Any]] = []
    raw_customers: list[dict[str, Any]] = []
    row_errors: list[str] = []
    data_row_count = 0

    for offset, row in enumerate(reader, start=1):
        line_number = first_data_row_index + offset
        if not row or all(not cell.strip() for cell in row):
            continue

        data_row_count += 1
        if len(row) != len(normalized_headers):
            row_errors.append(
                f"CSV row {line_number} is malformed: expected {len(normalized_headers)} "
                f"columns, found {len(row)}."
            )
            continue

        node_id = row[col_index["id"]].strip()
        kind = row[col_index["kind"]].strip().lower()
        name_val = row[col_index["name"]].strip() if "name" in col_index else ""
        if is_geo_csv:
            x_raw = row[col_index["longitude"]].strip()
            y_raw = row[col_index["latitude"]].strip()
        else:
            x_raw = row[col_index["x"]].strip()
            y_raw = row[col_index["y"]].strip()
        demand_raw = row[col_index["demand"]].strip()

        record_ref = f"CSV row {line_number}" + (f" (id='{node_id}')" if node_id else "")
        if not node_id:
            row_errors.append(f"Missing node ID at CSV row {line_number}.")
            continue

        record = {
            "id": node_id,
            "name": name_val or None,
            "x": x_raw,
            "y": y_raw,
            "demand": demand_raw,
            "source": record_ref,
        }

        fields = ("operating_hours_start", "operating_hours_end") if kind == "depot" else (
            "delivery_window_start", "delivery_window_end", "service_duration_minutes"
        )
        for field in fields:
            if field in col_index and (value := row[col_index[field]].strip()):
                if resolved_mode == "benchmark":
                    row_errors.append(f"{record_ref}: time windows require a physical distance mode.")
                else:
                    record[field] = parse_integer(value, field_name=field, record_label=record_ref)
        if kind == "depot":
            raw_depots.append(record)
        elif kind == "customer":
            raw_customers.append(record)
        else:
            row_errors.append(
                f"Invalid kind '{kind or '<empty>'}' at {record_ref}: "
                "expected 'depot' or 'customer'."
            )

    if data_row_count == 0:
        raise DatasetValidationError(
            f"CSV dataset '{name}' contains a header row but no data records."
        )

    if row_errors:
        raise DatasetValidationError(row_errors)

    depots, customers, capacity = validate_nodes_and_capacity(
        raw_depots,
        raw_customers,
        vehicle_capacity,
        distance_mode=resolved_mode,
    )

    # Revalidate optional schedule data rather than silently dropping CSV columns.
    try:
        for nodes, rows in ((depots, raw_depots), (customers, raw_customers)):
            for idx, (node, raw) in enumerate(zip(nodes, rows)):
                supplied = {k: raw[k] for k in type(node).model_fields if k in raw}
                for key in ("x", "y", "demand", "name", "id"):
                    supplied.pop(key, None)
                if supplied:
                    nodes[idx] = type(node).model_validate({**node.model_dump(), **supplied})
    except ValidationError as exc:
        raise DatasetValidationError(str(exc)) from exc
    return RoutingInstance(
        name=name,
        depots=depots,
        customers=customers,
        vehicle_capacity=capacity,
        distance_mode=resolved_mode,
    )


def parse_csv_file(
    file_path: str | Path,
    *,
    vehicle_capacity: int,
    name: str | None = None,
    distance_mode: DistanceMode | None = None,
) -> RoutingInstance:
    """Read and parse a CSV file from disk."""
    path = Path(file_path)
    extension = validate_file_format(path)
    if extension != ".csv":
        raise DatasetValidationError(
            f"Expected a .csv file, got '{extension}' for '{path.name}'."
        )
    content = path.read_text(encoding="utf-8")
    return parse_csv_content(
        content,
        vehicle_capacity=vehicle_capacity,
        name=name or path.stem,
        distance_mode=distance_mode,
    )


def parse_vrp_content(
    content: str,
    *,
    name: str | None = None,
    vehicle_capacity: int | None = None,
    distance_mode: DistanceMode = "benchmark",
) -> RoutingInstance:
    """Parse a TSPLIB/CVRPLIB or SimMD (MIM 2025) VRP dataset string.

    Supports:
    - Headers: NAME, DIMENSION/DIMENSIONS, CAPACITY, EDGE_WEIGHT_TYPE (plus optional COMMENT, TYPE, DEPOTS)
    - Sections: NODE_COORD_SECTION, DEMAND_SECTION, DEPOT_SECTION, EOF
    - Both classic TSPLIB DEPOT_SECTION lines (`<id>`) and SimMD lines (`<id> <x> <y>`)
    """
    validate_not_empty(content, source_name=name or "vrp_dataset")

    headers: dict[str, str] = {}
    node_coords: dict[str, tuple[float, float]] = {}
    demands: dict[str, Any] = {}
    depot_entries: list[tuple[str, tuple[float, float] | None, int]] = []
    depot_id_set: set[str] = set()
    errors: list[str] = []

    current_section: str | None = None
    saw_eof = False
    saw_sections: set[str] = set()

    for line_number, raw_line in enumerate(content.lstrip("\ufeff").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        upper_line = line.upper()
        if upper_line == "EOF":
            saw_eof = True
            break

        if upper_line in VRP_SECTION_NAMES:
            current_section = upper_line
            saw_sections.add(upper_line)
            continue

        if current_section is None:
            if ":" not in line:
                errors.append(
                    f"VRP line {line_number}: unexpected header line '{line}' (expected 'KEY: VALUE')."
                )
                continue
            key, value = line.split(":", 1)
            normalized_key = key.strip().upper()
            headers[normalized_key] = value.strip()
            continue

        tokens = line.split()

        if current_section == "NODE_COORD_SECTION":
            if len(tokens) != 3:
                errors.append(
                    f"NODE_COORD_SECTION line {line_number}: expected '<id> <x> <y>', got '{line}'."
                )
                continue
            node_id, x_raw, y_raw = tokens
            if node_id in node_coords:
                errors.append(
                    f"Duplicate node ID '{node_id}' in NODE_COORD_SECTION (line {line_number})."
                )
                continue
            try:
                x_val = parse_finite_coordinate(
                    x_raw, field_name="x", record_label=f"node '{node_id}' (line {line_number})"
                )
                y_val = parse_finite_coordinate(
                    y_raw, field_name="y", record_label=f"node '{node_id}' (line {line_number})"
                )
                node_coords[node_id] = (x_val, y_val)
            except DatasetValidationError as exc:
                errors.extend(exc.errors)

        elif current_section == "DEMAND_SECTION":
            if len(tokens) != 2:
                errors.append(
                    f"DEMAND_SECTION line {line_number}: expected '<id> <demand>', got '{line}'."
                )
                continue
            node_id, demand_raw = tokens
            if node_id in demands:
                errors.append(
                    f"Duplicate node ID '{node_id}' in DEMAND_SECTION (line {line_number})."
                )
                continue
            demands[node_id] = demand_raw

        elif current_section == "DEPOT_SECTION":
            if tokens[0] == "-1":
                current_section = None
                continue
            if len(tokens) == 1:
                depot_id = tokens[0]
                inline_coords: tuple[float, float] | None = None
            elif len(tokens) == 3:
                depot_id, x_raw, y_raw = tokens
                try:
                    dx = parse_finite_coordinate(
                        x_raw,
                        field_name="x",
                        record_label=f"depot '{depot_id}' in DEPOT_SECTION (line {line_number})",
                    )
                    dy = parse_finite_coordinate(
                        y_raw,
                        field_name="y",
                        record_label=f"depot '{depot_id}' in DEPOT_SECTION (line {line_number})",
                    )
                    inline_coords = (dx, dy)
                except DatasetValidationError as exc:
                    errors.extend(exc.errors)
                    continue
            else:
                errors.append(
                    f"DEPOT_SECTION line {line_number}: expected '<id>' or '<id> <x> <y>', got '{line}'."
                )
                continue

            if depot_id in depot_id_set:
                errors.append(
                    f"Duplicate node ID '{depot_id}' in DEPOT_SECTION (line {line_number})."
                )
                continue
            depot_id_set.add(depot_id)
            depot_entries.append((depot_id, inline_coords, line_number))

    missing_sections = [sec for sec in VRP_SECTION_NAMES if sec not in saw_sections]
    if missing_sections:
        errors.append(
            f"Missing required VRP section(s): {', '.join(sorted(missing_sections))}."
        )

    # Validate supported EDGE_WEIGHT_TYPE if specified
    edge_weight_type = headers.get("EDGE_WEIGHT_TYPE", "").upper()
    if edge_weight_type and edge_weight_type not in SUPPORTED_VRP_EDGE_WEIGHT_TYPES:
        supported = ", ".join(sorted(SUPPORTED_VRP_EDGE_WEIGHT_TYPES))
        errors.append(
            f"Unsupported EDGE_WEIGHT_TYPE '{edge_weight_type}'. Supported: {supported}."
        )

    # Validate CAPACITY header / override
    raw_capacity: Any = vehicle_capacity if vehicle_capacity is not None else headers.get("CAPACITY")
    if raw_capacity is None:
        errors.append("VRP dataset is missing required header 'CAPACITY'.")

    # Validate DIMENSION / DIMENSIONS if provided
    dim_header = headers.get("DIMENSION") or headers.get("DIMENSIONS")
    expected_dimension: int | None = None
    if dim_header is not None:
        try:
            expected_dimension = parse_integer(
                dim_header, field_name="DIMENSION", record_label="VRP header"
            )
            if expected_dimension <= 0:
                errors.append(
                    f"VRP header DIMENSION must be a positive integer, got {expected_dimension}."
                )
                expected_dimension = None
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

    # Validate DEPOTS header count if provided
    expected_depots: int | None = None
    if "DEPOTS" in headers:
        try:
            expected_depots = parse_integer(
                headers["DEPOTS"], field_name="DEPOTS", record_label="VRP header"
            )
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

    if not saw_eof:
        errors.append("VRP dataset is missing 'EOF' terminator.")

    if errors:
        raise DatasetValidationError(errors)

    raw_depots: list[dict[str, Any]] = []
    raw_customers: list[dict[str, Any]] = []
    cross_errors: list[str] = []

    for depot_id, inline_coords, line_number in depot_entries:
        if depot_id in node_coords:
            nx, ny = node_coords[depot_id]
            if inline_coords is not None:
                dx, dy = inline_coords
                if not (math.isclose(dx, nx, abs_tol=1e-9) and math.isclose(dy, ny, abs_tol=1e-9)):
                    cross_errors.append(
                        f"Depot '{depot_id}' coordinates in DEPOT_SECTION ({dx}, {dy}) do not match "
                        f"NODE_COORD_SECTION ({nx}, {ny})."
                    )
                    continue
            coords = (nx, ny)
        elif inline_coords is not None:
            coords = inline_coords
            node_coords[depot_id] = inline_coords
        else:
            cross_errors.append(
                f"Depot '{depot_id}' listed in DEPOT_SECTION (line {line_number}) "
                "is missing from NODE_COORD_SECTION."
            )
            continue

        raw_depots.append(
            {
                "id": depot_id,
                "x": coords[0],
                "y": coords[1],
                "demand": demands.get(depot_id, 0),
                "source": f"DEPOT_SECTION line {line_number}",
            }
        )

    # Check for orphan demand entries referencing unknown nodes
    for node_id in demands:
        if node_id not in node_coords:
            cross_errors.append(
                f"Node '{node_id}' in DEMAND_SECTION is missing from NODE_COORD_SECTION."
            )

    for node_id, (x_val, y_val) in node_coords.items():
        if node_id in depot_id_set:
            continue
        if node_id not in demands:
            cross_errors.append(
                f"Customer '{node_id}' in NODE_COORD_SECTION is missing from DEMAND_SECTION."
            )
            continue
        raw_customers.append(
            {
                "id": node_id,
                "x": x_val,
                "y": y_val,
                "demand": demands[node_id],
                "source": "NODE_COORD_SECTION",
            }
        )

    if expected_dimension is not None and len(node_coords) != expected_dimension:
        cross_errors.append(
            f"VRP DIMENSION mismatch: header specifies {expected_dimension} nodes, "
            f"but parsed {len(node_coords)} nodes."
        )

    if expected_depots is not None and len(raw_depots) != expected_depots:
        cross_errors.append(
            f"VRP DEPOTS mismatch: header specifies {expected_depots} depots, "
            f"but parsed {len(raw_depots)} depots."
        )

    if cross_errors:
        raise DatasetValidationError(cross_errors)

    depots, customers, capacity = validate_nodes_and_capacity(
        raw_depots,
        raw_customers,
        raw_capacity,
    )

    instance_name = name or headers.get("NAME") or "vrp_dataset"
    return RoutingInstance(
        name=instance_name,
        depots=depots,
        customers=customers,
        vehicle_capacity=capacity,
        distance_mode=distance_mode,
    )


def parse_vrp_file(
    file_path: str | Path,
    *,
    name: str | None = None,
    vehicle_capacity: int | None = None,
    distance_mode: DistanceMode = "benchmark",
) -> RoutingInstance:
    """Read and parse a VRP file from disk."""
    path = Path(file_path)
    extension = validate_file_format(path)
    if extension != ".vrp":
        raise DatasetValidationError(
            f"Expected a .vrp file, got '{extension}' for '{path.name}'."
        )
    content = path.read_text(encoding="utf-8")
    return parse_vrp_content(
        content,
        name=name or None,
        vehicle_capacity=vehicle_capacity,
        distance_mode=distance_mode,
    )


def parse_dataset(
    file_path: str | Path,
    *,
    vehicle_capacity: int | None = None,
    distance_mode: DistanceMode | None = None,
) -> RoutingInstance:
    """Parse a supported dataset file (.csv or .vrp) into a RoutingInstance."""
    path = Path(file_path)
    extension = validate_file_format(path)

    if extension == ".csv":
        if vehicle_capacity is None:
            raise DatasetValidationError(
                f"Vehicle capacity must be supplied separately when parsing CSV file '{path.name}'."
            )
        return parse_csv_file(
            path,
            vehicle_capacity=vehicle_capacity,
            distance_mode=distance_mode,
        )

    if distance_mode == "road_network":
        raise DatasetValidationError(
            f"VRP benchmark file '{path.name}' cannot be interpreted as geographic road_network coordinates."
        )

    return parse_vrp_file(
        path,
        vehicle_capacity=vehicle_capacity,
        distance_mode=distance_mode or "benchmark",
    )
