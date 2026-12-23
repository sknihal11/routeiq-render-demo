"""Reusable validation routines for RouteIQ datasets and domain models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.models import Customer, Depot, RoutingInstance

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".vrp"})
REQUIRED_CSV_COLUMNS: tuple[str, ...] = ("id", "kind", "x", "y", "demand")
REQUIRED_GEO_CSV_COLUMNS: tuple[str, ...] = ("id", "kind", "latitude", "longitude", "demand")


class DatasetValidationError(ValueError):
    """Raised when a dataset fails format or data-integrity validation."""

    def __init__(self, errors: str | Sequence[str]) -> None:
        if isinstance(errors, str):
            self.errors: list[str] = [errors]
        else:
            self.errors = list(errors)
        message = "; ".join(self.errors) if self.errors else "Dataset validation failed."
        super().__init__(message)


def validate_file_format(filename_or_path: str | Path) -> str:
    """Ensure the dataset extension is supported (.csv or .vrp)."""
    path = Path(filename_or_path)
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DatasetValidationError(
            f"Unsupported dataset format '{extension or '<none>'}' for file '{path.name}'. "
            f"Supported formats: {supported}."
        )
    return extension


def validate_not_empty(content: str, source_name: str = "dataset") -> None:
    """Ensure the raw dataset text is not empty or whitespace-only."""
    if not content or not content.strip():
        raise DatasetValidationError(f"Dataset '{source_name}' is empty.")


def validate_required_columns(
    fieldnames: Sequence[str] | None,
    required_columns: Sequence[str] = REQUIRED_CSV_COLUMNS,
) -> list[str]:
    """Validate that required CSV headers exist and return normalized names."""
    if not fieldnames:
        raise DatasetValidationError(
            "CSV dataset is empty or missing header row. "
            f"Required columns: {', '.join(required_columns)}."
        )

    normalized = [col.strip().lower() if col is not None else "" for col in fieldnames]
    missing = [col for col in required_columns if col not in normalized]
    if missing:
        raise DatasetValidationError(
            f"Missing required CSV column(s): {', '.join(missing)}. "
            f"Found columns: {', '.join(c or '<empty>' for c in normalized)}."
        )

    duplicates = sorted({col for col in normalized if col and normalized.count(col) > 1})
    if duplicates:
        raise DatasetValidationError(
            f"Duplicate CSV column header(s): {', '.join(duplicates)}."
        )

    return normalized


def parse_finite_coordinate(value: Any, *, field_name: str, record_label: str) -> float:
    """Parse and validate a finite numeric coordinate."""
    if isinstance(value, bool):
        raise DatasetValidationError(
            f"Invalid {field_name} coordinate for {record_label}: boolean value {value!r} is not allowed."
        )
    text = str(value).strip() if value is not None else ""
    if not text:
        raise DatasetValidationError(
            f"Missing {field_name} coordinate for {record_label}."
        )
    try:
        coord = float(text)
    except ValueError as exc:
        raise DatasetValidationError(
            f"Invalid {field_name} coordinate '{text}' for {record_label}: expected a finite number."
        ) from exc

    if not math.isfinite(coord):
        raise DatasetValidationError(
            f"Invalid {field_name} coordinate '{text}' for {record_label}: value must be finite (not NaN or infinity)."
        )
    return coord


def parse_integer(value: Any, *, field_name: str, record_label: str) -> int:
    """Parse a strict integer value (rejects floats with decimals, booleans, blanks)."""
    if isinstance(value, bool):
        raise DatasetValidationError(
            f"Invalid {field_name} for {record_label}: boolean value {value!r} is not allowed."
        )
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        raise DatasetValidationError(
            f"Invalid {field_name} '{value}' for {record_label}: expected an integer."
        )

    text = str(value).strip() if value is not None else ""
    if not text:
        raise DatasetValidationError(
            f"Missing {field_name} for {record_label}."
        )
    try:
        return int(text)
    except ValueError as exc:
        raise DatasetValidationError(
            f"Invalid {field_name} '{text}' for {record_label}: expected an integer."
        ) from exc


def validate_vehicle_capacity(vehicle_capacity: Any) -> int:
    """Validate that vehicle capacity is a strictly positive integer."""
    if vehicle_capacity is None:
        raise DatasetValidationError(
            "Vehicle capacity must be provided and must be a positive integer."
        )
    capacity = parse_integer(
        vehicle_capacity,
        field_name="vehicle capacity",
        record_label="dataset configuration",
    )
    if capacity <= 0:
        raise DatasetValidationError(
            f"Vehicle capacity must be a positive integer (> 0), got {capacity}."
        )
    return capacity


def validate_depot_demand(value: Any, *, record_label: str) -> int:
    """Validate that a depot's demand is exactly zero."""
    demand = parse_integer(value, field_name="demand", record_label=record_label)
    if demand != 0:
        raise DatasetValidationError(
            f"Depot demand must be 0 for {record_label}, got {demand}."
        )
    return 0


def validate_customer_demand(value: Any, *, record_label: str) -> int:
    """Validate that a customer's demand is a strictly positive integer."""
    demand = parse_integer(value, field_name="demand", record_label=record_label)
    if demand <= 0:
        raise DatasetValidationError(
            f"Customer demand must be a positive integer (> 0) for {record_label}, got {demand}."
        )
    return demand


def validate_unique_node_ids(
    depots: Sequence[Depot],
    customers: Sequence[Customer],
) -> list[str]:
    """Return error messages for any duplicate node IDs across depots and customers."""
    errors: list[str] = []
    seen: dict[str, str] = {}

    for depot in depots:
        if depot.id in seen:
            errors.append(
                f"Duplicate node ID '{depot.id}': already declared as {seen[depot.id]}."
            )
        else:
            seen[depot.id] = "depot"

    for customer in customers:
        if customer.id in seen:
            errors.append(
                f"Duplicate node ID '{customer.id}': already declared as {seen[customer.id]}."
            )
        else:
            seen[customer.id] = "customer"

    return errors


def validate_capacity_constraints(
    customers: Sequence[Customer],
    vehicle_capacity: int,
) -> list[str]:
    """Return error messages for customers whose demand exceeds vehicle capacity."""
    errors: list[str] = []
    for customer in customers:
        if customer.demand > vehicle_capacity:
            errors.append(
                f"Customer '{customer.id}' demand ({customer.demand}) exceeds "
                f"vehicle capacity ({vehicle_capacity})."
            )
    return errors


def validate_lat_lon_bounds(
    *,
    latitude: float,
    longitude: float,
    record_label: str,
) -> list[str]:
    """Validate geographic coordinate ranges (latitude [-90, 90], longitude [-180, 180])."""
    errors: list[str] = []
    if not (-90.0 <= latitude <= 90.0):
        errors.append(
            f"Invalid latitude ({latitude}) for {record_label}: must be between -90 and 90."
        )
    if not (-180.0 <= longitude <= 180.0):
        errors.append(
            f"Invalid longitude ({longitude}) for {record_label}: must be between -180 and 180."
        )
    return errors


def validate_nodes_and_capacity(
    raw_depots: Sequence[dict[str, Any]],
    raw_customers: Sequence[dict[str, Any]],
    vehicle_capacity: Any,
    *,
    distance_mode: str | None = None,
) -> tuple[list[Depot], list[Customer], int]:
    """Validate raw depot/customer dicts and capacity, returning typed models.

    Collects all validation issues so callers receive complete, record-specific feedback.
    """
    errors: list[str] = []
    depots: list[Depot] = []
    customers: list[Customer] = []
    seen_ids: dict[str, str] = {}

    validated_capacity: int | None = None
    try:
        validated_capacity = validate_vehicle_capacity(vehicle_capacity)
    except DatasetValidationError as exc:
        errors.extend(exc.errors)

    for idx, raw in enumerate(raw_depots, start=1):
        raw_id = str(raw.get("id", "")).strip()
        record_label = f"depot '{raw_id}'" if raw_id else f"depot row #{idx}"
        if not raw_id:
            errors.append(f"Missing node ID for {record_label}.")
            continue

        if raw_id in seen_ids:
            errors.append(
                f"Duplicate node ID '{raw_id}' ({raw.get('source', record_label)}): "
                f"already defined as {seen_ids[raw_id]}."
            )
        else:
            seen_ids[raw_id] = f"depot ({raw.get('source', record_label)})"

        x_val: float | None = None
        y_val: float | None = None
        demand_val: int | None = None

        try:
            x_val = parse_finite_coordinate(raw.get("x"), field_name="x", record_label=record_label)
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

        try:
            y_val = parse_finite_coordinate(raw.get("y"), field_name="y", record_label=record_label)
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

        try:
            demand_val = validate_depot_demand(raw.get("demand", 0), record_label=record_label)
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

        if distance_mode == "road_network" and x_val is not None and y_val is not None:
            errors.extend(
                validate_lat_lon_bounds(latitude=y_val, longitude=x_val, record_label=record_label)
            )

        raw_name = raw.get("name")
        clean_name = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else None

        if x_val is not None and y_val is not None and demand_val is not None:
            if distance_mode == "road_network" and (not (-90.0 <= y_val <= 90.0) or not (-180.0 <= x_val <= 180.0)):
                continue
            depots.append(Depot(id=raw_id, name=clean_name, x=x_val, y=y_val, demand=0))

    for idx, raw in enumerate(raw_customers, start=1):
        raw_id = str(raw.get("id", "")).strip()
        record_label = f"customer '{raw_id}'" if raw_id else f"customer row #{idx}"
        if not raw_id:
            errors.append(f"Missing node ID for {record_label}.")
            continue

        if raw_id in seen_ids:
            errors.append(
                f"Duplicate node ID '{raw_id}' ({raw.get('source', record_label)}): "
                f"already defined as {seen_ids[raw_id]}."
            )
        else:
            seen_ids[raw_id] = f"customer ({raw.get('source', record_label)})"

        x_val = None
        y_val = None
        demand_val = None

        try:
            x_val = parse_finite_coordinate(raw.get("x"), field_name="x", record_label=record_label)
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

        try:
            y_val = parse_finite_coordinate(raw.get("y"), field_name="y", record_label=record_label)
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

        try:
            demand_val = validate_customer_demand(raw.get("demand"), record_label=record_label)
        except DatasetValidationError as exc:
            errors.extend(exc.errors)

        if distance_mode == "road_network" and x_val is not None and y_val is not None:
            errors.extend(
                validate_lat_lon_bounds(latitude=y_val, longitude=x_val, record_label=record_label)
            )

        raw_name = raw.get("name")
        clean_name = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else None

        if x_val is not None and y_val is not None and demand_val is not None:
            if distance_mode == "road_network" and (not (-90.0 <= y_val <= 90.0) or not (-180.0 <= x_val <= 180.0)):
                continue
            customer = Customer(id=raw_id, name=clean_name, x=x_val, y=y_val, demand=demand_val)
            customers.append(customer)
            if validated_capacity is not None and customer.demand > validated_capacity:
                errors.append(
                    f"Customer '{customer.id}' demand ({customer.demand}) exceeds "
                    f"vehicle capacity ({validated_capacity})."
                )

    if not raw_depots:
        errors.append("Dataset must contain at least one depot.")

    if not raw_customers:
        errors.append("Dataset must contain at least one customer.")

    if errors:
        raise DatasetValidationError(errors)

    assert validated_capacity is not None
    return depots, customers, validated_capacity


def validate_routing_instance(instance: RoutingInstance) -> RoutingInstance:
    """Re-validate an assembled RoutingInstance and raise DatasetValidationError on issues."""
    errors: list[str] = []

    if not instance.depots:
        errors.append("Dataset must contain at least one depot.")
    if not instance.customers:
        errors.append("Dataset must contain at least one customer.")

    try:
        validate_vehicle_capacity(instance.vehicle_capacity)
    except DatasetValidationError as exc:
        errors.extend(exc.errors)

    for depot in instance.depots:
        if not math.isfinite(depot.x) or not math.isfinite(depot.y):
            errors.append(f"Depot '{depot.id}' has non-finite coordinates ({depot.x}, {depot.y}).")
        elif instance.distance_mode == "road_network":
            errors.extend(
                validate_lat_lon_bounds(
                    latitude=depot.y, longitude=depot.x, record_label=f"depot '{depot.id}'"
                )
            )
        if depot.demand != 0:
            errors.append(f"Depot '{depot.id}' demand must be 0, got {depot.demand}.")

    for customer in instance.customers:
        if not math.isfinite(customer.x) or not math.isfinite(customer.y):
            errors.append(
                f"Customer '{customer.id}' has non-finite coordinates ({customer.x}, {customer.y})."
            )
        elif instance.distance_mode == "road_network":
            errors.extend(
                validate_lat_lon_bounds(
                    latitude=customer.y, longitude=customer.x, record_label=f"customer '{customer.id}'"
                )
            )
        if customer.demand <= 0:
            errors.append(
                f"Customer '{customer.id}' demand must be positive (> 0), got {customer.demand}."
            )

    errors.extend(validate_unique_node_ids(instance.depots, instance.customers))
    errors.extend(validate_capacity_constraints(instance.customers, instance.vehicle_capacity))

    if errors:
        raise DatasetValidationError(errors)

    return instance
