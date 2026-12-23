"""Reusable symmetric and asymmetric integer distance matrix builder for RouteIQ."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal

from app.models import DistanceMode, RoutingInstance

DistanceUnit = Literal["benchmark_units", "meters"]
EARTH_RADIUS_METERS = 6_371_000.0


def compute_matrix_id(
    *,
    distance_mode: DistanceMode,
    routing_source: str | None,
    index_to_node_id: list[str],
    matrix: list[list[int]],
    durations: list[list[float]] | None = None,
) -> str:
    """Compute a deterministic content hash identifying one immutable routing matrix."""
    payload = {
        "mode": distance_mode,
        "source": routing_source or distance_mode,
        "nodes": index_to_node_id,
        "matrix": matrix,
        "durations": durations,
    }
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"mtx_{digest[:16]}"


@dataclass(frozen=True)
class DistanceMatrix:
    """Immutable distance matrix (symmetric or asymmetric) with optional durations."""

    matrix: list[list[int]]
    node_id_to_index: dict[str, int]
    index_to_node_id: list[str]
    depot_indices: tuple[int, ...]
    customer_indices: tuple[int, ...]
    distance_mode: DistanceMode
    unit: DistanceUnit
    durations: list[list[float]] | None = None
    routing_source: str | None = None
    is_symmetric: bool = True
    routing_warnings: tuple[str, ...] = ()
    matrix_id: str = ""

    def __post_init__(self) -> None:
        if not self.matrix_id:
            computed = compute_matrix_id(
                distance_mode=self.distance_mode,
                routing_source=self.routing_source,
                index_to_node_id=self.index_to_node_id,
                matrix=self.matrix,
                durations=self.durations,
            )
            object.__setattr__(self, "matrix_id", computed)

    @property
    def size(self) -> int:
        """Total number of nodes (depots + customers) in the matrix."""
        return len(self.index_to_node_id)

    def get_distance(self, from_node_id: str, to_node_id: str) -> int:
        """Return integer distance between two node IDs in the matrix's native unit."""
        try:
            i = self.node_id_to_index[from_node_id]
        except KeyError as exc:
            raise KeyError(f"Unknown origin node ID '{from_node_id}'.") from exc
        try:
            j = self.node_id_to_index[to_node_id]
        except KeyError as exc:
            raise KeyError(f"Unknown destination node ID '{to_node_id}'.") from exc
        return self.matrix[i][j]

    def get_duration(self, from_node_id: str, to_node_id: str) -> float | None:
        """Return travel duration in seconds when available (road_network mode)."""
        if self.durations is None:
            return None
        return self.durations[self.node_id_to_index[from_node_id]][self.node_id_to_index[to_node_id]]

    def to_kilometers(self, distance_value: int) -> float:
        """Convert integer metres to kilometres (valid in planar_km and road_network modes)."""
        if self.distance_mode == "benchmark":
            raise ValueError(
                "Cannot convert benchmark distance units to kilometres; "
                "instance distance_mode is 'benchmark'."
            )
        return distance_value / 1000.0


def compute_haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    """Compute great-circle Haversine distance between two WGS84 points in integer metres."""
    if lat1 == lat2 and lon1 == lon2:
        return 0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    sin_dphi = math.sin(dphi / 2.0)
    sin_dlamb = math.sin(dlambda / 2.0)
    a = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * sin_dlamb * sin_dlamb
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return round(EARTH_RADIUS_METERS * c)


def check_matrix_symmetry(matrix: list[list[int]]) -> bool:
    """Return True if matrix[i][j] == matrix[j][i] for every pair."""
    n = len(matrix)
    for i in range(n):
        row = matrix[i]
        for j in range(i + 1, n):
            if row[j] != matrix[j][i]:
                return False
    return True


def compute_pair_distance(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    distance_mode: DistanceMode,
) -> int:
    """Compute the integer pairwise distance between two 2D coordinates.

    - benchmark: floor(sqrt((x2 - x1)^2 + (y2 - y1)^2)) in benchmark units.
    - planar_km: coordinates are kilometres; Euclidean distance converted to integer metres.
    """
    if x1 == x2 and y1 == y2:
        return 0

    euclidean = math.hypot(x2 - x1, y2 - y1)
    if distance_mode == "benchmark":
        return math.floor(euclidean)
    if distance_mode == "planar_km":
        return round(euclidean * 1000.0)

    raise ValueError(
        f"Unsupported distance_mode '{distance_mode}'. Expected 'benchmark' or 'planar_km'."
    )


def build_distance_matrix(instance: RoutingInstance) -> DistanceMatrix:
    """Build a symmetric integer distance matrix containing all depots and customers.

    Depots occupy indices [0 .. len(depots) - 1] and customers follow immediately.
    Only the upper triangle is computed and mirrored to ensure exact symmetry and avoid
    redundant calculations.
    """
    nodes = [*instance.depots, *instance.customers]
    n = len(nodes)

    index_to_node_id = [node.id for node in nodes]
    node_id_to_index = {node.id: idx for idx, node in enumerate(nodes)}
    coords = [(node.x, node.y) for node in nodes]

    matrix = [[0] * n for _ in range(n)]
    mode = instance.distance_mode
    if mode == "road_network":
        raise ValueError(
            "build_distance_matrix() does not support distance_mode='road_network'. "
            "Use road_distance_service.resolve_road_distance_matrix() instead."
        )

    for i in range(n):
        x1, y1 = coords[i]
        for j in range(i + 1, n):
            x2, y2 = coords[j]
            distance = compute_pair_distance(x1, y1, x2, y2, mode)
            matrix[i][j] = distance
            matrix[j][i] = distance

    depot_count = len(instance.depots)
    depot_indices = tuple(range(depot_count))
    customer_indices = tuple(range(depot_count, n))
    unit: DistanceUnit = "benchmark_units" if mode == "benchmark" else "meters"

    return DistanceMatrix(
        matrix=matrix,
        node_id_to_index=node_id_to_index,
        index_to_node_id=index_to_node_id,
        depot_indices=depot_indices,
        customer_indices=customer_indices,
        distance_mode=mode,
        unit=unit,
    )
