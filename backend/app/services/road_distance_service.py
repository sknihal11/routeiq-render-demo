"""OSRM-compatible road distance matrix, route geometry, caching, and Haversine fallback."""

from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from threading import RLock
from pathlib import Path

import httpx

from app.models import CandidateSolution, OptimizationResult, Route, RoutingInstance
from app.services.distance_matrix import (
    DistanceMatrix,
    check_matrix_symmetry,
    compute_haversine_meters,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OSRM_BASE_URL = "https://router.project-osrm.org"
DEFAULT_OSRM_PROFILE = "driving"
DEFAULT_TIMEOUT_SECONDS = 8.0
DEFAULT_MAX_TABLE_NODES = 100
DEFAULT_USER_AGENT = "RouteIQ/2.0 (PS-TRANS-03 hackathon demo; local educational use)"
BUNDLED_CACHE_PATH = REPO_ROOT / "datasets" / "samples" / "bengaluru_demo_osrm_cache.json"

_CACHE_LOCK = RLock()
_MAX_MATRIX_CACHE = 64
_MAX_GEOMETRY_CACHE = 256
_MATRIX_CACHE: OrderedDict[tuple[object, ...], DistanceMatrix] = OrderedDict()
_GEOMETRY_CACHE: OrderedDict[tuple[object, ...], list[list[float]]] = OrderedDict()


@dataclass(frozen=True)
class RoadRoutingConfig:
    """Runtime configuration for the OSRM-compatible road routing service."""

    base_url: str
    profile: str
    timeout_seconds: float
    max_table_nodes: int
    offline_only: bool
    user_agent: str


class RoadRoutingError(RuntimeError):
    """Structured error raised when road distance resolution fails."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int = 503,
        details: list[str] | None = None,
        fallback_eligible: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or []
        self.fallback_eligible = fallback_eligible


def get_road_routing_config() -> RoadRoutingConfig:
    """Load OSRM routing settings from environment variables (no API keys required)."""
    base_url = (os.getenv("ROUTEIQ_OSRM_BASE_URL") or DEFAULT_OSRM_BASE_URL).strip().rstrip("/")
    profile = (os.getenv("ROUTEIQ_OSRM_PROFILE") or DEFAULT_OSRM_PROFILE).strip() or DEFAULT_OSRM_PROFILE
    try:
        timeout_seconds = max(0.5, float(os.getenv("ROUTEIQ_OSRM_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS))
    except ValueError:
        timeout_seconds = DEFAULT_TIMEOUT_SECONDS
    try:
        max_table_nodes = max(2, int(os.getenv("ROUTEIQ_OSRM_MAX_TABLE_NODES") or DEFAULT_MAX_TABLE_NODES))
    except ValueError:
        max_table_nodes = DEFAULT_MAX_TABLE_NODES
    offline_raw = (os.getenv("ROUTEIQ_OFFLINE_ONLY") or "").strip().lower()
    offline_only = offline_raw in {"1", "true", "yes", "on"}
    user_agent = (os.getenv("ROUTEIQ_USER_AGENT") or DEFAULT_USER_AGENT).strip() or DEFAULT_USER_AGENT
    return RoadRoutingConfig(
        base_url=base_url,
        profile=profile,
        timeout_seconds=timeout_seconds,
        max_table_nodes=max_table_nodes,
        offline_only=offline_only,
        user_agent=user_agent,
    )


def clear_road_routing_caches() -> None:
    """Clear in-memory table and geometry caches (useful for tests)."""
    with _CACHE_LOCK:
        _MATRIX_CACHE.clear()
        _GEOMETRY_CACHE.clear()


def _coord_signature(instance: RoutingInstance) -> tuple[tuple[str, float, float], ...]:
    nodes = [*instance.depots, *instance.customers]
    return tuple((node.id, round(node.y, 6), round(node.x, 6)) for node in nodes)


def _matrix_cache_key(config: RoadRoutingConfig, instance: RoutingInstance) -> tuple[object, ...]:
    return (
        config.base_url.rstrip("/"),
        config.profile,
        instance.name,
        len(instance.depots),
        _coord_signature(instance),
    )


def _geometry_cache_key(
    config: RoadRoutingConfig,
    lat_lon_coords: list[tuple[float, float]],
) -> tuple[object, ...]:
    return (
        config.base_url,
        config.profile,
        tuple((round(lat, 6), round(lon, 6)) for lat, lon in lat_lon_coords),
    )


def _lru_get(cache: OrderedDict[tuple[object, ...], object], key: tuple[object, ...]) -> object | None:
    with _CACHE_LOCK:
        if key not in cache:
            return None
        cache.move_to_end(key)
        return cache[key]


def _lru_put(
    cache: OrderedDict[tuple[object, ...], object],
    key: tuple[object, ...],
    value: object,
    max_size: int,
) -> None:
    with _CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)


def _validate_and_build_table_matrix(
    *,
    instance: RoutingInstance,
    distances_raw: object,
    durations_raw: object,
    routing_source: str,
    routing_warnings: tuple[str, ...] = (),
) -> DistanceMatrix:
    """Validate OSRM-style N×N distance and duration matrices and preserve asymmetry."""
    nodes = [*instance.depots, *instance.customers]
    n = len(nodes)
    index_to_node_id = [node.id for node in nodes]
    node_id_to_index = {node.id: idx for idx, node in enumerate(nodes)}

    if not isinstance(distances_raw, list) or len(distances_raw) != n:
        raise RoadRoutingError(
            code="INVALID_ROUTING_RESPONSE",
            message=f"Routing table distances dimension mismatch: expected {n} rows.",
            status_code=502,
            fallback_eligible=True,
        )
    if not isinstance(durations_raw, list) or len(durations_raw) != n:
        raise RoadRoutingError(
            code="INVALID_ROUTING_RESPONSE",
            message=f"Routing table durations dimension mismatch: expected {n} rows.",
            status_code=502,
            fallback_eligible=True,
        )

    matrix: list[list[int]] = []
    durations: list[list[float]] = []
    unreachable_pairs: list[str] = []

    for i in range(n):
        d_row = distances_raw[i]
        t_row = durations_raw[i]
        if not isinstance(d_row, list) or len(d_row) != n:
            raise RoadRoutingError(
                code="INVALID_ROUTING_RESPONSE",
                message=f"Routing table distances row {i} must contain {n} entries.",
                status_code=502,
                fallback_eligible=True,
            )
        if not isinstance(t_row, list) or len(t_row) != n:
            raise RoadRoutingError(
                code="INVALID_ROUTING_RESPONSE",
                message=f"Routing table durations row {i} must contain {n} entries.",
                status_code=502,
                fallback_eligible=True,
            )

        int_row: list[int] = []
        float_row: list[float] = []
        for j in range(n):
            d_val = d_row[j]
            t_val = t_row[j]
            if d_val is None or t_val is None:
                if i == j:
                    raise RoadRoutingError(
                        code="INVALID_ROUTING_RESPONSE",
                        message=f"Routing table diagonal entry for '{index_to_node_id[i]}' is null.",
                        status_code=502,
                        fallback_eligible=True,
                    )
                unreachable_pairs.append(f"{index_to_node_id[i]} -> {index_to_node_id[j]}")
                continue
            if (
                isinstance(d_val, bool)
                or isinstance(t_val, bool)
                or not isinstance(d_val, (int, float))
                or not isinstance(t_val, (int, float))
            ):
                raise RoadRoutingError(
                    code="INVALID_ROUTING_RESPONSE",
                    message=(
                        f"Non-numeric routing entry for pair "
                        f"{index_to_node_id[i]} -> {index_to_node_id[j]}."
                    ),
                    status_code=502,
                    fallback_eligible=True,
                )
            d_float = float(d_val)
            t_float = float(t_val)
            if not math.isfinite(d_float) or d_float < 0 or not math.isfinite(t_float) or t_float < 0:
                raise RoadRoutingError(
                    code="INVALID_ROUTING_RESPONSE",
                    message=(
                        f"Invalid negative or non-finite routing metric for pair "
                        f"{index_to_node_id[i]} -> {index_to_node_id[j]}."
                    ),
                    status_code=502,
                    fallback_eligible=True,
                )
            if i == j:
                int_row.append(0)
                float_row.append(0.0)
                continue
            int_row.append(round(d_float))
            float_row.append(round(t_float, 1))

        matrix.append(int_row)
        durations.append(float_row)

    if unreachable_pairs:
        sample = ", ".join(unreachable_pairs[:6])
        suffix = f" (+{len(unreachable_pairs) - 6} more)" if len(unreachable_pairs) > 6 else ""
        raise RoadRoutingError(
            code="UNREACHABLE_LOCATIONS",
            message=(
                f"Road routing found {len(unreachable_pairs)} unreachable origin/destination "
                f"pair(s): {sample}{suffix}."
            ),
            status_code=422,
            details=unreachable_pairs[:20],
            fallback_eligible=False,
        )

    depot_count = len(instance.depots)
    return DistanceMatrix(
        matrix=matrix,
        node_id_to_index=node_id_to_index,
        index_to_node_id=index_to_node_id,
        depot_indices=tuple(range(depot_count)),
        customer_indices=tuple(range(depot_count, n)),
        distance_mode="road_network",
        unit="meters",
        durations=durations,
        routing_source=routing_source,
        is_symmetric=check_matrix_symmetry(matrix),
        routing_warnings=routing_warnings,
    )


def _load_bundled_cache_payload(cache_path: Path = BUNDLED_CACHE_PATH) -> dict[str, object] | None:
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _cache_metadata_matches(
    payload: dict[str, object],
    config: RoadRoutingConfig,
    instance: RoutingInstance,
) -> bool:
    """Ensure bundled cache matches service URL, routing profile, and optional dataset version."""
    cached_url = payload.get("source_url")
    cached_profile = payload.get("profile")
    if isinstance(cached_url, str) and cached_url.strip():
        if cached_url.strip().rstrip("/") != config.base_url.rstrip("/"):
            return False
    if isinstance(cached_profile, str) and cached_profile.strip():
        if cached_profile.strip() != config.profile:
            return False
    cached_version = payload.get("dataset_version")
    if isinstance(cached_version, str) and cached_version.strip():
        if cached_version.strip() != instance.name:
            return False
    return True


def _try_bundled_table_matrix(
    instance: RoutingInstance,
    config: RoadRoutingConfig | None = None,
    cache_path: Path = BUNDLED_CACHE_PATH,
) -> DistanceMatrix | None:
    payload = _load_bundled_cache_payload(cache_path)
    if not payload:
        return None
    if config is not None and not _cache_metadata_matches(payload, config, instance):
        return None

    cached_nodes = payload.get("nodes")
    if not isinstance(cached_nodes, list):
        return None

    nodes = [*instance.depots, *instance.customers]
    if len(cached_nodes) != len(nodes):
        return None

    # Require exact ordered (id, latitude, longitude) match within 1e-6 degrees.
    for node, entry in zip(nodes, cached_nodes):
        if not isinstance(entry, dict):
            return None
        node_id = entry.get("id")
        lat = entry.get("latitude")
        lon = entry.get("longitude")
        if (
            not isinstance(node_id, str)
            or not isinstance(lat, (int, float))
            or not isinstance(lon, (int, float))
        ):
            return None
        if node_id != node.id:
            return None
        if not (
            math.isclose(node.y, float(lat), abs_tol=1e-6)
            and math.isclose(node.x, float(lon), abs_tol=1e-6)
        ):
            return None

    raw_dists = payload.get("distances_meters")
    raw_durs = payload.get("durations_seconds")
    if not isinstance(raw_dists, list) or not isinstance(raw_durs, list):
        return None

    attribution = str(payload.get("attribution") or "Bundled OSRM/OpenStreetMap cache")
    return _validate_and_build_table_matrix(
        instance=instance,
        distances_raw=raw_dists,
        durations_raw=raw_durs,
        routing_source="bundled_cache",
        routing_warnings=(f"Using bundled offline road matrix cache ({attribution}).",),
    )


def build_haversine_distance_matrix(instance: RoutingInstance) -> DistanceMatrix:
    """Build an explicitly labelled straight-line Haversine fallback matrix (integer metres)."""
    nodes = [*instance.depots, *instance.customers]
    n = len(nodes)
    index_to_node_id = [node.id for node in nodes]
    node_id_to_index = {node.id: idx for idx, node in enumerate(nodes)}
    matrix = [[0] * n for _ in range(n)]

    for i in range(n):
        lat1, lon1 = nodes[i].y, nodes[i].x
        for j in range(i + 1, n):
            lat2, lon2 = nodes[j].y, nodes[j].x
            d_m = compute_haversine_meters(lat1, lon1, lat2, lon2)
            matrix[i][j] = d_m
            matrix[j][i] = d_m

    depot_count = len(instance.depots)
    return DistanceMatrix(
        matrix=matrix,
        node_id_to_index=node_id_to_index,
        index_to_node_id=index_to_node_id,
        depot_indices=tuple(range(depot_count)),
        customer_indices=tuple(range(depot_count, n)),
        distance_mode="road_network",
        unit="meters",
        durations=None,
        routing_source="haversine_fallback",
        is_symmetric=True,
        routing_warnings=(
            "Road routing service unavailable: using explicit straight-line Haversine fallback "
            "(NOT actual road distance). Driving durations are unavailable.",
        ),
    )


def _fetch_osrm_table(
    instance: RoutingInstance,
    config: RoadRoutingConfig,
    client: httpx.Client | None = None,
) -> DistanceMatrix:
    nodes = [*instance.depots, *instance.customers]
    # OSRM expects longitude,latitude pairs separated by semicolons.
    coords_param = ";".join(f"{node.x:.6f},{node.y:.6f}" for node in nodes)
    url = f"{config.base_url}/table/v1/{config.profile}/{coords_param}"
    headers = {"User-Agent": config.user_agent}
    params = {"annotations": "distance,duration"}

    def _do_request(http_client: httpx.Client) -> httpx.Response:
        return http_client.get(url, params=params, headers=headers, timeout=config.timeout_seconds)

    try:
        if client is not None:
            response = _do_request(client)
        else:
            with httpx.Client(timeout=config.timeout_seconds) as owned_client:
                response = _do_request(owned_client)
    except httpx.TimeoutException as exc:
        raise RoadRoutingError(
            code="ROAD_ROUTING_TIMEOUT",
            message=(
                f"Road routing service timed out after {config.timeout_seconds:.1f}s "
                f"({config.base_url})."
            ),
            status_code=504,
            fallback_eligible=True,
        ) from exc
    except httpx.HTTPError as exc:
        raise RoadRoutingError(
            code="ROAD_ROUTING_UNAVAILABLE",
            message=f"Could not reach road routing service ({config.base_url}): {exc}",
            status_code=503,
            fallback_eligible=True,
        ) from exc

    if response.status_code != 200:
        raise RoadRoutingError(
            code="ROAD_ROUTING_UNAVAILABLE",
            message=(
                f"Road routing service returned HTTP {response.status_code} ({config.base_url})."
            ),
            status_code=503,
            fallback_eligible=True,
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise RoadRoutingError(
            code="INVALID_ROUTING_RESPONSE",
            message="Road routing service returned invalid JSON.",
            status_code=502,
            fallback_eligible=True,
        ) from exc

    if not isinstance(payload, dict) or payload.get("code") != "Ok":
        code_val = payload.get("code") if isinstance(payload, dict) else "unknown"
        msg_val = payload.get("message") if isinstance(payload, dict) else ""
        raise RoadRoutingError(
            code="INVALID_ROUTING_RESPONSE",
            message=f"Road routing Table API returned code '{code_val}'. {msg_val}".strip(),
            status_code=502,
            fallback_eligible=True,
        )

    n = len(instance.depots) + len(instance.customers)
    sources = payload.get("sources")
    destinations = payload.get("destinations")
    if sources is not None and (not isinstance(sources, list) or len(sources) != n):
        raise RoadRoutingError(
            code="INVALID_ROUTING_RESPONSE",
            message=f"Road routing Table API sources count mismatch: expected {n}.",
            status_code=502,
            fallback_eligible=True,
        )
    if destinations is not None and (not isinstance(destinations, list) or len(destinations) != n):
        raise RoadRoutingError(
            code="INVALID_ROUTING_RESPONSE",
            message=f"Road routing Table API destinations count mismatch: expected {n}.",
            status_code=502,
            fallback_eligible=True,
        )

    return _validate_and_build_table_matrix(
        instance=instance,
        distances_raw=payload.get("distances"),
        durations_raw=payload.get("durations"),
        routing_source="osrm",
    )


def resolve_road_distance_matrix(
    instance: RoutingInstance,
    *,
    allow_straight_line_fallback: bool = False,
    config: RoadRoutingConfig | None = None,
    client: httpx.Client | None = None,
    bundled_cache_path: Path = BUNDLED_CACHE_PATH,
) -> DistanceMatrix:
    """Resolve an asymmetric integer-metre road distance matrix for a road_network instance.

    Resolution order:
    1. Enforce max table node limit.
    2. In-memory LRU cache.
    3. Bundled permitted demo cache (only on exact ID & coordinate match).
    4. Live OSRM-compatible Table API (unless offline_only).
    5. Explicit Haversine straight-line fallback ONLY when allow_straight_line_fallback=True.
    """
    cfg = config or get_road_routing_config()
    total_nodes = len(instance.depots) + len(instance.customers)
    if total_nodes > cfg.max_table_nodes:
        raise RoadRoutingError(
            code="TABLE_LIMIT_EXCEEDED",
            message=(
                f"Geographic dataset has {total_nodes} nodes, exceeding the configured "
                f"routing table limit of {cfg.max_table_nodes} nodes."
            ),
            status_code=400,
            fallback_eligible=False,
        )

    cache_key = _matrix_cache_key(cfg, instance)
    cached = _lru_get(_MATRIX_CACHE, cache_key)
    if isinstance(cached, DistanceMatrix):
        return cached

    bundled = _try_bundled_table_matrix(instance, config=cfg, cache_path=bundled_cache_path)
    if bundled is not None:
        _lru_put(_MATRIX_CACHE, cache_key, bundled, _MAX_MATRIX_CACHE)
        return bundled

    if cfg.offline_only:
        if allow_straight_line_fallback:
            return build_haversine_distance_matrix(instance)
        raise RoadRoutingError(
            code="ROAD_ROUTING_UNAVAILABLE",
            message=(
                "Road routing is configured in offline-only mode and no bundled matrix cache "
                "matches this dataset. Enable straight-line Haversine fallback to continue."
            ),
            status_code=503,
            fallback_eligible=True,
        )

    try:
        dm = _fetch_osrm_table(instance, cfg, client=client)
        _lru_put(_MATRIX_CACHE, cache_key, dm, _MAX_MATRIX_CACHE)
        return dm
    except RoadRoutingError as exc:
        if allow_straight_line_fallback and exc.fallback_eligible:
            fallback_dm = build_haversine_distance_matrix(instance)
            return DistanceMatrix(
                **{
                    **fallback_dm.__dict__,
                    "routing_warnings": (
                        f"{exc.message} Using explicit straight-line Haversine fallback "
                        "(NOT actual road distance). Driving durations are unavailable.",
                    ),
                }
            )
        raise


def _fetch_osrm_route_geometry(
    lat_lon_coords: list[tuple[float, float]],
    config: RoadRoutingConfig,
    client: httpx.Client | None = None,
) -> list[list[float]] | None:
    if len(lat_lon_coords) < 2:
        return None
    cache_key = _geometry_cache_key(config, lat_lon_coords)
    cached = _lru_get(_GEOMETRY_CACHE, cache_key)
    if isinstance(cached, list):
        return cached

    coords_param = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in lat_lon_coords)
    url = f"{config.base_url}/route/v1/{config.profile}/{coords_param}"
    headers = {"User-Agent": config.user_agent}
    params = {"overview": "full", "geometries": "geojson"}

    def _do_request(http_client: httpx.Client) -> httpx.Response:
        return http_client.get(url, params=params, headers=headers, timeout=config.timeout_seconds)

    try:
        if client is not None:
            response = _do_request(client)
        else:
            with httpx.Client(timeout=config.timeout_seconds) as owned_client:
                response = _do_request(owned_client)
    except httpx.HTTPError:
        return None

    if response.status_code != 200:
        return None

    try:
        payload = response.json()
    except ValueError:
        return None

    if not isinstance(payload, dict) or payload.get("code") != "Ok":
        return None

    routes = payload.get("routes")
    if not isinstance(routes, list) or not routes:
        return None
    geometry = routes[0].get("geometry") if isinstance(routes[0], dict) else None
    raw_coords = geometry.get("coordinates") if isinstance(geometry, dict) else None
    if not isinstance(raw_coords, list) or len(raw_coords) < 2:
        return None

    # Convert GeoJSON [lon, lat] -> Leaflet [lat, lon]
    lat_lon_polyline: list[list[float]] = []
    for pt in raw_coords:
        if isinstance(pt, list) and len(pt) >= 2 and isinstance(pt[0], (int, float)) and isinstance(pt[1], (int, float)):
            lat_lon_polyline.append([round(float(pt[1]), 6), round(float(pt[0]), 6)])

    if len(lat_lon_polyline) < 2:
        return None

    _lru_put(_GEOMETRY_CACHE, cache_key, lat_lon_polyline, _MAX_GEOMETRY_CACHE)
    return lat_lon_polyline


def _attach_geometry_to_plan(
    *,
    plan: CandidateSolution,
    node_lat_lon: dict[str, tuple[float, float]],
    config: RoadRoutingConfig,
    bundled_geometries: dict[str, list[list[float]]],
    is_haversine_fallback: bool,
    deadline: float,
    client: httpx.Client | None = None,
) -> tuple[CandidateSolution, bool, str | None, int]:
    """Attach road-following polylines to each route without altering scored distances."""
    updated_routes: list[Route] = []
    sources_used: set[str] = set()
    missing_count = 0

    for route in plan.routes:
        stop_key = "|".join(route.ordered_stops)
        coords = [node_lat_lon[sid] for sid in route.ordered_stops if sid in node_lat_lon]

        polyline: list[list[float]] | None = None
        geo_source: str | None = None

        if stop_key in bundled_geometries:
            polyline = bundled_geometries[stop_key]
            geo_source = "bundled_cache"
        elif not is_haversine_fallback and not config.offline_only:
            # Share one timeout budget across both plans instead of stalling
            # for a full service timeout per vehicle during outages.
            remaining = deadline - time.monotonic()
            if remaining > 0:
                polyline = _fetch_osrm_route_geometry(
                    coords, replace(config, timeout_seconds=min(config.timeout_seconds, remaining)), client=client
                )
            if polyline is not None:
                geo_source = "osrm"

        if polyline is None:
            geo_source = "straight_line_fallback"
            missing_count += 1
        else:
            sources_used.add(geo_source)

        updated_routes.append(
            route.model_copy(
                update={
                    "geometry": polyline,
                    "geometry_source": geo_source,
                }
            )
        )

    any_road = len(sources_used) > 0
    if not any_road:
        agg_source: str | None = "straight_line_fallback"
    elif missing_count > 0:
        agg_source = "partial"
    elif len(sources_used) == 1:
        agg_source = next(iter(sources_used))
    else:
        agg_source = "osrm"

    return plan.model_copy(update={"routes": updated_routes}), any_road, agg_source, missing_count


def attach_route_geometries(
    instance: RoutingInstance,
    result: OptimizationResult,
    *,
    config: RoadRoutingConfig | None = None,
    client: httpx.Client | None = None,
    bundled_cache_path: Path = BUNDLED_CACHE_PATH,
) -> OptimizationResult:
    """Attach road-following polylines for both baseline and optimized routes after scoring."""
    if instance.distance_mode != "road_network":
        return result

    cfg = config or get_road_routing_config()
    node_lat_lon = {
        node.id: (node.y, node.x) for node in (*instance.depots, *instance.customers)
    }
    bundled_payload = _load_bundled_cache_payload(bundled_cache_path)
    bundled_geometries: dict[str, list[list[float]]] = {}
    if bundled_payload and isinstance(bundled_payload.get("route_geometries"), dict):
        # Reuse bundled geometries ONLY when service config, profile, version, and ordered coords match.
        cached_nodes = bundled_payload.get("nodes")
        nodes_ordered = [*instance.depots, *instance.customers]
        if (
            _cache_metadata_matches(bundled_payload, cfg, instance)
            and isinstance(cached_nodes, list)
            and len(cached_nodes) == len(nodes_ordered)
        ):
            all_match = all(
                isinstance(entry, dict)
                and entry.get("id") == node.id
                and isinstance(entry.get("latitude"), (int, float))
                and isinstance(entry.get("longitude"), (int, float))
                and math.isclose(node.y, float(entry["latitude"]), abs_tol=1e-6)
                and math.isclose(node.x, float(entry["longitude"]), abs_tol=1e-6)
                for node, entry in zip(nodes_ordered, cached_nodes)
            )
            if all_match:
                for key, val in bundled_payload["route_geometries"].items():
                    if isinstance(key, str) and isinstance(val, list) and len(val) >= 2:
                        bundled_geometries[key] = val

    is_fallback = result.routing_fallback_used or result.routing_source == "haversine_fallback"
    warnings = list(result.warnings)

    deadline = time.monotonic() + cfg.timeout_seconds
    updated_baseline, base_avail, base_src, base_missing = _attach_geometry_to_plan(
        plan=result.baseline,
        node_lat_lon=node_lat_lon,
        config=cfg,
        bundled_geometries=bundled_geometries,
        is_haversine_fallback=is_fallback,
        deadline=deadline,
        client=client,
    )
    updated_optimized, opt_avail, opt_src, opt_missing = _attach_geometry_to_plan(
        plan=result.optimized,
        node_lat_lon=node_lat_lon,
        config=cfg,
        bundled_geometries=bundled_geometries,
        is_haversine_fallback=is_fallback,
        deadline=deadline,
        client=client,
    )

    if not is_fallback and (base_missing > 0 or opt_missing > 0):
        warnings.append(
            "Road polyline geometry was unavailable for one or more routes; "
            "those routes are displayed as dashed straight-line connectors. "
            "Optimization scores still use the road distance matrix."
        )

    return result.model_copy(
        update={
            "baseline": updated_baseline,
            "optimized": updated_optimized,
            "geometry_available": opt_avail or base_avail,
            "geometry_source": opt_src or base_src,
            "warnings": warnings,
        }
    )
