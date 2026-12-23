"""API endpoints for persistent optimization history, business analytics, and PDF reports."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import OptimizationRunRecord
from app.models import OptimizationResult, RoutingInstance
from app.schemas.responses import ErrorResponse
from app.services.export_service import sanitize_export_filename
from app.services.history_service import (
    compute_business_analytics,
    matching_runs,
    list_optimization_runs,
    serialize_run_detail,
    serialize_run_summary,
)
from app.services.pdf_report_service import DEFAULT_EMISSION_FACTOR_KG_PER_L, build_pdf_report
from app.utils.errors import ApiError

router = APIRouter(tags=["History, Analytics & PDF"])


class CompareRunsRequest(BaseModel):
    run_ids: list[str] = Field(..., min_length=2, max_length=6)


class ExportPdfRequest(BaseModel):
    instance: RoutingInstance
    result: OptimizationResult
    fuel_efficiency_km_per_l: float | None = Field(default=4.5, gt=0.0)
    fuel_price_inr_per_l: float | None = Field(default=95.0, gt=0.0)
    emission_factor_kg_per_l: float | None = Field(default=DEFAULT_EMISSION_FACTOR_KG_PER_L, ge=0.0)
    emission_factor_source: str | None = None
    fleet_summary: dict[str, Any] | None = None


@router.get("/history")
def get_history(
    search: str | None = Query(default=None),
    dataset_name: str | None = Query(default=None),
    algorithm: str | None = Query(default=None),
    distance_mode: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = list_optimization_runs(
        db,
        search=search,
        dataset_name=dataset_name,
        algorithm=algorithm,
        distance_mode=distance_mode,
        date_from=date_from,
        date_to=date_to,
    )
    return [serialize_run_summary(r) for r in rows]


@router.get("/history/analytics/summary")
def get_business_analytics(
    distance_unit: str = Query(default="km"),
    dataset_name: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if distance_unit not in {"km", "benchmark_units"}:
        raise ApiError(
            status_code=400,
            error="INVALID_UNIT",
            message="distance_unit must be 'km' or 'benchmark_units'.",
        )
    all_runs = db.query(OptimizationRunRecord).all()
    return compute_business_analytics(
        all_runs,
        distance_unit=distance_unit,
        dataset_name=dataset_name or None,
    )


@router.post("/history/compare", responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}})
def compare_runs(payload: CompareRunsRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    found: list[OptimizationRunRecord] = []
    for rid in payload.run_ids:
        rec = db.get(OptimizationRunRecord, rid)
        if rec is None:
            raise ApiError(status_code=404, error="RUN_NOT_FOUND", message=f"Run '{rid}' not found.")
        found.append(rec)
    units = {r.distance_unit for r in found}
    if len(units) > 1:
        raise ApiError(
            status_code=400,
            error="INCOMPATIBLE_DISTANCE_UNITS",
            message=(
                "Cannot compare optimization runs with incompatible distance units "
                f"({', '.join(sorted(units))}). Select runs sharing the same unit."
            ),
        )
    return {
        "distance_unit": next(iter(units)),
        "runs": [serialize_run_summary(r) for r in found],
    }


@router.get("/history/{run_id}", responses={404: {"model": ErrorResponse}})
def get_history_detail(run_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rec = db.get(OptimizationRunRecord, run_id)
    if rec is None:
        raise ApiError(status_code=404, error="RUN_NOT_FOUND", message=f"Optimization run '{run_id}' not found.")
    return serialize_run_detail(rec)


@router.delete("/history/{run_id}", status_code=204, responses={404: {"model": ErrorResponse}})
def delete_history_run(run_id: str, db: Session = Depends(get_db)) -> None:
    rec = db.get(OptimizationRunRecord, run_id)
    if rec is None:
        raise ApiError(status_code=404, error="RUN_NOT_FOUND", message=f"Optimization run '{run_id}' not found.")
    db.delete(rec)
    db.commit()


@router.post(
    "/export/pdf",
    responses={
        200: {"content": {"application/pdf": {}}, "description": "Downloadable PDF report."},
        400: {"model": ErrorResponse},
    },
    summary="Export an executive optimization & sustainability PDF report",
)
def export_pdf(payload: ExportPdfRequest, db: Session = Depends(get_db)) -> Response:
    from app.services.metrics_service import compute_metrics
    from app.services.solution_validator import validate_solution

    instance, result = payload.instance, payload.result
    fleet = None
    for row, saved in matching_runs(db, instance):
        if result == saved and saved.validation.is_valid:
            fleet = json.loads(row.fleet_summary_json) if row.fleet_summary_json else None
            break
    else:
        # Stateless planar and benchmark reports can be independently rechecked.
        if (instance.distance_mode == "road_network" or instance.has_schedule
                or result.selected_algorithm == "ortools_vrptw" or payload.fleet_summary):
            raise ApiError(status_code=400, error="INVALID_EXPORT_REQUEST", message="Reopen the matching verified history run.")
        validation = validate_solution(instance, result.optimized)
        if (not validation.is_valid or not validate_solution(instance, result.baseline).is_valid
                or result.instance_name != instance.name or result.distance_mode != instance.distance_mode
                or result.distance_unit != result.optimized.distance_unit
                or result.selected_algorithm != result.optimized.algorithm
                or result.optimized.total_distance_raw > result.baseline.total_distance_raw):
            raise ApiError(status_code=400, error="INVALID_EXPORT_REQUEST", message="Report does not match valid plans.")
        metrics = compute_metrics(
            baseline=result.baseline, selected=result.optimized, validation=validation,
            execution_time_ms=result.execution_time_ms, distance_mode=instance.distance_mode,
        )
        result = result.model_copy(update={
            "validation": validation, "metrics": metrics, "candidate_summaries": [],
        })
    pdf_bytes = build_pdf_report(
        instance=payload.instance,
        result=result,
        fuel_efficiency_km_per_l=payload.fuel_efficiency_km_per_l,
        fuel_price_inr_per_l=payload.fuel_price_inr_per_l,
        emission_factor_kg_per_l=payload.emission_factor_kg_per_l,
        emission_factor_source=payload.emission_factor_source,
        fleet_summary=fleet,
    )
    filename = sanitize_export_filename(payload.instance.name, "report.pdf")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
