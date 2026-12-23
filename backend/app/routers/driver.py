"""API endpoints for mobile Driver View execution, dispatcher visibility, and non-destructive demo loading."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import DriverTripRecord
from app.schemas.responses import ErrorResponse
from app.services.driver_service import (
    complete_trip,
    create_or_get_trip,
    get_dispatcher_summary,
    list_driver_plans,
    load_demo_data_non_destructive,
    mark_stop_completed,
    report_stop_issue,
    return_to_depot,
    serialize_trip,
    start_trip,
)

router = APIRouter(tags=["Driver Execution & Demo"])


class CreateTripRequest(BaseModel):
    run_id: str = Field(..., min_length=1)
    vehicle_id: str = Field(..., min_length=1)


class ReportIssueRequest(BaseModel):
    note: str = Field(..., min_length=1, max_length=500)


@router.get("/driver/plans")
def get_available_driver_plans(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return list_driver_plans(db)


@router.post(
    "/driver/trips",
    responses={404: {"model": ErrorResponse}},
)
def open_driver_trip(payload: CreateTripRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    trip = create_or_get_trip(db, run_id=payload.run_id, vehicle_id=payload.vehicle_id)
    return serialize_trip(db, trip, include_map=True)


@router.get("/driver/trips")
def get_driver_trips(
    run_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    q = db.query(DriverTripRecord)
    if run_id:
        q = q.filter(DriverTripRecord.run_id == run_id)
    if status:
        q = q.filter(DriverTripRecord.status == status)
    rows = q.order_by(DriverTripRecord.updated_at.desc()).all()
    return [serialize_trip(db, t, include_map=False) for t in rows]


@router.get("/driver/trips/{trip_id}", responses={404: {"model": ErrorResponse}})
def get_driver_trip(trip_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    trip = db.get(DriverTripRecord, trip_id)
    if trip is None:
        from app.utils.errors import ApiError

        raise ApiError(status_code=404, error="TRIP_NOT_FOUND", message=f"Driver trip '{trip_id}' was not found.")
    return serialize_trip(db, trip, include_map=True)


@router.post(
    "/driver/trips/{trip_id}/start",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def post_start_trip(trip_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return serialize_trip(db, start_trip(db, trip_id), include_map=True)


@router.post(
    "/driver/trips/{trip_id}/stops/{stop_id}/complete",
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def post_complete_stop(trip_id: str, stop_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return serialize_trip(db, mark_stop_completed(db, trip_id, stop_id), include_map=True)


@router.post(
    "/driver/trips/{trip_id}/stops/{stop_id}/issue",
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def post_report_issue(
    trip_id: str,
    stop_id: str,
    payload: ReportIssueRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return serialize_trip(db, report_stop_issue(db, trip_id, stop_id, payload.note), include_map=True)


@router.post(
    "/driver/trips/{trip_id}/return",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def post_return_to_depot(trip_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return serialize_trip(db, return_to_depot(db, trip_id), include_map=True)


@router.post(
    "/driver/trips/{trip_id}/complete",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def post_complete_trip(trip_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return serialize_trip(db, complete_trip(db, trip_id), include_map=True)


@router.get("/driver/dispatcher/summary")
def get_dispatcher_execution_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    return get_dispatcher_summary(db)


@router.post("/demo/load")
def post_load_demo_data(db: Session = Depends(get_db)) -> dict[str, Any]:
    return load_demo_data_non_destructive(db)
