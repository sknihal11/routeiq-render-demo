"""Idempotent one-time demo seed dataset (Bengaluru synthetic demo records)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session

from app.db.models import CustomerRecord, DepotRecord, SeedMeta, VehicleRecord
from app.services.dataset_parser import parse_csv_file

REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_CSV_PATH = REPO_ROOT / "datasets" / "samples" / "bengaluru_demo.csv"
SEED_KEY = "bengaluru_demo_v1"

DEMO_VEHICLES: tuple[dict[str, object], ...] = (
    {
        "id": "VEH-1",
        "vehicle_number": "KA-01-RQ-101",
        "vehicle_type": "Heavy Truck",
        "depot_id": "D1",
        "capacity": 100,
        "fuel_efficiency": 4.5,
        "cost_per_km": 24.0,
        "availability_status": "available",
    },
    {
        "id": "VEH-2",
        "vehicle_number": "KA-01-RQ-102",
        "vehicle_type": "Medium Van",
        "depot_id": "D1",
        "capacity": 65,
        "fuel_efficiency": 7.5,
        "cost_per_km": 16.0,
        "availability_status": "available",
    },
    {
        "id": "VEH-3",
        "vehicle_number": "KA-03-RQ-201",
        "vehicle_type": "Heavy Truck",
        "depot_id": "D2",
        "capacity": 90,
        "fuel_efficiency": 4.8,
        "cost_per_km": 23.0,
        "availability_status": "available",
    },
    {
        "id": "VEH-4",
        "vehicle_number": "KA-03-RQ-202",
        "vehicle_type": "Compact Van",
        "depot_id": "D2",
        "capacity": 55,
        "fuel_efficiency": 8.5,
        "cost_per_km": 14.0,
        "availability_status": "maintenance",
    },
    {
        "id": "VEH-5",
        "vehicle_number": "KA-05-RQ-301",
        "vehicle_type": "Heavy Truck",
        "depot_id": "D3",
        "capacity": 95,
        "fuel_efficiency": 4.6,
        "cost_per_km": 24.0,
        "availability_status": "available",
    },
    {
        "id": "VEH-6",
        "vehicle_number": "KA-05-RQ-302",
        "vehicle_type": "Medium Van",
        "depot_id": "D3",
        "capacity": 70,
        "fuel_efficiency": 7.0,
        "cost_per_km": 17.0,
        "availability_status": "available",
    },
)


def seed_demo_data_once(session: Session) -> bool:
    """Seed explicitly labelled synthetic Bengaluru demo fleet data exactly once.

    Returns True if data was seeded during this call, False if already seeded before.
    Never recreates deleted rows on subsequent restarts.
    """
    existing_marker = session.get(SeedMeta, SEED_KEY)
    if existing_marker is not None:
        return False

    # Do not overwrite an existing manually populated DB either.
    has_any = (
        session.query(DepotRecord).first() is not None
        or session.query(VehicleRecord).first() is not None
        or session.query(CustomerRecord).first() is not None
    )
    if has_any:
        session.add(SeedMeta(key=SEED_KEY, value="skipped_existing_data"))
        session.commit()
        return False

    if DEMO_CSV_PATH.is_file():
        instance = parse_csv_file(DEMO_CSV_PATH, vehicle_capacity=100)
        for depot in instance.depots:
            session.add(
                DepotRecord(
                    id=depot.id,
                    name=depot.name or depot.id,
                    x=depot.x,
                    y=depot.y,
                    coordinate_mode="road_network",
                    address=f"{depot.name or depot.id}, Bengaluru (Synthetic demo)",
                    is_active=True,
                )
            )
        session.flush()

        for v in DEMO_VEHICLES:
            session.add(VehicleRecord(**v))

        for customer in instance.customers:
            session.add(
                CustomerRecord(
                    id=customer.id,
                    name=customer.name or customer.id,
                    x=customer.x,
                    y=customer.y,
                    coordinate_mode="road_network",
                    address=f"{customer.name or customer.id}, Bengaluru (Synthetic demo)",
                    demand=customer.demand,
                    delivery_status="pending",
                )
            )

    session.add(SeedMeta(key=SEED_KEY, value="seeded_synthetic_bengaluru_demo"))
    session.commit()
    return True
