"""SQLAlchemy engine, session factory, and SQLite foreign-key enforcement."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "backend" / "data" / "routeiq.db"


class Base(DeclarativeBase):
    """Declarative base for RouteIQ SQLAlchemy ORM models."""


def get_database_url() -> str:
    """Resolve database URL from ROUTEIQ_DATABASE_URL (defaults to local SQLite file)."""
    env_url = (os.getenv("ROUTEIQ_DATABASE_URL") or "").strip()
    if env_url:
        return env_url
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_database_url()
    is_sqlite = url.startswith("sqlite")
    if is_sqlite and url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        raw_path = url[len("sqlite:///"):]
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    eng = create_engine(url, connect_args=connect_args, future=True)
    if is_sqlite:
        event.listen(eng, "connect", _enable_sqlite_foreign_keys)
    return eng


_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None
_INITIALIZED_ENGINE_IDS: set[int] = set()


def _ensure_sqlite_migrations(engine: Engine) -> None:
    """Apply additive, non-destructive SQLite schema updates for existing databases."""
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as conn:
        rows = conn.exec_driver_sql("PRAGMA table_info(customers)").fetchall()
        if rows:
            columns = {row[1] for row in rows}
            if "priority" not in columns:
                conn.exec_driver_sql(
                    "ALTER TABLE customers ADD COLUMN priority VARCHAR(16) NOT NULL DEFAULT 'mandatory'"
                )
        v_rows = conn.exec_driver_sql("PRAGMA table_info(vehicles)").fetchall()
        if v_rows:
            v_cols = {row[1] for row in v_rows}
            if "powertrain" not in v_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE vehicles ADD COLUMN powertrain VARCHAR(20) NOT NULL DEFAULT 'conventional'"
                )
            if "available_range_km" not in v_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE vehicles ADD COLUMN available_range_km FLOAT"
                )
            if "reserve_range_km" not in v_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE vehicles ADD COLUMN reserve_range_km FLOAT NOT NULL DEFAULT 0.0"
                )


def get_engine() -> Engine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = create_db_engine()
    if id(_ENGINE) not in _INITIALIZED_ENGINE_IDS:
        from app.db import models as _models  # noqa: F401
        Base.metadata.create_all(bind=_ENGINE)
        _ensure_sqlite_migrations(_ENGINE)
        _INITIALIZED_ENGINE_IDS.add(id(_ENGINE))
    return _ENGINE


def get_session_factory() -> sessionmaker[Session]:
    global _SESSION_FACTORY
    eng = get_engine()
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(
            bind=eng,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    return _SESSION_FACTORY


def reset_engine(database_url: str | None = None) -> Engine:
    """Dispose existing engine and rebind (used for tests with temporary SQLite DBs)."""
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is not None:
        _INITIALIZED_ENGINE_IDS.discard(id(_ENGINE))
        _ENGINE.dispose()
    _ENGINE = create_db_engine(database_url)
    _SESSION_FACTORY = sessionmaker(
        bind=_ENGINE,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    return _ENGINE


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def init_db(*, seed_demo: bool = True, engine: Engine | None = None) -> None:
    """Create database tables and optionally seed demo data once on fresh DB."""
    from app.db import models as _models  # noqa: F401
    from app.db.seed import seed_demo_data_once

    target_engine = engine or get_engine()
    Base.metadata.create_all(bind=target_engine)
    _ensure_sqlite_migrations(target_engine)
    if seed_demo:
        session_cls = sessionmaker(
            bind=target_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        with session_cls() as session:
            seed_demo_data_once(session)
