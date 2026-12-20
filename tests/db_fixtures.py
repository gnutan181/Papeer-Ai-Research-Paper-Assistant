"""Database fixtures: SQLite always; PostgreSQL when TEST_DATABASE_URL is set."""

from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.cloud.db.models import Base

PG_URL = os.getenv("TEST_DATABASE_URL", "")

BACKENDS = ["sqlite"] + (["postgresql"] if PG_URL else [])


def make_test_engine(backend: str):
    if backend == "sqlite":
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_connection, _record):
            dbapi_connection.execute("PRAGMA foreign_keys=ON")

    else:
        engine = create_engine(PG_URL, pool_size=10)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture(params=BACKENDS)
def session_factory(request):
    engine = make_test_engine(request.param)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    factory.backend = request.param
    yield factory
    Base.metadata.drop_all(engine)
    engine.dispose()
