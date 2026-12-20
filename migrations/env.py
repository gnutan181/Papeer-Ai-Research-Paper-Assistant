"""Alembic environment. Run with: uv run alembic upgrade head"""

from alembic import context
from sqlalchemy import text

from backend.config import load_server_settings
from backend.db import Base, make_engine

MIGRATION_LOCK = 727274  # arbitrary; two deployments must not migrate at once

with make_engine(load_server_settings().database_url).connect() as connection:
    context.configure(
        connection=connection, target_metadata=Base.metadata, compare_type=True
    )
    with context.begin_transaction():
        connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
        context.run_migrations()
