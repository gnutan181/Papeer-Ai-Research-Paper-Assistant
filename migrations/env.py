"""Alembic environment: the database URL comes from the same settings as the app.

Migrations run as the schema owner (RDS master credentials, injected only into
the one-off migration task), never as the application's DML-only user.
"""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine, pool

from backend.cloud.db.models import Base

target_metadata = Base.metadata


def _url() -> str:
    explicit = context.config.attributes.get("database_url")
    if explicit:
        return explicit
    from backend.cloud.settings import _database_url

    url = _database_url()
    if not url:
        raise RuntimeError(
            "Set DATABASE_URL or DB_HOST/DB_USER/DB_PASSWORD to migrate."
        )
    return url


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata, compare_type=True
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
