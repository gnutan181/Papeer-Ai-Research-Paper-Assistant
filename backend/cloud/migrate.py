"""Apply database migrations and grant the application its least-privilege role.

Run as the database owner, as a one-off task before each deployment:

    python -m backend.cloud.migrate

The API and worker connect as APP_DB_USER, which can read and write rows but
cannot create, alter or drop anything.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, text

from backend.cloud.db import make_engine
from backend.cloud.settings import CloudSettings

logger = logging.getLogger(__name__)
ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"
MIGRATION_LOCK = 727274  # arbitrary; serializes concurrent migration tasks


def grant_app_role(connection: Connection, app_user: str, app_password: str | None) -> None:
    """Create or refresh the runtime role. Without a password it must use IAM."""
    quote = connection.dialect.identifier_preparer.quote
    role, database = quote(app_user), quote(connection.engine.url.database)
    exists = connection.scalar(
        text("SELECT 1 FROM pg_roles WHERE rolname = :name"), {"name": app_user}
    )
    if not exists:
        connection.execute(text(f"CREATE ROLE {role} LOGIN"))
    if app_password:
        literal = connection.scalar(text("SELECT quote_literal(:pw)"), {"pw": app_password})
        # Colons would otherwise be read as bind parameters.
        connection.exec_driver_sql(f"ALTER ROLE {role} PASSWORD {literal}".replace("%", "%%"))
    else:
        connection.execute(text(f"GRANT rds_iam TO {role}"))
    for statement in (
        "REVOKE CREATE ON SCHEMA public FROM PUBLIC",
        f"GRANT CONNECT ON DATABASE {database} TO {role}",
        f"GRANT USAGE ON SCHEMA public TO {role}",
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON documents, ingestions TO {role}",
    ):
        connection.execute(text(statement))


def migrate(settings: CloudSettings, app_user: str, app_password: str | None) -> None:
    engine = make_engine(settings)
    try:
        with engine.begin() as connection:
            connection.execute(text("SET LOCAL statement_timeout = '10min'"))
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
            config = Config(str(ALEMBIC_INI))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            grant_app_role(connection, app_user, app_password)
    finally:
        engine.dispose()


def main() -> None:
    from backend.cloud.logs import configure_logging

    configure_logging("migrate")
    migrate(
        CloudSettings(),
        os.environ.get("APP_DB_USER", "papeer_app"),
        os.environ.get("APP_DB_PASSWORD") or None,
    )
    logger.info("Database migrations applied")


if __name__ == "__main__":
    main()
