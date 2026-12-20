"""Alembic environment. Connection details come from CloudSettings, never alembic.ini."""

from alembic import context

from backend.cloud.db import make_engine
from backend.cloud.models import Base
from backend.cloud.settings import get_cloud_settings


def run(connection) -> None:
    context.configure(
        connection=connection, target_metadata=Base.metadata, compare_type=True
    )
    with context.begin_transaction():
        context.run_migrations()


# backend.cloud.migrate passes its own connection, which holds a lock.
if (shared := context.config.attributes.get("connection")) is not None:
    run(shared)
else:
    with make_engine(get_cloud_settings()).connect() as own:
        run(own)
