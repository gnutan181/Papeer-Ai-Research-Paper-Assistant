"""PostgreSQL engine with pooling, TLS and optional IAM authentication."""

from __future__ import annotations

from functools import lru_cache

import boto3
from sqlalchemy import URL, Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.cloud.settings import CloudSettings


def make_engine(settings: CloudSettings) -> Engine:
    connect_args: dict[str, object] = {
        "connect_timeout": 10,
        # A stuck query or forgotten transaction must not pin locks forever.
        "options": "-c statement_timeout=30000 -c idle_in_transaction_session_timeout=60000",
        "application_name": "papeer",
    }
    if settings.db_ssl_root_cert:
        connect_args |= {"sslmode": "verify-full", "sslrootcert": settings.db_ssl_root_cert}
    engine = create_engine(
        URL.create(
            "postgresql+psycopg",
            username=settings.db_user,
            password=settings.db_password.get_secret_value() if settings.db_password else None,
            host=settings.db_host,
            port=settings.db_port,
            database=settings.db_name,
        ),
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=10,
        # Detect connections dropped by an RDS failover before using them.
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args=connect_args,
    )
    if settings.db_iam_auth:
        rds = boto3.client("rds", region_name=settings.aws_region)

        @event.listens_for(engine, "do_connect")
        def _use_iam_token(_dialect, _record, _args, params) -> None:
            # Tokens last 15 minutes but are only checked when connecting.
            params["password"] = rds.generate_db_auth_token(
                DBHostname=settings.db_host,
                Port=settings.db_port,
                DBUsername=settings.db_user,
            )

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    from backend.cloud.settings import get_cloud_settings

    return make_session_factory(make_engine(get_cloud_settings()))
