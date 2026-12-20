"""Fixtures for tests against the Compose services.

Start them with: docker compose up -d --wait postgres qdrant s3 sqs

Without them these tests are skipped, unless PAPEER_REQUIRE_SERVICES=1 (use it
in CI, so a broken service cannot look like a pass). Each run creates its own
database, queues, bucket and collections, and drops them afterwards.
"""

from __future__ import annotations

import json
import os
import uuid

import boto3
import pytest
from sqlalchemy import create_engine, text

from backend.cloud.db import make_engine, make_session_factory
from backend.cloud.migrate import migrate
from backend.cloud.repository import Repository
from backend.cloud.settings import CloudSettings

OWNER_URL = "postgresql+psycopg://papeer_owner:papeer-owner-local@127.0.0.1:55432"
APP_PASSWORD = "app%pass'word:1"  # characters that break naive quoting
SQS_URL = "http://127.0.0.1:9324"
S3_URL = "http://127.0.0.1:9000"
AWS = {
    "region_name": "us-east-1",
    "aws_access_key_id": "papeer-local",
    "aws_secret_access_key": "papeer-local-secret",
}


def _unavailable(exc: Exception) -> None:
    if os.getenv("PAPEER_REQUIRE_SERVICES") == "1":
        raise exc
    pytest.skip(f"Compose services are not running ({type(exc).__name__})")


@pytest.fixture(scope="session")
def database():
    """A migrated, empty database; yields its name."""
    name = f"papeer_test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(f"{OWNER_URL}/papeer", isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            connection.execute(text(f"CREATE DATABASE {name}"))
    except Exception as exc:  # noqa: BLE001
        _unavailable(exc)
    owner = make_settings(name, db_user="papeer_owner", db_password="papeer-owner-local")
    app_user = f"{name}_app"
    migrate(owner, app_user, APP_PASSWORD)
    yield name
    with admin.connect() as connection:
        connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        connection.execute(text(f"DROP ROLE {app_user}"))
    admin.dispose()


def make_settings(database: str, **overrides) -> CloudSettings:
    values = {
        "papeer_env": "local",
        "auth_mode": "dev",
        "db_host": "127.0.0.1",
        "db_port": 55432,
        "db_name": database,
        "db_user": f"{database}_app",
        "db_password": APP_PASSWORD,
        "s3_bucket": "unused",
        "s3_endpoint_url": S3_URL,
        "sqs_queue_url": "unused",
        "sqs_endpoint_url": SQS_URL,
        **overrides,
    }
    return CloudSettings(_env_file=None, **values)


@pytest.fixture
def sessions(database):
    engine = make_engine(make_settings(database, db_pool_size=20))
    yield make_session_factory(engine)
    engine.dispose()


@pytest.fixture
def repository(sessions) -> Repository:
    return Repository(sessions)


@pytest.fixture
def user() -> str:
    return f"user-{uuid.uuid4()}"


@pytest.fixture
def queues():
    """A main queue and its DLQ with short timings: (sqs, queue_url, dlq_url)."""
    sqs = boto3.client("sqs", endpoint_url=SQS_URL, **AWS)
    suffix = uuid.uuid4().hex[:10]
    try:
        dlq = sqs.create_queue(QueueName=f"dlq-{suffix}")["QueueUrl"]
    except Exception as exc:  # noqa: BLE001
        _unavailable(exc)
    arn = sqs.get_queue_attributes(QueueUrl=dlq, AttributeNames=["QueueArn"])
    queue = sqs.create_queue(
        QueueName=f"main-{suffix}",
        Attributes={
            "VisibilityTimeout": "30",
            "RedrivePolicy": json.dumps(
                {"deadLetterTargetArn": arn["Attributes"]["QueueArn"], "maxReceiveCount": "3"}
            ),
        },
    )["QueueUrl"]
    yield sqs, queue, dlq
    sqs.delete_queue(QueueUrl=queue)
    sqs.delete_queue(QueueUrl=dlq)


@pytest.fixture
def bucket():
    s3 = boto3.client("s3", endpoint_url=S3_URL, **AWS)
    name = f"test-{uuid.uuid4().hex[:10]}"
    try:
        s3.create_bucket(Bucket=name)
    except Exception as exc:  # noqa: BLE001
        _unavailable(exc)
    yield name
    for item in s3.list_objects_v2(Bucket=name).get("Contents", []):
        s3.delete_object(Bucket=name, Key=item["Key"])
    s3.delete_bucket(Bucket=name)
