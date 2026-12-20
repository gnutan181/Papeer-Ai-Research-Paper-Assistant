"""SQS ingestion queue."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import boto3
from botocore.config import Config
from pydantic import BaseModel, ValidationError

from backend.cloud.logs import correlation_id, safe_correlation_id
from backend.cloud.models import Ingestion
from backend.cloud.settings import CloudSettings

LONG_POLL_SECONDS = 20
MAX_VISIBILITY_SECONDS = 43_200  # SQS limit


class IngestionJob(BaseModel):
    """Message body. PostgreSQL is the source of truth; the ids are for tracing."""

    schema_version: int = 1
    ingestion_id: uuid.UUID
    document_id: uuid.UUID
    user_id: str
    document_version: int
    correlation_id: str


@dataclass(frozen=True)
class ReceivedMessage:
    receipt_handle: str
    message_id: str
    receive_count: int
    job: IngestionJob | None  # None when the body is not a valid job


class IngestionQueue:
    def __init__(self, settings: CloudSettings) -> None:
        self._url = settings.sqs_queue_url
        self._client = boto3.client(
            "sqs",
            region_name=settings.aws_region,
            endpoint_url=settings.sqs_endpoint_url,
            config=Config(
                connect_timeout=5,
                read_timeout=LONG_POLL_SECONDS + 10,
                retries={"max_attempts": 4, "mode": "standard"},
            ),
        )

    def publish(self, ingestion: Ingestion) -> None:
        job = IngestionJob(
            ingestion_id=ingestion.id,
            document_id=ingestion.document_id,
            user_id=ingestion.user_id,
            document_version=ingestion.version,
            correlation_id=safe_correlation_id(ingestion.correlation_id or correlation_id.get()),
        )
        self._client.send_message(QueueUrl=self._url, MessageBody=job.model_dump_json())

    def receive(self, wait_seconds: int = LONG_POLL_SECONDS) -> ReceivedMessage | None:
        response = self._client.receive_message(
            QueueUrl=self._url,
            MaxNumberOfMessages=1,  # one at a time, so none waits invisibly
            WaitTimeSeconds=wait_seconds,
            MessageSystemAttributeNames=["ApproximateReceiveCount"],
        )
        for message in response.get("Messages", []):
            try:
                job = IngestionJob.model_validate_json(message["Body"])
            except ValidationError:
                job = None
            return ReceivedMessage(
                message["ReceiptHandle"],
                message["MessageId"],
                int(message.get("Attributes", {}).get("ApproximateReceiveCount", 1)),
                job,
            )
        return None

    def delete(self, message: ReceivedMessage) -> None:
        self._client.delete_message(QueueUrl=self._url, ReceiptHandle=message.receipt_handle)

    def set_visibility(self, message: ReceivedMessage, seconds: int) -> None:
        self._client.change_message_visibility(
            QueueUrl=self._url,
            ReceiptHandle=message.receipt_handle,
            VisibilityTimeout=max(0, min(seconds, MAX_VISIBILITY_SECONDS)),
        )
