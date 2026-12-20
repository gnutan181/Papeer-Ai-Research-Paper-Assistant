"""Private S3 storage for uploaded files."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from backend.cloud.errors import PermanentIngestionError
from backend.cloud.settings import CloudSettings

_MISSING = {"404", "NoSuchKey", "NotFound"}


@dataclass(frozen=True)
class UploadTarget:
    """A pre-signed PUT. The caller must send exactly these headers."""

    url: str
    headers: dict[str, str]
    expires_in: int


class DocumentStorage:
    def __init__(self, settings: CloudSettings) -> None:
        self._bucket = settings.s3_bucket
        self._ttl = settings.upload_url_ttl_seconds
        self._client = self._make_client(settings, settings.s3_endpoint_url)
        # Only differs in Compose, where the browser uses another host name.
        public = settings.s3_public_endpoint_url
        self._signer = self._make_client(settings, public) if public else self._client

    @staticmethod
    def _make_client(settings: CloudSettings, endpoint_url: str | None):
        return boto3.client(
            "s3",
            region_name=settings.aws_region,
            # Without an explicit regional endpoint, pre-signed URLs use the
            # global host, which redirects (and breaks CORS) for new buckets.
            endpoint_url=endpoint_url or f"https://s3.{settings.aws_region}.amazonaws.com",
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path" if endpoint_url else "virtual"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                connect_timeout=5,
                read_timeout=60,
                retries={"max_attempts": 4, "mode": "standard"},
            ),
        )

    def create_upload(self, key: str, sha256_hex: str, size: int) -> UploadTarget:
        """A URL that accepts only these exact bytes, for a limited time.

        Size and SHA-256 are part of the signature, so a leaked or reused URL
        cannot store a larger file or replace the content after validation.
        """
        checksum = base64.b64encode(bytes.fromhex(sha256_hex)).decode()
        url = self._signer.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self._bucket,
                "Key": key,
                "ContentLength": size,
                "ChecksumSHA256": checksum,
            },
            ExpiresIn=self._ttl,
        )
        return UploadTarget(url, {"x-amz-checksum-sha256": checksum}, self._ttl)

    def size(self, key: str) -> int | None:
        """The object's size, or None when it was not uploaded."""
        try:
            return self._client.head_object(Bucket=self._bucket, Key=key)["ContentLength"]
        except ClientError as exc:
            if exc.response["Error"]["Code"] in _MISSING:
                return None
            raise

    def download(self, key: str, sha256_hex: str, max_bytes: int) -> bytes:
        """Fetch and verify a file. The hash is re-checked rather than assumed."""
        try:
            body = self._client.get_object(Bucket=self._bucket, Key=key)["Body"]
        except ClientError as exc:
            if exc.response["Error"]["Code"] in _MISSING:
                raise PermanentIngestionError(
                    "file_missing", "The uploaded file is missing. Please upload it again."
                ) from exc
            raise
        with body:
            data = body.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise PermanentIngestionError("file_too_large", "The uploaded file is too large.")
        if hashlib.sha256(data).hexdigest() != sha256_hex:
            raise PermanentIngestionError(
                "checksum_mismatch", "The uploaded file was damaged. Please upload it again."
            )
        return data

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self._bucket, Key=key)
