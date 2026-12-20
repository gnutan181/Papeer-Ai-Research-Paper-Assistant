"""Object storage adapters; local storage remains the no-credential default."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Protocol


def is_missing(exc: BaseException) -> bool:
    """Whether a get() failed because there is no such object."""
    if isinstance(exc, FileNotFoundError):
        return True
    response = getattr(exc, "response", None)
    code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
    return code in {"404", "NoSuchKey", "NotFound"}


class AssetStore(Protocol):
    def put(
        self, data: bytes, key: str | None = None, content_type: str = "image/png"
    ) -> str: ...
    def put_file(self, file: BinaryIO, key: str, content_type: str) -> None: ...
    def download(self, key: str, target: Path) -> None: ...
    def get(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...
    def get_access_url(self, key: str) -> str: ...


class LocalAssetStore:
    def __init__(self, root: str = "./data/assets") -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents and path != self.root:
            raise ValueError("Invalid asset key")
        return path

    def put(
        self, data: bytes, key: str | None = None, content_type: str = "image/png"
    ) -> str:
        del content_type
        key = key or f"{hashlib.sha256(data).hexdigest()}.bin"
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Never leave half a file behind for a reader or after a crash.
        partial = self._partial()
        try:
            partial.write_bytes(data)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        return key

    def _partial(self) -> Path:
        # Short and at the top: long names exceed the path limit of Windows.
        return self.root / f"{uuid.uuid4().hex[:12]}.partial"

    def put_file(self, file: BinaryIO, key: str, content_type: str) -> None:
        del content_type
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._partial()
        try:
            with partial.open("wb") as target:
                shutil.copyfileobj(file, target)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    def download(self, key: str, target: Path) -> None:
        shutil.copyfile(self._path(key), target)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def get_access_url(self, key: str) -> str:
        return self._path(key).as_uri()


class R2AssetStore:
    def __init__(
        self,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str,
        public_base_url: str = "",
    ) -> None:
        import boto3
        from botocore.config import Config

        self.client = boto3.session.Session().client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name="auto",
            config=Config(
                signature_version="s3v4",
                # R2 does not accept every checksum newer boto3 adds by default.
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                connect_timeout=10,
                read_timeout=60,
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )
        self.bucket, self.public_base_url = bucket, public_base_url.rstrip("/")

    def put(
        self, data: bytes, key: str | None = None, content_type: str = "image/png"
    ) -> str:
        key = key or f"{hashlib.sha256(data).hexdigest()}.bin"
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )
        return key

    def put_file(self, file: BinaryIO, key: str, content_type: str) -> None:
        """Stream a file, without loading it into memory."""
        self.client.upload_fileobj(
            file, self.bucket, key, ExtraArgs={"ContentType": content_type}
        )

    def download(self, key: str, target: Path) -> None:
        self.client.download_file(self.bucket, key, str(target))

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def list_objects(self, prefix: str) -> Iterator[tuple[str, datetime]]:
        """Every (key, last modified) under a prefix, across result pages."""
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        for page in pages:
            for item in page.get("Contents", []):
                yield item["Key"], item["LastModified"]

    def get_access_url(self, key: str) -> str:
        if self.public_base_url:
            return f"{self.public_base_url}/{key}"
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=300
        )
