"""Cognito access-token validation."""

from __future__ import annotations

import logging
import re
from typing import Protocol

import jwt
from fastapi import Request
from jwt import PyJWKClient, PyJWKClientConnectionError

from backend.cloud.errors import AuthenticationError, ServiceUnavailableError
from backend.cloud.settings import CloudSettings

logger = logging.getLogger(__name__)
DEV_USER_HEADER = "x-dev-user"
_USER_ID = re.compile(r"[A-Za-z0-9-]{1,128}")  # also safe inside an S3 key


class Authenticator(Protocol):
    def user_id(self, request: Request) -> str: ...


class CognitoAuthenticator:
    def __init__(self, settings: CloudSettings, keys: PyJWKClient | None = None) -> None:
        self._issuer = settings.cognito_issuer
        self._client_id = settings.cognito_client_id
        self._keys = keys or PyJWKClient(
            f"{self._issuer}/.well-known/jwks.json", cache_keys=True, lifespan=3600, timeout=5
        )

    def user_id(self, request: Request) -> str:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise AuthenticationError("Please sign in.")
        try:
            key = self._keys.get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token,
                key,
                algorithms=["RS256"],  # never taken from the token itself
                issuer=self._issuer,
                leeway=10,
                # Access tokens carry client_id instead of aud; checked below.
                options={"require": ["exp", "iss", "sub"], "verify_aud": False},
            )
        except PyJWKClientConnectionError as exc:
            logger.error("Cognito signing keys are unavailable")
            raise ServiceUnavailableError("Sign-in is temporarily unavailable.") from exc
        except jwt.PyJWTError as exc:
            logger.info("Rejected access token", extra={"reason": type(exc).__name__})
            raise AuthenticationError("Your session has expired. Please sign in again.") from exc
        subject = claims["sub"]
        if (
            claims.get("token_use") != "access"
            or claims.get("client_id") != self._client_id
            or not _USER_ID.fullmatch(subject)
        ):
            raise AuthenticationError("This token is not valid for Papeer.")
        return subject


class DevAuthenticator:
    """Trusts a header. CloudSettings refuses it unless PAPEER_ENV=local."""

    def user_id(self, request: Request) -> str:
        user = request.headers.get(DEV_USER_HEADER, "local-user")
        if not _USER_ID.fullmatch(user):
            raise AuthenticationError("Invalid development user.")
        return user


def make_authenticator(settings: CloudSettings) -> Authenticator:
    if settings.auth_mode == "dev":
        return DevAuthenticator()
    return CognitoAuthenticator(settings)
