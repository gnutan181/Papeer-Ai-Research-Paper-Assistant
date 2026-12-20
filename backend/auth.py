"""Supabase Auth: check the access token the browser sends with each request."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from jwt import PyJWKClient, PyJWKClientConnectionError

from backend.config import ServerSettings, load_server_settings

logger = logging.getLogger(__name__)
# Supabase's current signing keys. Fixed here, never taken from the token.
ASYMMETRIC_ALGORITHMS = ["ES256", "RS256", "EdDSA"]


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


@dataclass(frozen=True)
class Principal:
    user_id: uuid.UUID
    is_admin: bool = False


class SupabaseAuth:
    def __init__(self, settings: ServerSettings, keys: PyJWKClient | None = None) -> None:
        self._issuer = f"{settings.supabase_url}/auth/v1"
        self._secret = settings.supabase_jwt_secret
        self._keys = keys or PyJWKClient(
            f"{self._issuer}/.well-known/jwks.json", cache_keys=True, lifespan=600, timeout=5
        )

    def verify(self, token: str) -> Principal:
        """The signed-in user, or an HTTP 401."""
        try:
            if self._secret and jwt.get_unverified_header(token).get("alg") == "HS256":
                key, algorithms = self._secret, ["HS256"]
            else:
                key = self._keys.get_signing_key_from_jwt(token).key
                algorithms = ASYMMETRIC_ALGORITHMS
            claims = jwt.decode(
                token,
                key,
                algorithms=algorithms,
                audience="authenticated",
                issuer=self._issuer,
                leeway=10,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
            # Only the server can change app_metadata, unlike user_metadata.
            roles = claims.get("app_metadata") or {}
            return Principal(uuid.UUID(claims["sub"]), roles.get("role") == "admin")
        except PyJWKClientConnectionError:
            logger.error("Supabase signing keys are unavailable")
            raise HTTPException(503, "Sign-in is temporarily unavailable.") from None
        except (jwt.PyJWTError, ValueError, AttributeError) as exc:
            logger.info("Rejected access token (%s)", type(exc).__name__)
            raise _unauthorized("Your session has expired. Please sign in again.") from None


@lru_cache(maxsize=1)
def get_auth() -> SupabaseAuth:
    return SupabaseAuth(load_server_settings())


def current_principal(request: Request) -> Principal:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise _unauthorized("Please sign in.")
    return get_auth().verify(token)


def current_user(principal: Annotated[Principal, Depends(current_principal)]) -> uuid.UUID:
    """FastAPI dependency for every route that touches a user's data."""
    return principal.user_id


def current_admin(principal: Annotated[Principal, Depends(current_principal)]) -> uuid.UUID:
    """Users whose app_metadata in Supabase is {"role": "admin"}."""
    if not principal.is_admin:
        raise HTTPException(403, "Administrators only.")
    return principal.user_id
