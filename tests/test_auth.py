"""Only genuine, current tokens of this Supabase project are accepted."""

import time
import uuid

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException
from jwt import PyJWKClientConnectionError

from backend import config
from backend.auth import Principal, SupabaseAuth
from backend.config import ConfigurationError, ServerSettings, load_server_settings

PROJECT = "https://project.supabase.co"
USER = uuid.uuid4()
KEY = ec.generate_private_key(ec.SECP256R1())
SECRET = "legacy-secret-that-is-long-enough-for-hs256"


class Keys:
    def get_signing_key_from_jwt(self, _token):
        return type("Key", (), {"key": KEY.public_key()})


def _auth(secret="", keys=None):
    settings = ServerSettings("postgresql+psycopg://h/d", "redis://h", PROJECT, "pk", secret)
    return SupabaseAuth(settings, keys or Keys())


def _token(key=KEY, algorithm="ES256", **changes):
    claims = {
        "sub": str(USER),
        "iss": f"{PROJECT}/auth/v1",
        "aud": "authenticated",
        "exp": int(time.time()) + 300,
        **changes,
    }
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm)


def _refused(auth, token, status=401):
    with pytest.raises(HTTPException) as caught:
        auth.verify(token)
    assert caught.value.status_code == status


def test_a_valid_token_gives_the_user_id():
    assert _auth().verify(_token()) == Principal(USER)


def test_only_server_controlled_metadata_makes_an_admin():
    assert _auth().verify(_token(app_metadata={"role": "admin"})).is_admin
    assert not _auth().verify(_token(user_metadata={"role": "admin"})).is_admin
    assert not _auth().verify(_token(role="admin")).is_admin


@pytest.mark.parametrize(
    "changes",
    [
        {"exp": int(time.time()) - 60},
        {"exp": None},
        {"iss": "https://attacker.supabase.co/auth/v1"},
        {"aud": "anon"},
        {"sub": "../../other"},
        {"sub": None},
    ],
)
def test_wrong_claims_are_refused(changes):
    _refused(_auth(), _token(**changes))


def test_forged_tokens_are_refused():
    auth = _auth()
    _refused(auth, _token(key=ec.generate_private_key(ec.SECP256R1())))
    _refused(auth, _token(key=None, algorithm="none"))
    _refused(auth, _token(key=SECRET, algorithm="HS256"))  # legacy mode is off
    _refused(auth, "garbage")


def test_legacy_secret_accepts_only_its_own_tokens():
    auth = _auth(SECRET)
    assert auth.verify(_token(key=SECRET, algorithm="HS256")).user_id == USER
    assert auth.verify(_token()).user_id == USER  # a project in the middle of migrating
    _refused(auth, _token(key="another-secret-that-is-long-enough-too", algorithm="HS256"))


def test_unreachable_keys_are_an_outage_not_a_sign_out():
    class Down:
        def get_signing_key_from_jwt(self, _token):
            raise PyJWKClientConnectionError("down")

    _refused(_auth(keys=Down()), _token(), status=503)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for name, value in {
        "DATABASE_URL": "postgresql://u:p@ep-x-pooler.neon.tech/db?sslmode=require",
        "REDIS_URL": "rediss://default:p@x.upstash.io:6379",
        "SUPABASE_URL": f"{PROJECT}/",
        "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_x",
    }.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def test_server_settings_are_normalized(env):
    settings = load_server_settings()
    assert settings.database_url.startswith("postgresql+psycopg://u:p@ep-x-pooler")
    assert settings.supabase_url == PROJECT


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("DATABASE_URL", "", "DATABASE_URL"),
        ("DATABASE_URL", "mysql://h/d", "postgresql"),
        ("REDIS_URL", "http://h", "redis"),
        ("SUPABASE_URL", "http://project.supabase.co", "supabase"),
        ("SUPABASE_PUBLISHABLE_KEY", "sb_secret_x", "secret key"),
        (
            "SUPABASE_PUBLISHABLE_KEY",
            jwt.encode({"role": "service_role"}, "x" * 32, "HS256"),
            "secret key",
        ),
        ("MAX_DOCUMENTS_PER_USER", "many", "Invalid"),
    ],
)
def test_bad_server_settings_are_refused(env, name, value, message):
    env.setenv(name, value)
    with pytest.raises(ConfigurationError, match=message) as caught:
        load_server_settings()
    assert "sb_secret_x" not in str(caught.value)


def test_the_older_anon_key_is_accepted(env):
    env.setenv("SUPABASE_PUBLISHABLE_KEY", jwt.encode({"role": "anon"}, "x" * 32, "HS256"))
    assert load_server_settings()
