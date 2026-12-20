"""The cloud API against real PostgreSQL, S3 and SQS emulators."""

from __future__ import annotations

import hashlib
import json
import time
import uuid

import jwt
import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from backend import services
from backend.cloud import app as cloud_app
from backend.cloud.auth import CognitoAuthenticator
from backend.cloud.settings import CloudSettings
from backend.config import Settings
from tests.cloud.conftest import make_settings

POOL = "us-east-1_TestPool1"
CLIENT = "test-client"
RAG = Settings("g", "https://q.example.test", "q", "t", guardrails_enabled=False, max_file_size_mb=1)


class Keys:
    """Stands in for Cognito's published signing keys."""

    def __init__(self):
        self.private = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def get_signing_key_from_jwt(self, _token):
        return type("Key", (), {"key": self.private.public_key()})

    def token(self, user, key=None, algorithm="RS256", **changes):
        claims = {
            "sub": user,
            "iss": f"https://cognito-idp.us-east-1.amazonaws.com/{POOL}",
            "exp": int(time.time()) + 300,
            "token_use": "access",
            "client_id": CLIENT,
            **changes,
        }
        if algorithm == "none":
            return jwt.encode(claims, None, algorithm="none")
        return jwt.encode(claims, key or self.private, algorithm=algorithm)


@pytest.fixture(scope="module")
def keys():
    return Keys()


@pytest.fixture
def settings(database, queues, bucket):
    return make_settings(
        database,
        auth_mode="cognito",
        cognito_user_pool_id=POOL,
        cognito_client_id=CLIENT,
        s3_bucket=bucket,
        sqs_queue_url=queues[1],
        cors_allowed_origins="https://app.example.test",
    )


@pytest.fixture
def client(settings, keys, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "papeer-local")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "papeer-local-secret")
    app = cloud_app.create_app(settings, RAG, CognitoAuthenticator(settings, keys))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def auth(keys, user):
    return {"Authorization": f"Bearer {keys.token(user)}"}


def messages(queues):
    sqs, url, _ = queues
    found = sqs.receive_message(QueueUrl=url, MaxNumberOfMessages=10, WaitTimeSeconds=1)
    return [json.loads(item["Body"]) for item in found.get("Messages", [])]


def register(client, auth, data=b"hello", name="paper.txt"):
    body = {
        "filename": name,
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    return client.post("/api/v1/documents", json=body, headers=auth)


def complete(client, auth, document):
    path = f"/api/v1/documents/{document['id']}/versions/{document['version']}/complete"
    return client.post(path, headers=auth)


# ── Authentication ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "changes",
    [
        {"exp": int(time.time()) - 60},
        {"iss": "https://cognito-idp.us-east-1.amazonaws.com/us-east-1_Attacker"},
        {"client_id": "another-app"},
        {"token_use": "id"},
        {"sub": "../../other"},
    ],
    ids=["expired", "other-pool", "other-app", "id-token", "unsafe-subject"],
)
def test_wrong_tokens_are_refused(client, keys, user, changes):
    headers = {"Authorization": f"Bearer {keys.token(user, **changes)}"}
    response = client.get("/api/v1/documents", headers=headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_forged_signatures_are_refused(client, keys, user):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = [
        keys.token(user, key=other),
        keys.token(user, key="x" * 32, algorithm="HS256"),
        keys.token(user, algorithm="none"),
        "garbage",
    ]
    for token in forged:
        headers = {"Authorization": f"Bearer {token}"}
        assert client.get("/api/v1/documents", headers=headers).status_code == 401


def test_every_user_route_requires_a_token(client):
    public = {"/healthz", "/readyz", "/api/config", "/openapi.json"}
    checked = 0
    for path, operations in client.app.openapi()["paths"].items():
        for method in operations:
            if path in public:
                continue
            url = path.replace("{document_id}", str(uuid.uuid4())).replace("{version}", "1")
            response = client.request(method, url)
            assert response.status_code in {401, 422}, (method, path)
            if response.status_code == 401:
                checked += 1
    assert checked >= 6
    for path, body in {
        "/api/chat": {"message": "hi"},
        "/api/btw": {"query": "hi"},
        "/api/v1/documents/urls": {"text": "https://example.org"},
        "/api/v1/documents/arxiv": {"query": "1706.03762"},
        "/api/v1/documents": {"filename": "a.txt", "size_bytes": 1, "sha256": "a" * 64},
    }.items():
        assert client.post(path, json=body).status_code == 401, path


@pytest.mark.parametrize(
    "bad",
    [
        {"papeer_env": "production", "auth_mode": "dev"},
        {"papeer_env": "production", "auth_mode": "cognito", "cognito_user_pool_id": ""},
        {"cors_allowed_origins": "*"},
        {"db_password": None},
        {"lease_seconds": 60, "heartbeat_seconds": 45},
    ],
)
def test_unsafe_settings_are_refused(bad):
    values = {"db_host": "h", "db_password": "p", "s3_bucket": "b", "sqs_queue_url": "q"}
    values |= {"papeer_env": "local", "auth_mode": "dev", **bad}
    with pytest.raises(ValueError):
        CloudSettings(_env_file=None, **values)


# ── Uploading ─────────────────────────────────────────────────────────────────


def test_upload_goes_to_s3_and_is_queued_once(client, auth, queues, user):
    response = register(client, auth)
    assert response.status_code == 201
    body = response.json()
    document, target = body["document"], body["upload"]
    assert document["status"] == "PENDING_UPLOAD"
    assert complete(client, auth, document).status_code == 409  # nothing uploaded yet

    assert requests.put(target["url"], data=b"hello", headers=target["headers"]).ok
    for _ in range(3):
        done = complete(client, auth, document)
        assert (done.status_code, done.json()["status"]) == (202, "QUEUED")
    (job,) = messages(queues)
    assert job["ingestion_id"] == document["ingestion_id"]
    assert (job["user_id"], job["document_version"]) == (user, 1)

    again = register(client, auth)
    assert again.status_code == 200
    assert again.json()["document"]["id"] == document["id"]
    assert again.json()["upload"] is None


def test_the_upload_url_accepts_only_the_declared_file(client, auth):
    target = register(client, auth).json()["upload"]
    assert requests.put(target["url"], data=b"x" * 500, headers=target["headers"]).status_code == 403
    assert requests.put(target["url"], data=b"hello").status_code == 403
    moved = target["url"].replace("/documents/", "/documents/other-", 1)
    assert requests.put(moved, data=b"hello", headers=target["headers"]).status_code == 403
    assert requests.get(target["url"]).status_code == 403


def test_bad_uploads_are_refused(client, auth):
    assert register(client, auth, name="virus.exe").status_code == 400
    assert register(client, auth, data=b"x" * (1024 * 1024 + 1)).status_code == 400
    bad = client.post(
        "/api/v1/documents",
        json={"filename": "a.txt", "size_bytes": 1, "sha256": "SECRET-VALUE"},
        headers=auth,
    )
    assert bad.status_code == 422
    assert "SECRET-VALUE" not in bad.text


def test_users_cannot_reach_each_others_documents(client, auth, keys):
    document = register(client, auth).json()["document"]
    other = {"Authorization": f"Bearer {keys.token('another-user')}"}
    path = f"/api/v1/documents/{document['id']}"
    assert client.get(path, headers=other).status_code == 404
    assert client.delete(path, headers=other).status_code == 404
    assert client.post(f"{path}/retry", headers=other).status_code == 404
    assert complete(client, other, document).status_code == 404
    assert client.get("/api/v1/documents", headers=other).json() == []
    assert client.get(path, headers=auth).status_code == 200


def test_urls_and_arxiv_papers_are_queued(client, auth, queues):
    body = {"text": "https://example.org/a\nhttps://example.org/a\nhttps://example.org/b"}
    response = client.post("/api/v1/documents/urls", json=body, headers=auth)
    assert (response.status_code, len(response.json())) == (202, 2)
    arxiv = client.post("/api/v1/documents/arxiv", json={"query": "1706.03762"}, headers=auth)
    assert arxiv.json()["document"]["status"] == "QUEUED"
    assert len(messages(queues)) == 3
    insecure = {"text": "http://169.254.170.2/credentials"}
    assert client.post("/api/v1/documents/urls", json=insecure, headers=auth).status_code == 400


def test_a_queue_outage_does_not_lose_the_job(client, auth, queues, monkeypatch):
    queue = client.app.state.service._queue

    def down(_ingestion):
        raise ConnectionError("SQS down")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "publish", down)
        response = client.post("/api/v1/documents/arxiv", json={"query": "x"}, headers=auth)
    assert response.status_code == 202
    assert messages(queues) == []
    document_id = response.json()["document"]["id"]
    # Asking again (or the worker's sweep) sends the message that is still owed.
    client.post("/api/v1/documents/arxiv", json={"query": "x"}, headers=auth)
    assert [job["document_id"] for job in messages(queues)] == [document_id]


# ── Questions ─────────────────────────────────────────────────────────────────


def test_chat_searches_only_the_users_ready_documents(client, auth, user, monkeypatch):
    register(client, auth)  # not ready, so not searchable
    seen = {}

    def answer(_graph, question, _history, session_id, document_scope):
        seen.update(question=question, session_id=session_id, scope=document_scope)
        return "ok"

    monkeypatch.setattr(cloud_app, "get_graph", lambda: None)
    monkeypatch.setattr(services, "answer_question", answer)
    response = client.post("/api/chat", json={"message": "hi"}, headers=auth)
    assert response.json() == {"answer": "ok", "error": False}
    assert seen == {"question": "hi", "session_id": user, "scope": {}}


# ── HTTP behaviour ────────────────────────────────────────────────────────────


def test_correlation_id_reaches_the_response_and_the_job(client, auth, queues):
    headers = {**auth, "X-Request-ID": "trace-123"}
    response = client.post("/api/v1/documents/arxiv", json={"query": "y"}, headers=headers)
    assert response.headers["X-Request-ID"] == "trace-123"
    assert messages(queues)[0]["correlation_id"] == "trace-123"
    forged = client.get("/healthz", headers={"X-Request-ID": 'a" injected: "b'})
    assert "injected" not in forged.headers["X-Request-ID"]


def test_unexpected_errors_hide_details(client, auth, monkeypatch):
    def broken(_user):
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr(client.app.state.service, "list", broken)
    response = client.get("/api/v1/documents", headers=auth)
    assert response.status_code == 500
    assert "hunter2" not in response.text


def test_oversized_bodies_are_cut_off(client):
    def chunks():
        for _ in range(12):
            yield b"x" * 1024 * 1024

    assert client.post("/api/chat", content=chunks()).status_code == 413


def test_cors_allows_only_the_web_app(client):
    def preflight(origin):
        headers = {"Origin": origin, "Access-Control-Request-Method": "GET"}
        return client.options("/api/v1/documents", headers=headers).headers

    allowed = "access-control-allow-origin"
    assert preflight("https://app.example.test")[allowed] == "https://app.example.test"
    assert allowed not in preflight("https://evil.example.test")


def test_health_endpoints(client, monkeypatch):
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200

    def down():
        raise ConnectionError

    monkeypatch.setattr(client.app.state.service, "ping", down)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 503
