"""deploy/aws/deploy.py: rendering and dry runs, without AWS or Docker."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "deploy" / "aws" / "config.example.env"


@pytest.fixture(scope="module")
def deploy():
    spec = importlib.util.spec_from_file_location(
        "papeer_deploy", ROOT / "deploy/aws/deploy.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_config_renders_every_task_definition(deploy):
    config = deploy.load_config(EXAMPLE)
    rendered = deploy.render_task_definitions(config, "abc123")
    assert set(rendered) == {"api", "worker", "web", "migrate"}
    for name, definition in rendered.items():
        text = json.dumps(definition)
        assert "${" not in text, name
        assert definition["family"] == f"papeer-staging-{name}"
        container = definition["containerDefinitions"][0]
        expected = "api" if name == "migrate" else name
        assert container["image"].endswith(f"/papeer-{expected}:abc123")
        assert (
            container["logConfiguration"]["options"]["awslogs-group"]
            == "/papeer/staging"
        )


def test_secrets_are_references_not_values(deploy):
    rendered = deploy.render_task_definitions(deploy.load_config(EXAMPLE), "t")
    api, worker, migrate = (
        rendered[n]["containerDefinitions"][0] for n in ("api", "worker", "migrate")
    )
    for container in (api, worker, migrate):
        names = {item["name"] for item in container["environment"]}
        assert not names & {
            "GROQ_API_KEY",
            "TAVILY_API_KEY",
            "QDRANT_API_KEY",
            "DB_PASSWORD",
        }
        assert all(
            s["valueFrom"].startswith("arn:aws:secretsmanager:")
            for s in container["secrets"]
        )
    # The worker never searches the web; the migration only needs the database owner.
    assert "TAVILY_API_KEY" not in {s["name"] for s in worker["secrets"]}
    assert {s["name"] for s in migrate["secrets"]} == {"DB_USER", "DB_PASSWORD"}
    assert migrate["command"] == ["python", "-m", "backend.cloud.migrate"]
    assert worker["stopTimeout"] == 120  # the worker needs it to release a job


def test_settings_in_task_definitions_are_valid_cloud_settings(deploy, monkeypatch):
    """What ECS passes must satisfy backend.cloud.settings for api, worker and migrate."""
    from backend.cloud.settings import CloudSettings

    rendered = deploy.render_task_definitions(deploy.load_config(EXAMPLE), "t")
    for name in ("api", "worker", "migrate"):
        container = rendered[name]["containerDefinitions"][0]
        values = {item["name"]: item["value"] for item in container["environment"]}
        values |= {
            item["name"]: "from-secrets-manager" for item in container["secrets"]
        }
        settings = CloudSettings(
            _env_file=None, **{k.lower(): v for k, v in values.items()}
        )
        assert settings.papeer_env == "staging" and settings.auth_mode == "cognito"


def test_missing_values_are_named(deploy, tmp_path):
    text = EXAMPLE.read_text().replace("S3_BUCKET=", "S3_BUCKET_UNUSED=")
    config_path = tmp_path / "staging.env"
    config_path.write_text(text)
    with pytest.raises(deploy.DeployError, match="S3_BUCKET"):
        deploy.render_task_definitions(deploy.load_config(config_path), "t")


def test_local_environment_is_refused(deploy, tmp_path):
    config_path = tmp_path / "local.env"
    config_path.write_text(
        EXAMPLE.read_text().replace("PAPEER_ENV=staging", "PAPEER_ENV=local")
    )
    with pytest.raises(deploy.DeployError, match="local"):
        deploy.load_config(config_path)


def test_dry_runs_call_neither_aws_nor_docker(deploy, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "boto3", None)  # importing it would fail
    monkeypatch.setattr(
        deploy.subprocess, "run", lambda *a, **k: pytest.fail("ran a command")
    )
    assert (
        deploy.main(["deploy", "--config", str(EXAMPLE), "--tag", "t", "--dry-run"])
        == 0
    )
    assert (
        deploy.main(["push", "--config", str(EXAMPLE), "--tag", "t", "--dry-run"]) == 0
    )
    out = capsys.readouterr().out
    assert "run migrate task" in out and "update service papeer-staging-worker" in out
    assert (
        "docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/papeer-web:t" in out
    )
