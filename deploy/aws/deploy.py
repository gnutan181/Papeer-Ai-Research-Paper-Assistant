"""Build, push and deploy Papeer to existing ECS services. Creates no AWS resources.

    python deploy/aws/deploy.py push   --config deploy/aws/staging.env
    python deploy/aws/deploy.py deploy --config deploy/aws/staging.env --tag <tag>
    python deploy/aws/deploy.py render --config deploy/aws/staging.env --tag <tag>

push     builds the api, worker and web images, tagged with the git commit, and
         pushes them to the ECR repositories <ECR_REPO_PREFIX>-{api,worker,web}.
deploy   registers the four task definitions for that tag, runs the migration
         task and waits for it to succeed, then rolls the api, worker and web
         services onto the new revisions and waits until they are stable.
render   writes the task definitions to deploy/aws/out/<env>/ without calling AWS.

push and deploy take --dry-run, which prints what would happen and calls nothing.
Needs Docker for push, and AWS credentials (any standard source) for push and deploy.
Works on Windows, macOS and Linux: it needs Python, boto3 and python-dotenv,
all already in this project's dependencies.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASKDEFS = HERE / "taskdefs"
COMPONENTS = ("api", "worker", "web")
TASK_FAMILIES = ("api", "worker", "web", "migrate")
REQUIRED = (
    "PAPEER_ENV",
    "AWS_REGION",
    "AWS_ACCOUNT_ID",
    "ECR_REPO_PREFIX",
    "ECS_CLUSTER",
    "API_SERVICE",
    "WORKER_SERVICE",
    "WEB_SERVICE",
    "PRIVATE_SUBNETS",
    "MIGRATE_SECURITY_GROUPS",
)


class DeployError(Exception):
    pass


# ── Configuration ─────────────────────────────────────────────────────────────


def load_config(path: Path) -> dict[str, str]:
    from dotenv import dotenv_values

    if not path.is_file():
        raise DeployError(
            f"{path} not found. Copy deploy/aws/config.example.env to it."
        )
    config = {key: (value or "").strip() for key, value in dotenv_values(path).items()}
    missing = [key for key in REQUIRED if not config.get(key)]
    if missing:
        raise DeployError(f"{path} is missing: {', '.join(missing)}")
    if config["PAPEER_ENV"] == "local":
        raise DeployError("PAPEER_ENV=local is for Compose only; use staging or prod.")
    return config


def registry(config: dict[str, str]) -> str:
    return f"{config['AWS_ACCOUNT_ID']}.dkr.ecr.{config['AWS_REGION']}.amazonaws.com"


def image(config: dict[str, str], component: str, tag: str) -> str:
    return f"{registry(config)}/{config['ECR_REPO_PREFIX']}-{component}:{tag}"


def render_task_definitions(config: dict[str, str], tag: str) -> dict[str, dict]:
    """Fill the templates in deploy/aws/taskdefs. Every placeholder must be set."""
    values = config | {
        "API_IMAGE": image(config, "api", tag),
        "WORKER_IMAGE": image(config, "worker", tag),
        "WEB_IMAGE": image(config, "web", tag),
    }
    rendered = {}
    for name in TASK_FAMILIES:
        template = Template((TASKDEFS / f"{name}.json").read_text(encoding="utf-8"))
        try:
            text = template.substitute(values)
        except KeyError as exc:
            raise DeployError(
                f"taskdefs/{name}.json needs {exc.args[0]} in the config"
            ) from exc
        except ValueError as exc:
            raise DeployError(
                f"taskdefs/{name}.json has a malformed placeholder: {exc}"
            ) from exc
        empty = [key for key in template.get_identifiers() if not values.get(key)]
        if empty:
            raise DeployError(
                f"taskdefs/{name}.json needs values for: {', '.join(empty)}"
            )
        rendered[name] = json.loads(text)
    return rendered


# ── Git and Docker ────────────────────────────────────────────────────────────


def run(command: list[str], dry_run: bool, **kwargs) -> None:
    print("+ " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True, cwd=ROOT, **kwargs)


def git_tag(allow_dirty: bool) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain") and not allow_dirty:
        raise DeployError(
            "The working tree has uncommitted changes, so the commit would not describe "
            "the image. Commit them, or pass --allow-dirty for a throwaway build."
        )
    tag = git("rev-parse", "--short=12", "HEAD")
    return f"{tag}-dirty" if git("status", "--porcelain") else tag


def push(
    config: dict[str, str], tag: str, platform: str, bake: bool, dry_run: bool
) -> None:
    if not dry_run:
        import boto3

        ecr = boto3.client("ecr", region_name=config["AWS_REGION"])
        names = [f"{config['ECR_REPO_PREFIX']}-{component}" for component in COMPONENTS]
        try:
            ecr.describe_repositories(repositoryNames=names)
        except ecr.exceptions.RepositoryNotFoundException as exc:
            raise DeployError(
                f"Missing ECR repository ({exc}). Create {', '.join(names)} first "
                "(see docs/RUNBOOK.md)."
            ) from exc
        token = ecr.get_authorization_token()["authorizationData"][0][
            "authorizationToken"
        ]
        password = base64.b64decode(token).decode().split(":", 1)[1]
        subprocess.run(
            [
                "docker",
                "login",
                "--username",
                "AWS",
                "--password-stdin",
                registry(config),
            ],
            input=password,
            text=True,
            check=True,
            capture_output=True,
        )
    print(f"+ docker login {registry(config)} (token from ECR)", flush=True)
    common = ["docker", "build", "--platform", platform, "--pull"]
    bake_arg = ["--build-arg", f"BAKE_MODELS={'true' if bake else 'false'}"]
    for target in ("api", "worker"):
        run(
            [
                *common,
                "--target",
                target,
                *bake_arg,
                "-t",
                image(config, target, tag),
                ".",
            ],
            dry_run,
        )
    run([*common, "-t", image(config, "web", tag), "frontend"], dry_run)
    for component in COMPONENTS:
        run(["docker", "push", image(config, component, tag)], dry_run)
    print(
        f"\nPushed tag {tag}. Deploy it with:\n  python deploy/aws/deploy.py deploy "
        f"--config <config> --tag {tag}"
    )


# ── ECS ───────────────────────────────────────────────────────────────────────


def deploy(config: dict[str, str], tag: str, skip_migrate: bool, dry_run: bool) -> None:
    definitions = render_task_definitions(config, tag)
    cluster = config["ECS_CLUSTER"]
    services = {
        "api": config["API_SERVICE"],
        "worker": config["WORKER_SERVICE"],
        "web": config["WEB_SERVICE"],
    }
    if dry_run:
        for name, definition in definitions.items():
            print(
                f"+ register task definition {definition['family']} "
                f"({definition['containerDefinitions'][0]['image']})"
            )
        if not skip_migrate:
            print(f"+ run migrate task on {cluster} and wait for exit code 0")
        for name, service in services.items():
            print(
                f"+ update service {service} to the new {name} revision and wait until stable"
            )
        return

    import boto3

    ecs = boto3.client("ecs", region_name=config["AWS_REGION"])
    ecr = boto3.client("ecr", region_name=config["AWS_REGION"])
    for component in COMPONENTS:  # fail before changing anything
        repository = f"{config['ECR_REPO_PREFIX']}-{component}"
        try:
            ecr.describe_images(repositoryName=repository, imageIds=[{"imageTag": tag}])
        except ecr.exceptions.ImageNotFoundException as exc:
            raise DeployError(
                f"{repository}:{tag} is not in ECR. Run push first."
            ) from exc

    arns = {}
    for name, definition in definitions.items():
        arns[name] = ecs.register_task_definition(**definition)["taskDefinition"][
            "taskDefinitionArn"
        ]
        print(f"Registered {arns[name]}", flush=True)

    if not skip_migrate:
        run_migration(ecs, config, cluster, arns["migrate"])

    for name, service in services.items():
        ecs.update_service(cluster=cluster, service=service, taskDefinition=arns[name])
        print(f"Updating {service} to {arns[name].rsplit('/', 1)[-1]}", flush=True)
    print(
        "Waiting for the services to become stable (the API loads its models first)..."
    )
    waiter = ecs.get_waiter("services_stable")
    waiter.wait(
        cluster=cluster,
        services=list(services.values()),
        WaiterConfig={"Delay": 15, "MaxAttempts": 80},
    )
    print(f"Deployed {tag}.")


def run_migration(
    ecs, config: dict[str, str], cluster: str, task_definition: str
) -> None:
    response = ecs.run_task(
        cluster=cluster,
        taskDefinition=task_definition,
        launchType="FARGATE",
        count=1,
        startedBy="papeer-deploy",
        networkConfiguration={
            "awsvpcConfiguration": {
                "subnets": [
                    s.strip() for s in config["PRIVATE_SUBNETS"].split(",") if s.strip()
                ],
                "securityGroups": [
                    s.strip()
                    for s in config["MIGRATE_SECURITY_GROUPS"].split(",")
                    if s.strip()
                ],
                "assignPublicIp": "DISABLED",
            }
        },
    )
    if response.get("failures") or not response.get("tasks"):
        raise DeployError(
            f"The migration task did not start: {response.get('failures')}"
        )
    task_arn = response["tasks"][0]["taskArn"]
    print(f"Running migrations: {task_arn}", flush=True)
    ecs.get_waiter("tasks_stopped").wait(
        cluster=cluster, tasks=[task_arn], WaiterConfig={"Delay": 10, "MaxAttempts": 90}
    )
    task = ecs.describe_tasks(cluster=cluster, tasks=[task_arn])["tasks"][0]
    container = task["containers"][0]
    if container.get("exitCode") != 0:
        raise DeployError(
            "Migrations failed, so the services were not updated "
            f"(exit code {container.get('exitCode')}, {task.get('stoppedReason')}). "
            f"See the migrate/ log stream in {config.get('LOG_GROUP', 'the log group')}."
        )
    print("Migrations applied.", flush=True)


# ── Command line ──────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("push", "deploy", "render"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name == "push":
            command.add_argument("--tag", help="default: the current git commit")
            command.add_argument("--allow-dirty", action="store_true")
            command.add_argument("--platform", default="linux/amd64")
            command.add_argument(
                "--no-bake", action="store_true", help="skip BAKE_MODELS"
            )
        else:
            command.add_argument("--tag", required=True)
        if name == "deploy":
            command.add_argument("--skip-migrate", action="store_true")
        if name != "render":
            command.add_argument("--dry-run", action="store_true")
        else:
            command.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "push":
            tag = args.tag or git_tag(args.allow_dirty)
            push(config, tag, args.platform, not args.no_bake, args.dry_run)
        elif args.command == "deploy":
            deploy(config, args.tag, args.skip_migrate, args.dry_run)
        else:
            out = args.out or HERE / "out" / config["PAPEER_ENV"]
            out.mkdir(parents=True, exist_ok=True)
            for name, definition in render_task_definitions(config, args.tag).items():
                (out / f"{name}.json").write_text(
                    json.dumps(definition, indent=2) + "\n"
                )
            print(f"Wrote {len(TASK_FAMILIES)} task definitions to {out}")
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"error: command failed with exit code {exc.returncode}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
