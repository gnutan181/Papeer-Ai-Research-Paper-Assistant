"""Run everything for local development: uv run main.py

Starts the API, the Celery workers (main, vision and ocr), the dispatcher and the web UI,
after applying database migrations. Ctrl+C stops them all. If one exits, the
others are stopped too.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
NEXT = FRONTEND / "node_modules" / "next" / "dist" / "bin" / "next"
API_START_TIMEOUT_SECONDS = 180
WINDOWS = os.name == "nt"


def port_in_use(port: int) -> bool:
    for host in ("127.0.0.1", "::1"):
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            continue
    return False


def start(command: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen:
    # On POSIX a new session lets stop() signal the whole process group.
    return subprocess.Popen(command, cwd=cwd, env=env, start_new_session=not WINDOWS)


def stop(process: subprocess.Popen) -> None:
    """Stop a server and the worker processes it started."""
    if WINDOWS:
        if process.poll() is None:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def wait_for_api(api: subprocess.Popen, port: int) -> bool:
    """The page needs the API on its first request, so start the UI after it."""
    deadline = time.monotonic() + API_START_TIMEOUT_SECONDS
    while time.monotonic() < deadline and api.poll() is None:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/health", timeout=2
            ):
                return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def redis_answers(url: str) -> bool:
    import redis

    try:
        with redis.Redis.from_url(url, socket_connect_timeout=5, socket_timeout=5) as client:
            return bool(client.ping())
    except redis.RedisError:
        return False


def prepare() -> bool:
    """Check the settings, reach Redis and update the database tables."""
    from urllib.parse import urlparse

    from backend.config import ConfigurationError, load_server_settings, load_settings

    try:
        load_settings()
        server = load_server_settings()
    except ConfigurationError as exc:
        print(f"{exc}\nSet it in .env; .env.example explains every value.")
        return False

    if not redis_answers(server.redis_url):
        docker = shutil.which("docker")
        local = urlparse(server.redis_url).hostname in {"localhost", "127.0.0.1"}
        if local and docker:
            print("Starting Redis with Docker...", flush=True)
            subprocess.run(
                [docker, "compose", "up", "-d", "--wait", "redis"], cwd=ROOT, check=False
            )
        if not redis_answers(server.redis_url):
            print("Redis is not reachable. Check REDIS_URL, or start Docker and try again.")
            return False

    print("Updating the database tables...", flush=True)
    migration = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=False
    )
    if migration.returncode:
        print("The database is not reachable or could not be updated. Check DATABASE_URL.")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Papeer locally.")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--web-port", type=int, default=3000)
    args = parser.parse_args()

    node, npm = shutil.which("node"), shutil.which("npm")
    if not node or not npm:
        print("Node.js is required for the web UI: https://nodejs.org")
        return 1
    for port in (args.api_port, args.web_port):
        if port_in_use(port):
            print(f"Port {port} is already in use. Stop the server using it first.")
            return 1

    processes: list[subprocess.Popen] = []
    try:
        if not NEXT.exists():
            print("Installing web UI packages (first run only)...", flush=True)
            if subprocess.run([npm, "ci"], cwd=FRONTEND, check=False).returncode:
                return 1
        if not prepare():
            return 1
        print("Starting the API and the background worker...", flush=True)
        api = start(
            [sys.executable, "-m", "uvicorn", "backend.api:app"]
            + ["--port", str(args.api_port)],
            ROOT,
            dict(os.environ),
        )
        processes.append(api)
        # One job at a time per worker: embedding already uses every CPU core.
        # Celery's default pool does not work on Windows and is unsafe with
        # PyTorch on macOS. Figures (a vision model) and scans (Docling) get
        # workers of their own, so they never hold up text uploads.
        pool = ["--concurrency=1"] if sys.platform == "linux" else ["--pool=solo"]
        celery = [sys.executable, "-m", "celery", "-A", "backend.worker", "worker"]
        for command in (
            [*celery, "-Q", "cpu,io", "-n", "main@%h", *pool],
            [*celery, "-Q", "vision", "-n", "vision@%h", *pool],
            [*celery, "-Q", "ocr", "-n", "ocr@%h", *pool],
            [sys.executable, "-m", "backend.dispatcher"],
        ):
            processes.append(start(command, ROOT, dict(os.environ)))
        if not wait_for_api(api, args.api_port):
            print("The API did not start. See the error above.")
            return 1
        print("Starting the web UI...", flush=True)
        web_env = os.environ | {"PAPEER_API_URL": f"http://127.0.0.1:{args.api_port}"}
        processes.append(
            start([node, str(NEXT), "dev", "--port", str(args.web_port)], FRONTEND, web_env)
        )
        print(
            f"\nPapeer: http://localhost:{args.web_port}  (Ctrl+C stops everything)\n",
            flush=True,
        )
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        print("One process stopped, so the others are being stopped too.")
        return 1
    except KeyboardInterrupt:
        print("\nStopping...")
        return 0
    finally:
        for process in reversed(processes):
            stop(process)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
