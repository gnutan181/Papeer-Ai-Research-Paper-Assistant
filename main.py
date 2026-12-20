"""Run the Python API and the web UI together: uv run main.py

Ctrl+C stops both. If either one exits, the other is stopped too.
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Papeer API and web UI.")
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
        print("Starting the API...", flush=True)
        api = start(
            [sys.executable, "-m", "uvicorn", "backend.api:app"]
            + ["--port", str(args.api_port)],
            ROOT,
            dict(os.environ),
        )
        processes.append(api)
        if not wait_for_api(api, args.api_port):
            print("The API did not start. See the error above.")
            return 1
        print("Starting the web UI...", flush=True)
        web_env = os.environ | {"PAPEER_API_URL": f"http://127.0.0.1:{args.api_port}"}
        processes.append(
            start([node, str(NEXT), "dev", "--port", str(args.web_port)], FRONTEND, web_env)
        )
        print(
            f"\nPapeer: http://localhost:{args.web_port}  (Ctrl+C stops both)\n",
            flush=True,
        )
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        print("One server stopped, so the other is being stopped too.")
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
