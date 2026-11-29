#!/usr/bin/env python3
"""Publish the KYL portal through the same public Dev Tunnel as the other kyl pages."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading

import requests

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
PORT = int(os.environ.get("KYL_PORTAL_PORT", "5730"))
CLI = os.environ.get("VIS_CODE_CLI", "code")
# This directory holds token.json and port_forwarding_tunnel.json. The tunnel
# id in that file is what keeps the public host stable across restarts.
CLI_DATA_DIR = os.environ.get(
    "VIS_CLI_DATA_DIR",
    str(Path.home() / ".config" / "kyl_portal"),
)


def main() -> None:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    stopped = threading.Event()
    child = None
    record = {
        "pid": os.getpid(),
        "port": PORT,
        "privacy": "public",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "url": None,
    }

    def save() -> None:
        temporary = RUNTIME / "devtunnel_access.json.tmp"
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(RUNTIME / "devtunnel_access.json")

    def stop(*_) -> None:
        stopped.set()
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (RUNTIME / ".forward.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        local = requests.Session()
        local.trust_env = False
        local.get(f"http://127.0.0.1:{PORT}/api/health", timeout=20).raise_for_status()
        command = [CLI, "tunnel", "forward-internal", "--cli-data-dir", CLI_DATA_DIR, str(PORT)]
        record["command"] = command
        save()
        try:
            for attempt in range(5):
                if stopped.is_set():
                    break
                child = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                record.update(child_pid=child.pid, attempt=attempt + 1, status="connecting")
                save()
                child.stdin.write(json.dumps([{"number": PORT, "privacy": "public", "protocol": "http"}]) + "\n")
                child.stdin.flush()
                for line in child.stdout:
                    print(line, end="", flush=True)
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(message, dict) and message.get("port_format"):
                        record.update(
                            url=message["port_format"].replace("{port}", str(PORT)),
                            status="forwarding",
                        )
                        save()
                        print(record["url"].rstrip("/") + "/causal-ode/", flush=True)
                if child.poll() is None:
                    break
                if stopped.wait(min(5 * (attempt + 1), 20)):
                    break
        finally:
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGINT)
                child.wait(timeout=15)
            record.update(status="stopped", stopped_at=datetime.now(timezone.utc).isoformat())
            save()


if __name__ == "__main__":
    main()
