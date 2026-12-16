"""Launch and supervise one isolated project commit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


_SUPERVISOR = Path(__file__).resolve()
WORKSPACE = _SUPERVISOR.parent.parent
COMMIT_SECONDS = 30


def _posix_watchdog_command() -> list[str]:
    flags = [sys.executable, "-B", "-S"]
    if os.name == "posix" and sys.version_info >= (3, 11):
        # The watchdog is stdlib-only; only the worker needs backend and its store.
        # A fixed source path with -P avoids adding the script directory to sys.path.
        return [*flags, "-P", str(_SUPERVISOR)]
    return [*flags, "-m", "backend._commit_supervisor"]


def run_commit(request: dict) -> dict:
    serialized = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if os.name == "nt":
        from backend._windows_commit_process import transact_windows
        command = [sys.executable, "-B", "-S", "-m", "backend._commit_worker", "--stream"]
        return json.loads(transact_windows(serialized, command, WORKSPACE, COMMIT_SECONDS))
    # The transaction protocol and both worker processes use only the standard library.
    result = subprocess.run(
        _posix_watchdog_command(),
        input=serialized, capture_output=True, cwd=WORKSPACE, close_fds=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        return json.loads(result.stdout)
    except ValueError as exc:
        raise OSError("Commit supervisor did not return a result") from exc


def supervise(request: bytes, command: list[str], *, timeout: float = COMMIT_SECONDS) -> bytes:
    if os.name == "nt":
        from backend._windows_commit_process import supervise_windows
        return supervise_windows(request, command, WORKSPACE, timeout)
    try:
        child = subprocess.run(command, input=request, capture_output=True, cwd=WORKSPACE,
                               close_fds=True, timeout=timeout)
        return child.stdout
    except subprocess.TimeoutExpired:
        return b'{"error":"busy","message":"Commit process timed out"}'


def main() -> None:
    try:
        request = sys.stdin.buffer.read()
        output = supervise(request, [sys.executable, "-B", "-S", "-m", "backend._commit_worker"])
        sys.stdout.buffer.write(output or b'{"error":"io","message":"Commit process did not return a result"}')
    except OSError as exc:
        payload = {"error": "busy", "message": str(exc)}
        sys.stdout.buffer.write(json.dumps(payload).encode("utf-8"))


if __name__ == "__main__":
    main()
