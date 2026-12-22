"""Ask Freefall what it would do with a text command. Dry run only: nothing is ever executed.

    uv run python -m silent_dive.freefall "scroll down a page"
"""

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from websockets.sync.client import connect

from . import VENDOR

REPO = VENDOR / "freefall"
NO_INSTANT = "silent-dive-no-instant-command"
NO_INSTANT_LINE = f'done "{NO_INSTANT}"'
# A blank frame, never a screenshot. Its size sets the planned coordinates.
FRAME = cv2.imencode(".jpg", np.full((720, 1280, 3), 128, np.uint8))[1].tobytes()


def _python() -> Path:
    """Freefall's own environment: its pinned dependencies only; its source is run in place."""
    venv = REPO / ".venv"
    python = venv / "bin" / "python"
    if not python.exists():
        subprocess.run(["uv", "venv", "--quiet", str(venv)], check=True)
    # Installs only what is missing, and writes nothing to the vendored tree outside .venv.
    subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(python),
                    "-r", str(REPO / "pyproject.toml")], check=True)
    return python


class Brain:
    """A Freefall brain on loopback that lives as long as the `with` block."""

    def __init__(self, provider: str = "fake", decider: str = "fake", env: dict[str, str] | None = None):
        python = _python()
        # A throwaway HOME (short, for the unix socket) and a bare environment: no user config, only the keys in `env`.
        self._home = tempfile.mkdtemp(prefix="sd-", dir="/tmp")
        self._proc = None
        try:
            script = Path(self._home, "script.txt")
            script.write_text(NO_INSTANT_LINE + "\n")  # what the fake planner says if no instant command matched
            # Only for "fake": the file would also replace the script of "fake:demo".
            fake = {"FREEFALL_FAKE_SCRIPT_FILE": str(script)} if provider == "fake" else {}
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            self.url = f"ws://127.0.0.1:{port}/v1/session"
            with open(Path(self._home, "brain.log"), "w") as log:
                # EXIT_WITH_APP: the brain quits when our end of stdin closes, even if we are killed.
                self._proc = subprocess.Popen(
                    [str(python), "-m", "freefall", "serve", "--host", "127.0.0.1", "--port", str(port),
                     "--provider", provider, "--decider", decider],
                    cwd=self._home, stdin=subprocess.PIPE, stdout=log, stderr=log,
                    start_new_session=True,  # Ctrl-C stops a request, not the brain kept for the next one
                    env={"HOME": self._home, "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO / "src"),
                         "PYTHONDONTWRITEBYTECODE": "1", "FREEFALL_EXIT_WITH_APP": "1", **fake, **(env or {})})
            self._wait(port)
        except BaseException:
            self.close()
            raise

    def _wait(self, port: int) -> None:
        end = time.monotonic() + 30
        while time.monotonic() < end and self._proc.poll() is None:
            try:
                with connect(self.url, proxy=None):
                    return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("Freefall did not start:\n" + Path(self._home, "brain.log").read_text()[-2000:])

    def plan(self, text: str) -> list[str] | None:
        """The command lines Freefall plans for `text`, or None when it has no instant command."""
        with connect(self.url, proxy=None) as ws:
            def send(kind, **data):
                ws.send(json.dumps({"type": kind, "data": data}))

            def recv(timeout=10):
                return json.loads(ws.recv(timeout))

            # The mode is written here and nowhere else: this client cannot ask for real input.
            send("session.create", mode="dry-run", modes=["dry-run"], platform="macos")
            while recv()["type"] != "session.created":
                pass
            ws.send(struct.pack(">BdI", 1, 0.0, 1) + FRAME)
            send("client.state", frontmost_app="Safari")  # browser-only commands need a browser in front
            send("input.text.append", text=text)
            lines = []
            while True:
                event = recv()
                kind, data = event["type"], event["data"]
                if kind == "computer.commands":
                    for c in data["cmds"]:  # acknowledged, never performed
                        if c["line"] == NO_INSTANT_LINE:
                            return None
                        lines.append(c["line"])
                        send("computer.command.results",
                             results=[{"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}])
                elif kind == "confirm.request":
                    send("confirm.reply", confirm_id=data["confirm_id"], approved=False)
                elif kind == "error":
                    raise RuntimeError(f"Freefall: {data.get('message')}")
                elif kind == "task.updated" and data.get("state") in ("done", "stopped"):
                    return lines

    def close(self) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc.stdin.close()
            self._proc = None
        shutil.rmtree(self._home, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def describe(lines: list[str] | None) -> str:
    return "no instant command" if lines is None else "; ".join(lines) or "nothing planned"


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        sys.exit('usage: python -m silent_dive.freefall "scroll down a page"')
    with Brain() as brain:
        print(describe(brain.plan(sys.argv[1])))


if __name__ == "__main__":
    main()
