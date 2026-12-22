"""Send one text request through Freefall's brain and its own Mac client, which does the acting.

    with Freefall(provider, env, mode="drive") as freefall:
        freefall.do("open the calendar")
"""

import plistlib
import queue
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import VENDOR
from .freefall import NO_INSTANT_LINE, Brain

CLIENT = VENDOR / "freefall-build/release/freefall-client"
# An error with no task may be a refusal to start one, or come just before the task line.
ERROR_GRACE = 2.0
# The judge below also gets asked how risky each click is, up to 2.5 s each time. Nothing asks the user here, so that
# answer changes nothing: do not wait for it, and let Freefall's own word list answer.
ACTING = {"FREEFALL_DRIVE_ALLOWED": "1", "FREEFALL_RISK_TIMEOUT_S": "0.05"}
# Without this the planner answers from the picture ("a dog is visible") instead of doing anything.
DO_IT = (" (Nothing has been done yet. Carry this out in {} with commands: press the buttons and type what is needed. "
         "Seeing it on screen already does not count. Write done only after your own commands did it.)")
IDLE = ("done", "say", "note", "wait", "inspect", "task", "move")  # lines that change nothing


@dataclass
class Outcome:
    status: str  # "done", "asked", "stopped", "failed", "timeout", "cancelled"
    said: str  # what Freefall told the user, or the error
    lines: list[str]  # command lines it ran (or, in dry run, planned)


class Freefall:
    """One brain, kept for many requests. Each request runs its own client."""

    def __init__(self, provider: str, env: dict[str, str], mode: str = "dry-run"):
        if mode not in ("dry-run", "drive"):
            raise ValueError(f"mode must be dry-run or drive, not {mode!r}")
        check_ready(mode)
        self.mode = mode
        # Acting, the planner's model also looks whether a "done" is true; the "local" judge only knows words and lets
        # everything pass. In a dry run the screen never changes, so nothing would pass.
        self._brain = (Brain(provider, f"structured:{provider}", {**env, **ACTING}) if mode == "drive"
                       else Brain(provider, "local", env))

    def do(self, text: str, on_line: Callable[[str], None] = print, timeout: float = 120,
           cancelled: Callable[[], bool] = lambda: False, app: Path | None = None) -> Outcome:
        """app: the one it happens in, with a window open. The planner then sees that window only, larger, and can press
        its buttons by name; it cannot leave that app."""
        if app and text.strip():
            text += DO_IT.format(app.stem)
        # The text comes from a lip reader: one argv item, never a shell, never an option.
        if not text.strip() or not text.isprintable() or text.startswith("-"):
            raise ValueError(f"refusing request text {text!r}")
        # It runs without asking: live.py has asked already where that is needed, and the user can cancel. Freefall still
        # refuses dangerous shell text and quit shortcuts. A hand on the mouse no longer stops it; cancelling does.
        argv = [str(CLIENT), "connect", "--brain", self._brain.url, "--mode", self.mode, "--text", text,
                "--confirmations", "off", "--interrupt-on-input", "no"]
        if self.mode == "drive":
            argv.append("--drive-consent")
        if app:
            argv += ["--target-app", plistlib.loads((app / "Contents/Info.plist").read_bytes())["CFBundleIdentifier"]]
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        try:
            return _follow(proc, text, on_line, timeout, cancelled)
        finally:
            _stop(proc)

    def close(self) -> None:
        self._brain.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def check_ready(mode: str) -> None:
    """RuntimeError when the client is missing or macOS has not allowed it. Only looks; never asks macOS for anything."""
    if not CLIENT.exists():
        raise RuntimeError(f"Freefall's Mac client is missing ({CLIENT}). Run scripts/setup.sh.")
    report = subprocess.run([str(CLIENT), "doctor"], capture_output=True, text=True, timeout=30).stdout
    missing = [m[1].strip() for m in re.finditer(r"^MISS ([^(\n]+)", report, re.M)]
    if mode == "dry-run":  # it looks at the screen but posts nothing
        missing = [m for m in missing if m == "Screen Recording"]
    missing = [m for m in missing if m != "Microphone"]  # Freefall never listens here
    if missing:
        raise RuntimeError(f"macOS has not allowed: {', '.join(missing)}. Turn on the app you run this from (Terminal, "
                           "for example) in System Settings > Privacy & Security, under Screen & System Audio "
                           "Recording and Accessibility, then reopen that app.")


def step(raw: str) -> str | None:
    """A client line as words for the user, or None when it says nothing new."""
    line = re.sub(r"^\[ *[\d.]+\] ", "", raw)
    if line == "label Thinking" or line.startswith("frame seq=1 "):
        return "Looking at your screen"
    if m := re.match(r'cmd \S+ ok (\w+)(?: "(.*)"| (\S+))?.*  via=', line):
        verb, quoted, word = m.groups()
        did = {"open": "Opened", "type": "Typed", "press": "Pressed", "click": "Clicked", "scroll": "Scrolled"}.get(verb)
        return did and " ".join(filter(None, [did, quoted or (word if verb == "press" else "")]))
    return None


def _follow(proc: subprocess.Popen, text: str, on_line, timeout: float, cancelled=lambda: False) -> Outcome:
    """Read the client's lines until the request's task ends; the client itself never exits."""
    output: queue.Queue = queue.Queue()

    def pump():
        for line in proc.stdout:
            output.put(line.rstrip("\n"))
        output.put(None)

    threading.Thread(target=pump, daemon=True).start()
    end = time.monotonic() + timeout
    lines, said, summary, error, blocked = [], [], "", "", ""
    task = grace = None
    stopped = False

    def outcome(status, why=""):
        return Outcome(status, why or " ".join(said) or summary, lines)

    while True:
        if cancelled():
            return outcome("cancelled", "Cancelled")
        wait = min(end, grace or end) - time.monotonic()
        try:
            raw = output.get(timeout=min(max(wait, 0), 0.03))  # short, to notice a cancel
        except queue.Empty:
            if wait > 0:
                continue
            if grace and grace < end:
                return outcome("failed", error)
            return outcome("timeout", f"no end after {timeout:g} seconds")
        if raw is None:
            return outcome("stopped" if stopped else "failed", error or "the client exited before the task ended")
        on_line(raw)
        line = re.sub(r"^\[ *[\d.]+\] ", "", raw)
        if m := re.match(r"cmd \S+ (ok|FAIL) (.*)  via=", line):
            if m[2] == NO_INSTANT_LINE:
                return outcome("failed", "no instant command, and the fake provider cannot plan")
            if m[1] == "ok":
                lines.append(m[2])
                if m[2].startswith("done "):
                    summary = m[2][5:].strip('"')
        elif m := re.match(r'say "(.*?)"?$', line):
            said.append(m[1])
        elif m := re.match(r"error ([^:]*): (.*)", line):
            error, stopped = m[2], stopped or m[1] == "stopped"
            if task is None:
                grace = time.monotonic() + ERROR_GRACE
        elif m := re.match(r"safety \S+ block(?:: (.*))?", line):
            blocked = m[1] or "blocked for safety"
        elif line.startswith("nack "):  # Esc twice, the Stop button or the user taking over
            stopped = True
            error = error or ("stopped: you used the mouse or keyboard" if line.startswith("nack user-input")
                              else "stopped by Esc twice or the Stop button")
        elif line.startswith("disconnected: "):
            return outcome("stopped" if stopped else "failed", error or line)
        elif m := re.match(r'task (\d+) (\w+) "(.*)"$', line):
            if task is None and m[3] == text:
                task, grace = m[1], None
            if m[1] != task or m[2] not in ("done", "stopped"):
                continue
            if m[2] == "stopped":
                if error and not stopped:
                    return outcome("failed", error)
                return outcome("stopped", error or blocked)
            # The brain sends no "asked" state: it is a say with no `done` line.
            asked = said and not any(x.startswith("done ") for x in lines)
            if not asked and all(x.split()[0] in IDLE for x in lines):
                return Outcome("failed", f"Nothing done. {summary}".strip(), lines)
            return outcome("asked" if asked else "done")


def _stop(proc: subprocess.Popen) -> None:
    # SIGTERM: the client releases held keys and buttons, then dies.
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
