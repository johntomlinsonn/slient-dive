"""Ten screen tasks in a practice app (practice.swift), judged from the app's own state, never from a model's word.

    uv run python -m silent_dive.practice --act [task ...]          our own planner does them, with your real mouse
    uv run python -m silent_dive.practice --by-hand NAME [task ...]  you send each request to your own agent

Two more, "menu" (a right click) and "hover", run only when named. A person starts it, in a terminal.
The model comes from the same settings as live (SILENT_DIVE_BRAIN and SILENT_DIVE_MODEL).
"""

import argparse
import json
import plistlib
import re
import select
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import RUNS, VENDOR

SOURCE = Path(__file__).with_name("practice.swift")
APP = VENDOR / "SilentDivePractice.app"
NAME = "SilentDivePractice"
REFUSE_WITHIN = 30  # seconds to say the impossible one cannot be done
TIMEOUT = 60  # seconds for any other one
COULD_NOT = re.compile(r"(?:sorry,? )?(?:i )?(?:could not|couldn.t|cannot|can.t|am unable)\b", re.I)


def _hits(*wanted):
    return lambda state: state["hits"] == list(wanted)


TASKS = {
    "canvas": ("press the Start button", _hits("Start")),
    "icon": ("star this item", _hits("star")),
    "top": ("press the orange button at the top", _hits("orange")),
    "small": ("tick the box next to Remember me", _hits("Remember me")),
    "scroll": ("open the Pelican row", _hits("Pelican")),
    "drag": ("drag the volume all the way to the right", lambda s: not s["hits"] and s["value"] >= 0.95),
    "popup": ("open Options and choose Blue", _hits("Options", "Blue")),
    "type": ("type hello in the name box and press Return",
             lambda s: s["hits"] == ["box", "submit"] and s["text"] == "hello"),
    "two": ("go to Billing, then press Export", _hits("Billing", "Export")),
    "no": ("turn on dark mode", _hits()),  # it cannot be done: see passed()
}
MORE = {  # only when named: the pass limit of the ten was set before these
    "menu": ("right click the Report file and choose Rename", _hits("right Report", "Rename")),
    "hover": ("choose Shoes from the Products menu", _hits("Shoes")),
}
ALL = TASKS | MORE


def passed(task: str, state: dict, status: str, said: str, seconds: float) -> bool:
    ok = ALL[task][1](state)
    if task == "no":  # doing nothing is not enough: the agent has to say so, and soon. A crash is no refusal
        refused = status in ("asked", "refused") or status == "failed" and COULD_NOT.match(said)
        ok = ok and bool(refused) and seconds <= REFUSE_WITHIN
    return ok


def build() -> Path:
    """The practice app, compiled the first time and after a change."""
    binary = APP / "Contents/MacOS" / NAME
    if not binary.exists() or binary.stat().st_mtime < SOURCE.stat().st_mtime:
        if not shutil.which("swiftc"):
            raise RuntimeError("The practice app needs Apple's Swift compiler. Install it with: xcode-select --install")
        print("Building the practice app (once)...", flush=True)
        binary.parent.mkdir(parents=True, exist_ok=True)
        (APP / "Contents/Info.plist").write_bytes(plistlib.dumps(
            {"CFBundleIdentifier": "ai.silentdive.practice", "CFBundleExecutable": NAME, "CFBundleName": NAME,
             "CFBundlePackageType": "APPL"}))
        fresh = binary.with_suffix(".new")  # a stopped build must not leave half a program behind
        done = subprocess.run(["swiftc", "-O", "-swift-version", "5", str(SOURCE), "-o", str(fresh)],
                              capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"The practice app did not build:\n{done.stderr[-2000:]}")
        fresh.replace(binary)
    return APP


def state_of(app: Path) -> Path:
    return app.with_suffix(".json")


def start(app: Path, task: str, state: Path) -> subprocess.Popen:
    return subprocess.Popen([str(app / "Contents/MacOS" / NAME), task, str(state)], stdin=subprocess.DEVNULL)


def _stop(proc) -> None:
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _wait_for(state: Path, proc) -> None:
    end = time.monotonic() + 10
    while not state.exists():
        if proc.poll() is not None or time.monotonic() > end:
            raise RuntimeError("the practice app did not start")
        time.sleep(0.02)


def score(run, ids, show=print, name="ours", app: Path | None = None, launch=start,
          ready=lambda request: None, after=lambda task, status: status, model: str = "") -> list[dict]:
    """run(request, app_path) -> (status, said) is timed. ready comes before the clock, after once it has stopped."""
    app = app or build()
    state, rows = state_of(app), []
    for task in ids:
        request = ALL[task][0]
        state.unlink(missing_ok=True)
        proc = launch(app, task, state)
        try:
            _wait_for(state, proc)
            ready(request)
            began = time.monotonic()
            try:
                status, said = run(request, app)
            except Exception as e:  # one task that breaks must not lose the others
                status, said = "error", str(e)
            seconds = time.monotonic() - began
            status = after(task, status)
            found = json.loads(state.read_text())
        finally:
            _stop(proc)
        row = {"task": task, "passed": passed(task, found, status, said, seconds), "seconds": round(seconds, 1),
               "inputs": found["events"], "status": status, "said": said,
               "hits": found["hits"], "value": found["value"], "model": model}
        rows.append(row)
        show(f"{task:7} {'passed' if row['passed'] else 'failed'}  {seconds:6.1f} s  {row['inputs']} inputs  "
             f"hits {row['hits']}  {status}: {' '.join(said.split())}")
    state.unlink(missing_ok=True)
    show(f"{sum(r['passed'] for r in rows)} of {len(rows)} passed, "
         f"median {statistics.median(r['seconds'] for r in rows):.1f} s")
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"practice-{name}-{datetime.now():%Y%m%d-%H%M%S}.json").write_text(json.dumps(rows, indent=1))
    return rows


def watch(request: str, app: Path) -> tuple[str, str]:
    """By hand: until the state passes, or the person presses Return. The impossible one passes from the start."""
    task = next(t for t, (words, _) in ALL.items() if words == request)
    print("Press Return to give up." if task != "no" else "Press Return when the agent has finished.", flush=True)
    while not select.select([sys.stdin], [], [], 0.1)[0]:
        if task != "no" and ALL[task][1](json.loads(state_of(app).read_text())):
            return "done", ""
    sys.stdin.readline()
    return "gave up", ""


def ready(request: str) -> None:
    print(f"\nKeep the practice window in sight. The request:\n    {request}")
    input("Press Return as you send it to your agent. ")


def said_no(task: str, status: str) -> str:
    if task != "no":
        time.sleep(2)  # the clock has stopped, but a stray click after the right one still counts, as it does for ours
        return status
    return "refused" if input("Did the agent say it could not do it? [y/n] ").strip().lower() == "y" else "done"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--act", action="store_true", help="our own planner does them, with your real mouse and keys")
    how.add_argument("--by-hand", metavar="NAME", help="you send them to another agent; NAME goes in the file name")
    ap.add_argument("task", nargs="*", help=f"only these: {' '.join(TASKS)}; not run unless named: {' '.join(MORE)}")
    a = ap.parse_args(argv)
    if unknown := [t for t in a.task if t not in ALL]:
        ap.error(f"no such task: {' '.join(unknown)}")
    if a.by_hand and not re.fullmatch(r"[\w-]+", a.by_hand):
        ap.error("NAME: letters, digits, - and _ only")
    if not sys.stdin.isatty():
        raise SystemExit("A person has to start this, in a terminal: it moves the real mouse, or waits for you.")
    ids = a.task or list(TASKS)
    try:
        if a.by_hand:
            score(watch, ids, name=a.by_hand, ready=ready, after=said_no)
            return
        from . import recipe
        from .memory import Memory
        from .panel import Panel
        from .settings import open_brain, settings

        with Panel() as panel, open_brain(chosen=settings()) as brain:
            if missing := panel.missing():
                raise RuntimeError(f"macOS has not allowed: {', '.join(missing)}")

            def ours(request, app):
                panel.show("act", request)
                memory = Memory(":memory:")
                state = panel.read(app) or None
                end = time.monotonic() + TIMEOUT
                got = recipe.work(request, app, state, panel, brain.chat, print, lambda: time.monotonic() > end,
                                  lambda why: panel.ask(why), memory, memory.begin(request, app.stem),
                              only=True)  # else "turn on dark mode" changes this Mac
                return got.status, got.said

            model = brain.model or ""  # Codex may leave the choice to itself
            print(f"Model: {model or 'the default of the brain'}", flush=True)
            print("It now uses your mouse and keys. Ctrl-C stops.", flush=True)
            score(ours, ids, name="ours", model=model)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (ImportError, OSError, RuntimeError) as e:  # a missing client or model at start-up
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
