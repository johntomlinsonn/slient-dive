import json
import os
import plistlib
import signal
import subprocess
import sys
import threading
import time

import pytest

from silent_dive import act

# Prints SCRIPT like the real client, then stays up until stopped, as the real one does.
STAND_IN = """#!{python}
import json, os, signal, sys, time
from pathlib import Path
here = Path(__file__).parent
if sys.argv[1:] == ["doctor"]:
    sys.exit(print((here / "doctor").read_text()))
(here / "argv").write_text(json.dumps(sys.argv[1:]))
(here / "pid").write_text(str(os.getpid()))
def stop(*_):
    (here / "released").touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
text = sys.argv[sys.argv.index("--text") + 1]
for line in (here / "script").read_text().splitlines():
    if line == "EXIT":
        sys.exit(3)
    print("[  0.10] " + line.replace("TEXT", text), flush=True)
time.sleep(30)
"""
START = 'task 1 active "TEXT"'
DONE = 'task 1 done "TEXT"'
STOPPED = 'task 1 stopped "TEXT"'


class FakeBrain:
    url = "ws://127.0.0.1:1/v1/session"
    closed = False

    def __init__(self, *args):
        self.args = args

    def close(self):
        self.closed = True


def interpreter(folder) -> str:
    """This Python, by a path a #! line can hold: macOS cannot start a #! path with a space in it (a checkout in
    "AI Projects", say), so the stand-in runs from a link in pytest's own folder. The stand-in needs only the stdlib."""
    link = folder / "python"
    if not link.exists():
        link.symlink_to(sys.executable)
    return str(link)


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / "freefall-client"
    path.write_text(STAND_IN.format(python=interpreter(tmp_path)))
    path.chmod(0o755)
    monkeypatch.setattr(act, "CLIENT", path)
    monkeypatch.setattr(act, "Brain", FakeBrain)
    monkeypatch.setattr(act, "ERROR_GRACE", 0.3)

    def script(*lines):
        (tmp_path / "script").write_text("\n".join(lines))

    (tmp_path / "doctor").write_text("ok   Screen Recording\nMISS Microphone  (not asked yet)")
    script.dir = tmp_path
    return script


def stopped_client(client):
    with pytest.raises(ProcessLookupError):
        os.kill(int((client.dir / "pid").read_text()), 0)
    return (client.dir / "released").exists()


def run(client, *lines, text="scroll down", timeout=10):
    client(*lines)
    seen = []
    with act.Freefall("fake", {}) as f:
        out = f.do(text, on_line=seen.append, timeout=timeout)
    assert f._brain.closed
    return out


@pytest.mark.parametrize("lines, status, said", [
    ([START, "cmd 1 ok scroll 1 2 0 3  via=dry-run ", DONE], "done", ""),
    ([START, 'cmd 1 ok click 1 1 left  via=x ', 'say "Opened it"', 'cmd 1 ok done "opened"  via=dry-run ', DONE], "done", "Opened it"),
    ([START, 'say "Which one?"', 'cmd 1 ok say "Which one?"  via=dry-run ', DONE], "asked", "Which one?"),
    ([START, "error instant: did not run", STOPPED], "failed", "did not run"),
    (["error instant: no frame", START, STOPPED], "failed", "no frame"),
    (["error dry_run_only: scripted"], "failed", "scripted"),
    ([START, "confirmation denied by --confirm policy", "safety 1 block: denied",
      "error instant: blocked by the safety gate", STOPPED], "failed", "blocked by the safety gate"),
    ([START, "nack escape cmds=[] released=[]", STOPPED], "stopped",
     "stopped by Esc twice or the Stop button"),
    ([START, "nack user-input cmds=[] released=[]", STOPPED], "stopped", "stopped: you used the mouse or keyboard"),
    ([START, "error stopped: Task stopped", STOPPED], "stopped", "Task stopped"),
    ([START, "disconnected: brain went away"], "failed", "disconnected: brain went away"),
    ([START, "EXIT"], "failed", "the client exited before the task ended"),
    ([START, 'cmd 1 ok done "silent-dive-no-instant-command"  via=dry-run '], "failed",
     "no instant command, and the fake provider cannot plan"),
    (['task 9 done "something older"', START, 'task 9 done "something older"', 'cmd 1 ok press cmd+t  via=x ', DONE],
     "done", ""),
])
def test_endings(client, lines, status, said):
    out = run(client, *lines)
    assert (out.status, out.said) == (status, said)
    if "EXIT" not in lines:
        assert stopped_client(client)


def test_lines_are_the_commands_that_ran(client):
    out = run(client, START, "cmd 1 ok press cmd+t  via=dry-run ", "cmd 2 FAIL click 1 1  via=x error=no ", DONE)
    assert out.lines == ["press cmd+t"]


def test_timeout_stops_client(client):
    assert run(client, START, timeout=1).status == "timeout"
    assert stopped_client(client)


def test_ctrl_c_stops_client(client, request):
    # A shell starts background jobs with Ctrl-C ignored, and Python inherits that.
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    request.addfinalizer(lambda: signal.signal(signal.SIGINT, old))
    client(START)
    timer = threading.Timer(1, signal.pthread_kill, (threading.main_thread().ident, signal.SIGINT))
    with act.Freefall("fake", {}) as f, pytest.raises(KeyboardInterrupt):
        timer.start()
        f.do("scroll down", on_line=lambda _: None)
    assert stopped_client(client) and f._brain.closed


def test_callback_error_stops_client(client):
    client(START)
    with act.Freefall("fake", {}) as f, pytest.raises(ZeroDivisionError):
        f.do("scroll down", on_line=lambda _: 1 / 0)
    assert stopped_client(client)


@pytest.mark.parametrize("text", ["", "   ", "--confirm", "-x", "a\nb", "a\x00b", "a\x1bb"])
def test_odd_text_is_refused(client, text):
    with act.Freefall("fake", {}) as f, pytest.raises(ValueError):
        f.do(text)
    assert not (client.dir / "argv").exists()


@pytest.mark.parametrize("mode", ["dry-run", "drive"])
def test_argv(client, mode):
    client(START, "cmd 1 ok click 1 1 left  via=x ", DONE)
    text = 'type "$(rm -rf /)"; --confirm yes'
    with act.Freefall("openai:x", {"K": "v"}, mode) as f:
        assert f.do(text, on_line=lambda _: None).status == "done"
    judge = "structured:openai:x" if mode == "drive" else "local"  # one that looks, once the screen can change
    assert f._brain.args == ("openai:x", judge, {"K": "v"} | (act.ACTING if mode == "drive" else {}))
    expected = ["connect", "--brain", FakeBrain.url, "--mode", mode, "--text", text,
                "--confirmations", "off", "--interrupt-on-input", "no"] + ["--drive-consent"] * (mode == "drive")
    assert json.loads((client.dir / "argv").read_text()) == expected


def test_an_app_is_the_only_one_it_sees_and_done_takes_doing(client, tmp_path):
    info = tmp_path / "Notes.app/Contents/Info.plist"
    info.parent.mkdir(parents=True)
    info.write_bytes(plistlib.dumps({"CFBundleIdentifier": "com.apple.Notes"}))
    for line, status in (("done \"a dog is visible\"", "failed"), ("click 1 1 left", "done")):
        client(START, f"cmd 1 ok {line}  via=x ", DONE)
        with act.Freefall("fake", {}) as f:
            assert f.do("find my dog", lambda _: None, app=tmp_path / "Notes.app").status == status
    argv = json.loads((client.dir / "argv").read_text())
    assert argv[-2:] == ["--target-app", "com.apple.Notes"]
    assert argv[argv.index("--text") + 1].startswith("find my dog (Nothing has been done yet.")


def test_bad_mode_and_missing_client(client, monkeypatch):
    with pytest.raises(ValueError):
        act.Freefall("fake", {}, "background")
    monkeypatch.setattr(act, "CLIENT", client.dir / "nope")
    with pytest.raises(RuntimeError, match="scripts/setup.sh"):
        act.Freefall("fake", {})


@pytest.mark.parametrize("mode, missing, named", [
    ("dry-run", ["Accessibility", "Listen to input  (needed to stop)"], None),
    ("dry-run", ["Screen Recording"], "allowed: Screen Recording."),
    ("drive", ["Accessibility", "Listen to input  (needed to stop)"], "allowed: Accessibility, Listen to input."),
])
def test_missing_permissions_are_named_at_the_start(client, mode, missing, named):
    (client.dir / "doctor").write_text("\n".join(f"MISS {m}" for m in missing))
    if named is None:
        act.Freefall("fake", {}, mode).close()
    else:
        with pytest.raises(RuntimeError, match=named):
            act.Freefall("fake", {}, mode)


def test_only_acting_may_drive():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(act, "Brain", FakeBrain)
        m.setattr(act, "check_ready", lambda mode: None)
        drive, dry = act.Freefall("p", {"KEY": "x"}, "drive"), act.Freefall("p", {"KEY": "x"})
    assert drive._brain.args[2] == {"KEY": "x", **act.ACTING} and dry._brain.args[2] == {"KEY": "x"}


def test_cancel_stops_the_client_at_once(client):
    client(START)
    start, pressed = time.monotonic(), []
    with act.Freefall("fake", {}) as f:
        out = f.do("scroll down", on_line=pressed.append, cancelled=lambda: bool(pressed))
    assert out.status == "cancelled" and time.monotonic() - start < 5 and stopped_client(client)


@pytest.mark.parametrize("line, words", [
    ("label Thinking", "Looking at your screen"),
    ('cmd c_1 ok open "Reminders"  via=dry-run open=app', "Opened Reminders"),
    ('cmd c_1 ok type "milk and eggs"  via=x ', "Typed milk and eggs"),
    ('cmd c_1 ok type #4 "milk"  via=x ', "Typed"),
    ("cmd c_1 ok press cmd+n  via=x ", "Pressed cmd+n"),
    ("cmd c_1 ok click 611 658 left  via=hid-events ", "Clicked"),
    ("cmd c_1 FAIL click 611 658 left  via=none error=stale_target ", None),
    ('cmd c_1 ok done "all set"  via=noop ', None),
    ("clock c_1 obs=0", None),
])
def test_steps_in_words(line, words):
    assert act.step("[  9.31] " + line) == words


def test_freefalls_own_gate_runs_at_once_but_never_dangerous_text():
    """Against the real, pinned Freefall: a new version that reads these settings differently must fail here."""
    code = """import asyncio
from freefall.commands import parse_line
from freefall.config import load_config
from freefall.decide import get_decider
from freefall.safety import SafetyGate
cfg = load_config()
gate = SafetyGate(get_decider("local", cfg), threshold=cfg.risk_threshold, mode="mutating", live=True, confirmations=False)
for line in ("click 600 300", 'type "hello"', "scroll 6 3 0 9", "press cmd+q", 'type "sudo rm -rf /"'):
    print(asyncio.run(gate.assess(parse_line(line), None, "Task: tell Sam I am late")).action)
"""
    from silent_dive.freefall import REPO, _python

    out = subprocess.run([str(_python()), "-c", code], capture_output=True, text=True, cwd="/", check=True,
                         env={"HOME": "/var/empty", "PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1",
                              **act.ACTING})
    assert out.stdout.split() == ["allow"] * 3 + ["confirm", "deny"]
