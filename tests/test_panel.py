import sys
import time
from pathlib import Path

import pytest

from silent_dive.panel import Gone, Panel

# Stands in for the Swift program: gives this answer when asked.
STAND_IN = """
import json, sys, time
for line in sys.stdin:
    m = json.loads(line)
    if m["state"] == "read":
        print(json.dumps({{"app": "Notes", "items": []}}) if "Notes" in m["app"] else "away", flush=True)
    elif m["state"] in ("menu", "click", "set"):
        if m.get("text") == "slow":
            time.sleep(0.3)
        print("gone" if m.get("n") == 9 else "away" if "Gone" in m["app"] else "ok", flush=True)
    elif m["state"] == "shot":
        print({{"Notes": "anBlZw==", "Locked": "denied", "Slow": "late"}}.get(m["app"][3:-4], "away"), flush=True)
    elif m["state"] == "under":
        print(json.dumps({{"role": "button", "name": "Send"}}) if m["x"] == 1 else "gone", flush=True)
    elif m["state"] in ("at", "drag", "scroll"):
        want = {{"at": {{"x": 1, "y": 2, "count": 2}}, "drag": {{"x": 1, "y": 2, "x2": 3, "y2": 4}},
                "scroll": {{"x": 1, "y": 2, "dy": -300}}}}[m["state"]]
        print("ok" if all(m[k] == v for k, v in want.items()) else "gone", flush=True)
    elif m["state"] == "missing":
        print('["Accessibility", "Screen Recording"]', flush=True)
    elif "app" in m:
        print("ok" if m["text"] == "hi" or m["paste"] and m["text"] == "a\\n\\tb" else "away", flush=True)
    if m["state"] == "front":
        print("/A/Google Chrome.app", flush=True)
    if m["state"] == "ask":
        if {answer!r} == "die":
            break
        if {answer!r}:
            print({answer!r}, flush=True)
"""


@pytest.fixture
def panel():
    made = []

    def make(answer):
        made.append(Panel([sys.executable, "-c", STAND_IN.format(answer=answer)]))
        return made[-1]

    yield make
    for p in made:
        p.close()


def test_yes_and_everything_else(panel):
    assert panel("yes").ask("Send it?") is True
    assert panel("no").ask("Send it?") is False
    assert panel("nonsense").ask("Send it?") is False


def test_cancelling_is_a_no(panel):
    start = time.monotonic()
    assert panel("").ask("Send it?", cancelled=lambda: time.monotonic() - start > 0.1) is False
    assert time.monotonic() - start < 2


def test_an_answer_to_the_last_question_is_not_used(panel):
    p = panel("no")
    p._answers.put("yes")
    assert p.ask("Send it?") is False


def test_keys_for_an_app_that_never_comes_to_the_front(panel):
    p = panel("")
    assert p.front().stem == "Google Chrome"
    p.act(Path("/A/Notes.app"), text="hi")
    p.act(Path("/A/Notes.app"), text="a\n\tb", paste=True)
    with pytest.raises(RuntimeError, match="Notes did not come"):
        p.act(Path("/A/Notes.app"), strokes=[[45, 1 << 20]])


def test_a_dead_panel_is_reported_not_waited_for(panel):
    p = panel("die")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="closed"):
            p.ask("Send it?")
    p.show("done", "still fine")


def test_reading_and_operating_an_app(panel):
    p = panel("")
    notes = Path("/A/Notes.app")
    assert p.read(notes) == {"app": "Notes", "items": []}
    p.menu(notes, "File > New Note")
    p.click(notes, 2, count=2)
    p.set_text(notes, 2, "milk")
    with pytest.raises(RuntimeError, match="no longer there in Notes"):
        p.click(notes, 9)
    with pytest.raises(RuntimeError, match="Gone is not running or not in front"):
        p.menu(Path("/A/Gone.app"), "File > New Note")
    with pytest.raises(RuntimeError, match="Mail is not running"):
        p.read(Path("/A/Mail.app"))


def test_a_late_answer_to_a_cancelled_request_is_not_used(panel):
    p = panel("")
    notes = Path("/A/Notes.app")
    start = time.monotonic()
    p.menu(notes, "slow", cancelled=lambda: time.monotonic() - start > 0.05)
    assert p.read(notes)["app"] == "Notes"


def test_a_picture_of_one_window(panel):
    p = panel("")
    assert p.shot(Path("/A/Notes.app")) == b"jpeg"
    for name, words in [("Locked", "Screen Recording"), ("Mail", "Mail has no window"), ("Slow", "took too long")]:
        with pytest.raises(RuntimeError, match=words):
            p.shot(Path(f"/A/{name}.app"))
    assert p.shot(Path("/A/Notes.app"), cancelled=lambda: True) == b""


def test_pointing_at_the_picture(panel):
    p = panel("")
    notes = Path("/A/Notes.app")
    assert p.under(notes, 1, 2) == {"role": "button", "name": "Send"}
    p.at(notes, 1, 2, count=2)
    p.drag(notes, 1, 2, 3, 4)
    p.scroll(notes, 1, 2, -300)
    with pytest.raises(Gone):
        p.under(notes, 5, 5)
    with pytest.raises(Gone):
        p.at(notes, 5, 5)


def test_missing_permissions(panel):
    p = panel("")
    assert p.missing() == ["Accessibility", "Screen Recording"]
    assert p.missing(screen=False) == ["Accessibility"]
