import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from silent_dive.panel import SOURCE, Gone, Moved, Panel, compiled
from silent_dive.watch import Hands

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
    elif m["state"] in ("right", "hover"):
        print("ok" if (m["x"], m["y"]) == (1, 2) else "gone", flush=True)
    elif m["state"] == "stroke":
        print("ok" if m["path"] == [1, 2.5, 3, 4] else "gone", flush=True)
    elif m["state"] in ("at", "drag", "scroll"):
        want = {{"at": {{"x": 1, "y": 2, "count": 2}}, "drag": {{"x": 1, "y": 2, "x2": 3, "y2": 4}},
                "scroll": {{"x": 1, "y": 2, "dy": -300}}}}[m["state"]]
        print("ok" if all(m[k] == v for k, v in want.items()) else "gone", flush=True)
    elif m["state"] == "compose":
        if m["text"]:  # there to be put right
            print("typed " + m["text"], flush=True)
        elif {answer!r}:  # closed from outside, it says nothing
            print({{"yes": "typed open my notes"}}.get({answer!r}, "no"), flush=True)
    elif m["state"] == "ring":
        print("ok" if m.get("n") == 3 or m.get("x") == 5 else "gone", flush=True)
    elif m["state"] == "missing":
        print('["Accessibility", "Screen Recording"]', flush=True)
    elif m.get("strokes") == [[33, 1 << 20]]:
        print("gone", flush=True)
    elif "app" in m:
        print("ok" if m["text"] == "hi" or m["paste"] and m["text"] == "a\\n\\tb" else "away", flush=True)
    elif m["state"] == "drop":
        print("dropped", file=sys.stderr, flush=True)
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
    p.stroke(notes, [1, 2.5, 3, 4])
    p.scroll(notes, 1, 2, -300)
    with pytest.raises(Gone):
        p.under(notes, 5, 5)
    with pytest.raises(Gone):
        p.at(notes, 5, 5)


def test_right_click_and_hover(panel):
    p, notes = panel(""), Path("/A/Notes.app")
    p.right(notes, 1, 2)
    p.hover(notes, 1, 2)
    for act in (p.right, p.hover):
        with pytest.raises(Gone):
            act(notes, 5, 5)


def test_missing_permissions(panel):
    p = panel("")
    assert p.missing() == ["Accessibility", "Screen Recording"]
    assert p.missing(screen=False) == ["Accessibility"]


def test_a_typed_request(panel):
    assert panel("yes").compose() == "open my notes"
    assert panel("no").compose() == ""
    assert panel("yes").compose("Put it right", "open the file") == "open the file"
    p, start = panel(""), time.monotonic()
    assert p.compose(cancelled=lambda: time.monotonic() - start > 0.1) == ""
    assert p.read(Path("/A/Notes.app"), cancelled=lambda: time.monotonic() - start > 3)["app"] == "Notes"  # it once hung here


def test_a_circle(panel):
    p, notes = panel(""), Path("/A/Notes.app")
    p.ring(notes, "here", n=3)
    p.ring(notes, "here", x=5, y=6)
    with pytest.raises(Gone):
        p.ring(notes, "here", n=4)


def test_nothing_is_done_while_the_user_moves_the_mouse_nor_right_after(panel):
    p, notes, place = panel(""), Path("/A/Notes.app"), [0, 0]
    p.hands = Hands(esc=lambda: False, pointer=lambda: tuple(place))
    p.click(notes, 2)
    place[0] = 100
    p.hands.look()
    start = time.monotonic()
    with pytest.raises(Moved):
        p.click(notes, 2)
    assert time.monotonic() - start > 0.4
    p.read(notes)  # looking is always allowed
    p.click(notes, 2)  # at rest again
    place[0] = 200
    p.hands.look()
    assert p.click(notes, 2, cancelled=lambda: True) is None  # cancelled while waiting: no click, no error


@pytest.mark.parametrize("act", ["at", "right", "hover", "drag", "stroke", "scroll"])
def test_what_we_move_the_pointer_for_is_not_the_users_move(panel, monkeypatch, act):
    p, place = panel(""), [0, 0]
    p.hands = Hands(esc=lambda: False, pointer=lambda: tuple(place))

    def moves(*_, **__):
        place[0] += 300
        p.hands.look()
        return "ok"

    monkeypatch.setattr(p, "_request", moves)
    getattr(p, act)(Path("/A/Notes.app"), *{"drag": (1, 2, 3, 4), "stroke": ([1, 2, 3, 4],), "scroll": (1, 2, 3)}.get(act, (1, 2)))
    p.hands.look()
    assert not p.hands.busy()


def test_a_cancelled_step_is_called_off_and_another_is_not(panel, capfd):
    p = panel("")
    notes = Path("/A/Notes.app")
    p.menu(notes, "File > New Note")
    start = time.monotonic()
    p.menu(notes, "slow", cancelled=lambda: time.monotonic() - start > 0.05)
    p.read(notes)
    assert capfd.readouterr().err.count("dropped") == 1


LAYOUTS = """
import AppKit
import Carbon.HIToolbox
SOURCE
func layout(_ id: String) -> Data {
    let found = TISCreateInputSourceList([kTISPropertyInputSourceID: "com.apple.keylayout." + id] as CFDictionary, true)
    let sources = found!.takeRetainedValue() as! [TISInputSource]
    precondition(!sources.isEmpty, "no layout " + id)
    return Unmanaged<CFData>.fromOpaque(TISGetInputSourceProperty(sources[0], kTISPropertyUnicodeKeyLayoutData)).takeUnretainedValue() as Data
}
for id in ["US", "French", "German", "Dvorak", "DVORAK-QWERTYCMD", "Spanish-ISO", "Russian"] {
    let table = layout(id)
    for (code, wanted) in usKeys.sorted(by: { $0.key < $1.key }) {
        guard let key = placed([code, 1 << 20], in: table) else { print(id, wanted, "none"); continue }
        let gives = letter(key[0], cmd: true, shift: key[1] & 1 << 17 != 0, in: table)
        print(id, wanted, gives, key[0], key[1] == 1 << 20 ? "plain" : "shift")
    }
    precondition(placed([36, 0], in: table)! == [36, 0], "Return moved")
}
"""


@pytest.mark.skipif(not shutil.which("swiftc"), reason="needs Apple's Swift compiler")
def test_a_shortcut_presses_the_letter_it_names_on_every_keyboard(tmp_path):
    part = SOURCE.read_text().partition("// keyboard layout: start")[2].partition("// keyboard layout: end")[0]
    (tmp_path / "main.swift").write_text(LAYOUTS.replace("SOURCE", "//" + part))
    done = subprocess.run(["swiftc", "-swift-version", "5", str(tmp_path / "main.swift"), "-o", str(tmp_path / "keys")],
                          capture_output=True, text=True)
    assert not done.returncode, done.stderr
    out = subprocess.run([str(tmp_path / "keys")], capture_output=True, text=True, timeout=30)
    assert not out.returncode, out.stderr
    keys = {tuple(line.split()[:2]): line.split()[2:] for line in out.stdout.splitlines()}
    assert keys["French", "a"] == ["a", "12", "plain"] and keys["French", "w"] == ["w", "6", "plain"]
    assert keys["German", "z"] == ["z", "16", "plain"] and keys["Dvorak", "s"] == ["s", "41", "plain"]
    assert keys["US", "a"] == ["a", "0", "plain"] == keys["DVORAK-QWERTYCMD", "a"] == keys["Russian", "a"]
    assert keys["German", "="] == ["+", "30", "plain"] == keys["Spanish-ISO", "="]  # zoom in
    assert keys["French", "3"][1:] == ["20", "plain"]  # digits stay: with the Shift they need there, Cmd-3 takes a picture
    wrong = {k: v for k, v in keys.items() if not k[1].isdigit() and v[0] not in (k[1], "none") and (k[1], v[0]) != ("=", "+")}
    assert not wrong, wrong
    letters = {k: v for k, v in keys.items() if k[1].isalpha() and v[0] == "none"}
    assert not letters, letters


def test_a_shortcut_the_keyboard_does_not_have_is_no_step_done(panel):
    with pytest.raises(Gone):
        panel("yes").act(Path("/A/Notes.app"), strokes=[[33, 1 << 20]])


@pytest.mark.skipif(not shutil.which("swiftc"), reason="needs Apple's Swift compiler")
def test_the_panel_and_its_designs_compile_together():
    done = compiled("-typecheck", "-target", "arm64-apple-macos15")
    assert done.returncode == 0, done.stderr[-2000:]
