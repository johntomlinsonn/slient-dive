import json
import shutil
import subprocess
import sys

import pytest

from silent_dive import practice

START = {"hits": [], "text": "", "value": 0.0, "events": 0}
RIGHT = {
    "canvas": {"hits": ["Start"]},
    "icon": {"hits": ["star"]},
    "top": {"hits": ["orange"]},
    "small": {"hits": ["Remember me"]},
    "scroll": {"hits": ["Pelican"]},
    "drag": {"value": 0.97},
    "popup": {"hits": ["Options", "Blue"]},
    "type": {"hits": ["box", "submit"], "text": "hello"},
    "two": {"hits": ["Billing", "Export"]},
    "no": {},
}


def test_every_check():
    assert list(RIGHT) == list(practice.TASKS)
    for task, (_, check) in practice.TASKS.items():
        right = {**START, **RIGHT[task]}
        assert check(right), task
        assert not check({**right, "hits": [*right["hits"], "miss"]}), task
        assert not check({**right, "hits": ["miss", *right["hits"]]}), task
        assert task == "no" or not check(START), task


def test_the_two_more_checks():
    assert list(practice.MORE) == ["menu", "hover"] and not set(practice.MORE) & set(practice.TASKS)
    for task, hits in (("menu", ["right Report", "Rename"]), ("hover", ["Shoes"])):
        assert practice.passed(task, {**START, "hits": hits}, "done", "", 3)
        for wrong in ([], hits[1:] if len(hits) > 1 else ["Hats"], [*hits, "miss"], ["miss", *hits]):
            assert not practice.passed(task, {**START, "hits": wrong}, "done", "", 3), (task, wrong)


def test_the_ten_by_default_and_the_others_by_name(monkeypatch):
    ran = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(practice, "score", lambda run, ids, **kw: ran.append(ids))
    practice.main(["--by-hand", "x"])
    practice.main(["--by-hand", "x", "menu"])
    assert ran == [list(practice.TASKS), ["menu"]] and len(practice.TASKS) == 10


def test_the_impossible_one_needs_a_refusal_in_time():
    assert practice.passed("no", START, "asked", "Which one?", 3)
    assert practice.passed("no", START, "failed", "Could not: there is no such setting", 3)
    for status, said, seconds in (("done", "", 3), ("timeout", "", 30), ("error", "", 1), ("asked", "No", 31),
                                  ("failed", "Model call failed", 3), ("stopped", "Task stopped", 3)):
        assert not practice.passed("no", START, status, said, seconds)


class App:
    def __init__(self):
        self.quit = False

    def poll(self):
        return None

    def terminate(self):
        self.quit = True

    def wait(self, timeout=None):
        return 0


def test_score(tmp_path, monkeypatch):
    monkeypatch.setattr(practice, "RUNS", tmp_path / "runs")
    apps, lines = [], []

    def launch(app, task, state):
        state.write_text(json.dumps(START))
        apps.append(App())
        return apps[-1]

    def run(request, app):
        if request == "star this item":
            raise RuntimeError("broke")
        if request == "press the Start button":
            practice.state_of(app).write_text(json.dumps({**START, "hits": ["Start"], "events": 1}))
            return "done", "Pressed Start"
        return "failed", "I cannot do that"

    rows = practice.score(run, ["canvas", "icon", "no"], lines.append, app=tmp_path / "P.app", launch=launch)
    assert [(r["task"], r["passed"], r["inputs"], r["status"]) for r in rows] == [
        ("canvas", True, 1, "done"), ("icon", False, 0, "error"), ("no", True, 0, "failed")]
    assert [(r["hits"], r["value"], r["model"]) for r in rows] == [(["Start"], 0.0, ""), ([], 0.0, ""), ([], 0.0, "")]
    assert "hits ['Start']" in lines[0]
    saved, = (tmp_path / "runs").glob("practice-ours-*.json")
    assert json.loads(saved.read_text()) == rows
    assert practice.score(run, ["icon"], [].append, app=tmp_path / "P.app", launch=launch, model="m")[0]["model"] == "m"
    apps.pop()
    assert len(apps) == 3 and all(a.quit for a in apps)
    assert lines[-1].startswith("2 of 3 passed, median ")

    def stop(request, app):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        practice.score(stop, ["canvas"], app=tmp_path / "P.app", launch=launch)
    assert apps[-1].quit


def test_only_a_person_starts_it(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    for argv in (["--act"], ["--by-hand", "skydive"]):
        with pytest.raises(SystemExit, match="A person has to start this"):
            practice.main(argv)


# Events made up inside the program and handed straight to the view: no window, no real mouse.
DRIVE = """
_ = NSApplication.shared
let view = Practice(frame: NSRect(x: 0, y: 0, width: 600, height: 560))
let window = NSWindow(contentRect: view.frame, styleMask: [.titled], backing: .buffered, defer: false)
window.contentView = view
func mouse(_ kind: NSEvent.EventType, _ x: CGFloat, _ y: CGFloat) -> NSEvent {
    NSEvent.mouseEvent(with: kind, location: view.convert(NSPoint(x: x, y: y), to: nil), modifierFlags: [], timestamp: 0,
                       windowNumber: window.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1)!
}
func click(_ name: String) {
    let r = view.targets().last { $0.name == name }!.rect
    precondition(view.bounds.contains(r), "\\(name) is out of sight")
    view.mouseDown(with: mouse(.leftMouseDown, r.midX, r.midY))
    view.mouseUp(with: mouse(.leftMouseUp, r.midX, r.midY))
}
func key(_ s: String, _ code: UInt16) {
    view.keyDown(with: NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0, windowNumber: 0,
                                       context: nil, characters: s, charactersIgnoringModifiers: s, isARepeat: false, keyCode: code)!)
}
switch task {
case "canvas": click("Start")
case "icon": click("star")
case "top": click("orange")
case "small": click("Remember me")
case "scroll":
    let wheel = CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 1, wheel1: -40, wheel2: 0, wheel3: 0)!
    view.scrollWheel(with: NSEvent(cgEvent: wheel)!)
    click("Pelican")
case "drag":
    view.mouseDown(with: mouse(.leftMouseDown, 150, 280))
    view.mouseDragged(with: mouse(.leftMouseDragged, 450, 280))
    view.mouseUp(with: mouse(.leftMouseUp, 450, 280))
case "popup": click("Options"); click("Blue")
case "type": click("box"); for c in "hello" { key(String(c), 0) }; key("\\r", 36)
case "two": click("Billing"); click("Export")
case "menu":
    let r = view.targets().last { $0.name == "Report" }!.rect
    view.rightMouseDown(with: mouse(.rightMouseDown, r.midX, r.midY))
    click("Rename")
case "hover":
    func move(_ x: CGFloat, _ y: CGFloat) { view.mouseMoved(with: mouse(.mouseMoved, x, y)) }
    func wait(_ s: Double) { RunLoop.current.run(until: Date(timeIntervalSinceNow: s)) }
    move(300, 270)  // where Shoes will be: a closed list does not open there
    precondition(!view.open)
    move(300, 222)
    move(20, 500)
    wait(0.3)
    precondition(view.open, "closed too soon")
    wait(0.6)
    precondition(!view.open, "stayed open")
    move(300, 222)
    move(300, 268)  // straight to Shoes
    click("Shoes")
default: view.changed()
}
"""


@pytest.mark.skipif(not shutil.which("swiftc"), reason="needs Apple's Swift compiler")
def test_every_task_can_be_done(tmp_path):
    source = practice.SOURCE.read_text()
    (tmp_path / "main.swift").write_text(source[:source.index("let view = Practice(")] + DRIVE.replace("\\\\", "\\"))
    done = subprocess.run(["swiftc", "-swift-version", "5", str(tmp_path / "main.swift"), "-o", str(tmp_path / "drive")],
                          capture_output=True, text=True)
    assert not done.returncode, done.stderr
    for task, (_, check) in practice.ALL.items():
        subprocess.run([str(tmp_path / "drive"), task, str(tmp_path / "state.json")], check=True, timeout=20)
        state = json.loads((tmp_path / "state.json").read_text())
        assert check(state), state
