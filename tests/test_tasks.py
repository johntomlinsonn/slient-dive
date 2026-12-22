"""The task files of the planner test (silent_dive/tasks.py) are well formed."""
import json
import re
from pathlib import Path

import pytest

from silent_dive import recipe, tasks

FILES = sorted(Path(__file__).with_name("tasks").glob("*.json"))
STEP = re.compile(r"(press \S+|type .+|open \S.*|menu .+ > .+|click \d+|double \d+|set \d+ .+|say .+)")
KEYS = {"type", "say", "front", "app", "accept", "ask", "look", "state"}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_file(path):
    tasks = json.loads(path.read_text())
    says = [(t["say"], json.dumps(t["state"])) for t in tasks]
    assert len(says) == len(set(says)) >= 20
    for t in tasks:
        assert set(t) == KEYS, t["say"]
        assert re.fullmatch(r"[a-z0-9' ]+", t["say"]) and len(t["say"].split()) <= 12, t["say"]
        assert isinstance(t["app"], list) and all(type(t[k]) is bool for k in ("ask", "look"))
        assert t["accept"] or t["look"], t["say"]
        for a in t["accept"]:
            re.compile(a)
        if state := t["state"]:
            assert set(state) == {"app", "title", "menus", "items"}
            assert all(set(i) == {"n", "role", "name", "value", "on", "focused"} for i in state["items"]), t["say"]
            assert all(type(i["on"]) is type(i["focused"]) is bool and type(i["value"]) is str for i in state["items"])
            assert [i["n"] for i in state["items"]] == list(range(1, len(state["items"]) + 1))
            assert all(len(m) == 2 and " > " in m[0] for m in state["menus"])


MENU = {"app": "Notes", "title": "Notes", "menus": [["File > New Note", "cmd+n"], ["File > Pin Note", ""]], "items": []}


def defect(reason):
    return pytest.mark.xfail(reason=reason, strict=True)


@pytest.mark.parametrize("steps, listed", [
    ([("menu", "File > New Note")], "press cmd+n"),
    ([("menu", "File > Pin Note")], "menu File > Pin Note"),
    ([("press", "option+shift+cmd+a")], "press cmd+shift+option+a"),
    ([("open", "/Applications/Google Chrome.app")], "press cmd+space ; type google chrome ; press return"),
    ([("open", "https://google.com"), ("type", "hi")], "open https://google.com ; type hi"),
], ids=["a menu item is its shortcut", "a menu item without one stays", "flags are put in order",
        "opening an app is spotlight", "a page stays a page"])
def test_as_listed(steps, listed):
    assert tasks.as_listed(steps, MENU) == listed


def test_as_listed_can_keep_the_menu_item():
    assert tasks.as_listed([("menu", "File > New Note")], MENU, menus=False) == "menu File > New Note"


@pytest.mark.parametrize("pattern, text", [
    (r"press shift\+cmd\+n", "press cmd+shift+n"),
    (r"press option\+ctrl\+cmd\+4", "press cmd+option+ctrl+4"),
    (r"press (shift\+cmd\+t|x)", "press cmd+shift+t"),
    pytest.param(r"press shift\+cmd\+(?:delete|backspace)", "press cmd+shift+delete",
                 marks=defect("flags before a group are not reordered")),
    pytest.param(r"press shift\+cmd\+\.", "press cmd+shift+.", marks=defect("flags before \\. are not reordered")),
], ids=["two flags", "three flags", "inside a group", "before a group of keys", "before an escaped key"])
def test_an_accepted_shortcut_matches_in_our_order(pattern, text):
    assert re.fullmatch(tasks._sorted_keys(pattern), text)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_accept_patterns_compile_with_sorted_keys(path):
    if path.stem == "heldout":
        pytest.skip("the exam is not looked at")
    for t in json.loads(path.read_text()):
        for a in t["accept"]:
            re.compile(tasks._sorted_keys(a))


def task(accept=(r"press cmd\+n",), app=("Notes",), ask=False, look=False, state=MENU):
    return {"accept": list(accept), "app": list(app), "ask": ask, "look": look, "state": state}


NEW = [("press", "cmd+n")]
OPEN_MAIL = ("open", "/System/Applications/Mail.app")


@pytest.mark.parametrize("wanted, steps, app, asks, look, mark", [
    (task(), NEW, "Notes", False, False, "right"),
    (task(), [("menu", "File > New Note")], "Notes", False, False, "right"),
    (task([r"menu File > New Note"]), [("menu", "File > New Note")], "Notes", False, False, "right"),
    (task(), [("open", "/System/Applications/Notes.app"), *NEW], "Notes", False, False, "right"),
    (task(), [("press", "cmd+w")], "Notes", False, False, "wrong steps"),
    (task(), [*NEW, ("press", "cmd+w")], "Notes", False, False, "wrong steps"),
    (task(), NEW, "Mail", False, False, "wrong app"),
    (task(ask=True), NEW, "Notes", False, False, "did not ask"),
    (task(ask=True), NEW, "Notes", True, False, "right"),
    (task(), NEW, "Notes", True, False, "asked for nothing"),
    (task(), [], "Notes", False, True, "gave up"),
    (task(look=True), [], "Notes", False, True, "right"),
], ids=["the shortcut", "the menu item for it", "a menu item as written", "the app opened first", "another shortcut",
        "an extra step", "in another app", "no question before it", "a question before it", "a needless question",
        "looking when it need not", "looking when it may"])
def test_grade(wanted, steps, app, asks, look, mark):
    assert tasks.grade(wanted, steps, app, asks, look) == mark


@pytest.mark.parametrize("wanted, steps, app", [
    pytest.param(task(ask=True), [("media", "mute")], "Notes",
                 marks=defect("any media key is right, whatever was asked")),
    pytest.param(task([r"press cmd\+n ; type .*milk.*"]), [*NEW, ("type", "milk"), ("press", "cmd+w")], "Notes",
                 marks=defect("a .* in an accept pattern swallows further steps")),
    pytest.param(task([r"press cmd\+w"], app=()), [OPEN_MAIL, ("press", "cmd+w")], "Mail",
                 marks=defect("another app opened first is stripped, so 'this window' may be any window")),
], ids=["a media key for something else", "a step after the typing", "this window of another app"])
def test_grade_is_not_right_for(wanted, steps, app):
    assert tasks.grade(wanted, steps, app, False, False) != "right"


@pytest.fixture
def apps(monkeypatch, tmp_path):
    monkeypatch.setattr(recipe, "installed", lambda: {n.lower(): Path(f"/Applications/{n}.app")
                                                     for n in ("Notes", "Finder")})
    monkeypatch.setattr(tasks, "MENUS", tmp_path)
    (tmp_path / "Notes.json").write_text(json.dumps(MENU["menus"]))


def fake(*replies):
    left = [json.dumps(r) for r in replies]
    return lambda system, user: left.pop(0)


def said(*steps, app="Notes", again=False):
    return {"app": app, "steps": list(steps), "again": again}


REQUEST = {"say": "jot down milk", "front": "Finder", "state": None}
OPENED = ("open", "/Applications/Notes.app")


@pytest.mark.parametrize("replies, steps", [
    ([said("press cmd+n"), said("press cmd+n", "type milk")], [OPENED, ("press", "cmd+n"), ("type", "milk")]),
    ([said("press cmd+n"), said("say done")], [OPENED]),
    pytest.param([said(again=True), said("press cmd+n")], [OPENED, ("press", "cmd+n")],
                 marks=defect("naming the app with no steps, as the prompt asks, gets no second round")),
], ids=["another app is planned again with its menus", "opening it was all", "an app named with no steps"])
def test_answer(apps, replies, steps):
    assert tasks.answer(REQUEST, fake(*replies))[:2] == (steps, "Notes")


@defect("an answer given after switching app is replaced by just opening it")
def test_answer_keeps_what_is_said_in_another_app(apps):
    assert ("say", "576") in tasks.answer(REQUEST, fake(said("say 576"), said("say 576")))[0]


def test_answer_does_an_everyday_command_without_the_planner(apps):
    assert tasks.answer({**REQUEST, "say": "new tab"}, fake()) == ([("press", "cmd+t")], "Finder", False, False)


@defect("grade reads shortcuts from the front app's menus, not the menus of the app it switched to")
def test_a_menu_item_of_another_app_is_its_shortcut(apps):
    front = {"app": "Finder", "title": "Finder", "menus": [], "items": []}
    assert tasks.grade(task(state=front), [OPENED, ("menu", "File > New Note")], "Notes", False, False) == "right"
