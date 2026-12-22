import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from silent_dive import recipe
from silent_dive.learned import Learned
from silent_dive.recipe import Plan, Result

APPS = {name.lower(): Path(f"/A/{name}.app") for name in ("Notes", "Photos", "Messages", "Mail")}


@pytest.fixture(autouse=True)
def apps(monkeypatch):
    monkeypatch.setattr(recipe, "installed", lambda: APPS)
    monkeypatch.setattr(recipe, "SETTLE", 0)


def item(n, role, name, focused=False):
    return {"n": n, "role": role, "name": name, "value": "", "on": False, "focused": focused}


def screen(*items, menus=(("File > New Note", "cmd+n"), ("File > Export as PDF…", ""), ("Edit > Undo", "cmd+z")),
           title="t"):
    return {"app": "Notes", "title": title, "menus": [list(m) for m in menus], "items": list(items)}


STATE = screen(item(1, "button", "Send"), item(2, "field", "Search"), item(3, "button", "Delete"),
               item(4, "button", "Pay"), item(5, "button", "Next"), item(6, "field", "Message"))


def reply(app="Notes", *steps, **more):
    return f"```json\n{json.dumps({'app': app, 'steps': steps, **more})}\n```"


def plan(*steps, app="Notes", state=STATE, front="Notes", **more):
    return recipe.plan("do it", APPS[front.lower()], state, lambda *_: reply(app, *steps, **more))


@pytest.mark.parametrize("raw, step", [
    ("menu File > New Note", ("menu", "File > New Note")),
    ("menu File > New Note [cmd+n]", ("menu", "File > New Note")),
    ("menu file > export as pdf", ("menu", "File > Export as PDF…")),
    ("press CMD+N", ("press", "cmd+n")),
    ("click 5", ("click", "5")),
    ("double 5", ("double", "5")),
    ("set 2 red shoes", ("set", "2 red shoes")),
    ("open https://mail.google.com/x", ("open", "https://mail.google.com/x")),
    ("open sms:&body=on my way", ("open", "sms:&body=on%20my%20way")),
    ("settings wifi", ("open", "x-apple.systempreferences:com.apple.wifi-settings-extension")),
    ("say 14 miles", ("say", "14 miles")),
])
def test_a_step_it_may_take_is_kept(raw, step):
    assert plan(raw) == Plan(APPS["notes"], (step,))


@pytest.mark.parametrize("raw", [
    "menu File > Burn", "menu Window > New Note", "click 99", "double 99", "set 5 hello", "set 99 hello", "set 2",
    "press cmd+q", "press cmd+shift+q", "press ctrl+cmd+q", "press cmd+w", "press cmd+shift+d", "press cmd+space",
    "press cmd+tab", "press cmd+return", "press shift+return", "press banana", "press cmd+a cmd+b", "press ", "type ",
    "launch Notes", "", "open http://google.com", "open https://evil.example/google.com",
    "open https://google.com@evil.example/", "open https://notgoogle.com", "open file:///etc",
    "open sms:+15551234&body=hi", "open mailto:sam@x.com?body=hi", "open tel:123", "open /bin/sh",
])
def test_a_step_it_may_not_take_goes_to_the_one_that_looks(raw):
    assert plan("press cmd+n", raw) == Plan(APPS["notes"], look=True)


def test_a_settings_page_it_does_not_know_goes_to_the_one_that_looks():
    assert plan("settings bananas") == Plan(APPS["notes"], look=True)


def test_a_listed_shortcut_may_be_pressed_even_when_it_would_be_refused_unlisted():
    state = screen(menus=[("Notes > Quit Notes", "cmd+q")])
    assert plan("press cmd+q", state=state).steps == (("press", "cmd+q"),)


@pytest.mark.parametrize("text", ["no idea", "{}", "[1]", '{"app": "Notes", "steps": 3}', '{"app": "Notes"}'])
def test_a_reply_that_is_not_the_json_asked_for_means_look(text):
    assert recipe.plan("x", APPS["notes"], None, lambda *_: text) == Plan(APPS["notes"], look=True)


def test_the_flags_of_a_reply_are_read():
    assert plan(app="Photos", again=True) == Plan(APPS["photos"], again=True)
    assert plan(look=True) == Plan(APPS["notes"], look=True)
    assert plan("press cmd+n", risky=True).risky
    assert recipe.plan("x", Path("/B/Unknown.app"), None, lambda *_: "") == Plan(Path("/B/Unknown.app"), look=True)


def test_an_app_outside_the_applications_folder_can_be_used_when_it_is_in_front():
    here = Path("/B/Unknown.app")
    assert recipe.plan("x", here, STATE, lambda *_: reply("Unknown", "click 5")) == Plan(here, (("click", "5"),))


def test_steps_meant_for_an_app_that_is_not_installed_are_not_done_in_the_one_in_front():
    assert plan("press cmd+n", app="Nonesuch").steps == ()


def test_describe_lists_menus_then_controls():
    state = screen({**item(1, "checkbox", "Bold", focused=True), "on": True}, {**item(2, "field", "To"), "value": "sam"})
    assert recipe.describe(state).splitlines() == [
        "Menus:", "File: New Note [cmd+n] | Export as PDF…", "Edit: Undo [cmd+z]", 'On screen, window "t":',
        "1 checkbox Bold (on) (has the keyboard)", "2 field To = sam"]
    assert "nothing to click" in recipe.describe(screen())
    assert recipe.describe(None) == ""


GOOGLE = "https://www.google.com/search?q=x"


@pytest.mark.parametrize("kind, value, request_, app, menus, fitting", [
    ("keys", "cmd+n", "new window", "Notes", [("File > New Note", "cmd+n")], True),
    ("keys", "cmd+t", "open a new tab", "Notes", [("File > New Tab Here", "cmd+shift+t")], False),
    ("keys", "cmd+t", "open a new tab", "Notes", [("Edit > Undo", "cmd+z")], True),
    ("open", "x-apple.x", "open wifi", "Notes", [], True),
    ("open", GOOGLE, "search for the budget", "Notes", [("Edit > Find", "cmd+f")], False),
    ("open", GOOGLE, "search google for x", "Notes", [("Edit > Find", "cmd+f")], True),
    ("media", "play", "press play", "QuickTime Player", [("View > Play", "space")], False),
    ("media", "play", "pause", "Safari", [], True),
    ("media", "play", "pause the music", "QuickTime Player", [("View > Play", "space")], True),
    ("open", GOOGLE, "search for x", "Safari", [("Edit > Find", "cmd+f")], True),
])
def test_a_common_shortcut_fits_unless_the_app_lists_another_way(kind, value, request_, app, menus, fitting):
    action = NS(kind=kind, value=value)
    assert recipe.fits(action, request_, {**screen(menus=menus), "app": app}) is fitting
    assert recipe.fits(action, request_, None)


@pytest.mark.parametrize("steps, app, focused, asks", [
    ([("click", "1")], "Notes", None, "Send"),
    ([("click", "3")], "Notes", None, "Delete"),
    ([("click", "4")], "Notes", None, "Pay"),
    ([("menu", "Message > Send")], "Notes", None, "Send"),
    ([("press", "cmd+d")], "Notes", None, "Delete Note"),
    ([("press", "delete")], "Notes", None, "Delete"),
    ([("press", "return")], "Messages", None, "Press Return"),
    ([("type", "hi"), ("press", "return")], "Messages", 6, "Press Return"),
    ([("press", "return")], "Messages", 2, None),  # a search field
    ([("press", "return")], "Notes", None, None),
    ([("click", "5")], "Notes", None, None),
    ([("menu", "File > New Note")], "Notes", None, None),
    ([("type", "hi")], "Notes", None, None),
    ([("open", "sms:&body=hi")], "Messages", None, None),
])
def test_it_asks_only_before_what_cannot_be_taken_back(steps, app, focused, asks):
    state = screen(*({**i, "focused": i["n"] == focused} for i in STATE["items"]),
                   menus=[("File > New Note", "cmd+n"), ("Note > Delete Note", "cmd+d")])
    assert recipe.doubt(Plan(Path(f"/A/{app}.app"), tuple(steps)), state, "do it") == ([asks] if asks else [])


def test_the_model_and_the_words_of_the_request_can_make_it_ask():
    notes = APPS["notes"]
    assert recipe.doubt(Plan(notes, (("type", "x"),), risky=True), STATE, "do it") == ["do it"]
    assert recipe.doubt(Plan(notes, (("press", "cmd+j"),)), STATE, "delete this") == ["delete this"]
    assert recipe.doubt(Plan(notes, (("press", "cmd+n"),)), STATE, "delete this") == []


def test_return_still_asks_when_a_step_before_it_moved_the_cursor_out_of_search():
    state = screen(item(1, "field", "Search", focused=True))
    assert recipe.final([("press", "cmd+n"), ("type", "hi"), ("press", "return")], state, "Messages")


@pytest.mark.parametrize("name, role, asks", [
    ("Delete account", "row", True), ("Pay later", "button", True), ("Place your order", "link", True),
    ("Move “View of Lake.jpg” to Trash", "button", True), ("Show Trash", "button", False),
    ("Delete the old invoices before Friday please", "row", False), ("How to reset your sleep and pay less for it", "link", False),
    ("OK", "button", False),
])
def test_a_name_on_screen_can_ask_but_never_talk_it_out_of_asking(name, role, asks):
    assert bool(recipe.final([("click", "1")], screen(item(1, role, name)), "Notes")) is asks


def test_agreeing_asks_when_the_window_warns():
    state = screen(item(1, "button", "OK", focused=True), item(2, "text", "This cannot be undone."))
    assert recipe.final([("click", "1")], state, "Notes") == ["OK"] == recipe.final([("press", "return")], state, "Notes")


def test_warming_up_reads_the_start_of_the_real_prompt():
    seen = []
    recipe.warm("Notes", STATE, lambda *a: seen.append(a))
    recipe.plan("do it", APPS["notes"], STATE, lambda *a: seen.append(a) or "")
    (system, user, tokens), (real_system, real) = seen
    assert system == real_system and tokens == 1 and user.endswith("Request: ") and real == user + "do it"


class Panel:
    """Records what is done to apps. Each read gives the next screen, then the last one again."""

    def __init__(self, *screens):
        self.log, self.screens = [], list(screens)

    def read(self, app, cancelled=None):
        return self.screens.pop(0) if len(self.screens) > 1 else self.screens[0]

    def act(self, app, strokes=None, text="", cancelled=None, paste=False):
        if strokes or text:
            self.log.append(("paste" if paste else "act", app.stem, strokes or text))

    def click(self, app, n, count=1, cancelled=None):
        self.log.append(("click", n, count))


@pytest.fixture
def work(monkeypatch, tmp_path):
    def run(*replies, screens=(screen(title="after"),), state=STATE, yes=True, cancelled=lambda: False,
            learned=None, request="do it"):
        panel, asked, prompts, left = Panel(*screens), [], [], list(replies)
        monkeypatch.setattr(recipe, "open_it", lambda what: panel.log.append(("open", what)))

        def chat(system, user):
            prompts.append(user)
            return left.pop(0)

        learned = learned or Learned(tmp_path / "learned.json")
        got = recipe.work(request, APPS["notes"], state, panel, chat, lambda words: None, cancelled,
                          lambda why: asked.append(why) or yes, learned)
        return got, panel.log, asked, prompts, learned

    return run


CMD_N = ("act", "Notes", [[45, 1 << 20]])
NEW = reply("Notes", "press cmd+n")


def test_one_round_is_done_and_remembered(work):
    got, log, asked, prompts, learned = work(NEW)
    assert got == Result("done", "Notes: ⌘N", APPS["notes"]) and log == [CMD_N] and asked == []
    assert learned.recall("do it", "Notes") == ["press cmd+n"]


def test_again_means_another_round_told_what_is_done(work):
    got, log, _, prompts, _ = work(reply("Notes", "press cmd+n", again=True), reply("Notes", "type hi"))
    assert got.said == "Notes: ⌘N, then “hi”" and log == [CMD_N, ("act", "Notes", "hi")]
    assert "Done so far: press cmd+n" in prompts[1]


def test_again_without_steps_is_asked_once_more_then_freefall_looks(work):
    empty = reply("Notes", again=True)
    got, log, _, prompts, _ = work(empty, NEW)
    assert got.status == "done" and log == [CMD_N] and "had no steps" in prompts[1]
    assert work(empty, empty, request="do another")[0] == Result("look", app=APPS["notes"])


def test_after_switching_apps_it_plans_with_that_apps_menus(work):
    photos = screen(menus=[("Image > Rotate", "cmd+r")], title="pics")
    got, log, _, prompts, _ = work(reply("Photos", again=True), reply("Photos", "press cmd+r"), screens=[photos])
    assert got.app == APPS["photos"] and log == [("open", "/A/Photos.app"), ("act", "Photos", [[15, 1 << 20]])]
    assert "Image: Rotate" in prompts[1] and "In front: Photos" in prompts[1]


@pytest.mark.parametrize("yes, status, done", [(True, "done", [("click", 1, 1)]), (False, "cancelled", [])])
def test_it_asks_for_each_risky_thing_and_a_no_does_nothing(work, yes, status, done):
    send = reply("Notes", "click 1", again=True)
    got, log, asked, _, learned = work(send, reply("Notes", "click 3"), reply("Notes", "say ok"), yes=yes,
                                       screens=[screen(*STATE["items"], title="next")])
    assert got.status == status and asked == (["Send?", "Delete?"] if yes else ["Send?"])
    assert log == done + ([("click", 3, 1)] if yes else [])
    assert learned.recall("do it", "Notes") is None  # not replayed without asking


def test_a_no_in_a_later_round_is_not_reported_as_done(work):
    got, *_ = work(reply("Notes", "press cmd+n", again=True), reply("Notes", "click 1"), yes=False,
                   screens=[screen(*STATE["items"], title="next")])
    assert got.status == "cancelled"


def test_cancel_part_way_does_no_further_step(work):
    checks = iter([False, False])
    got, log, *_ = work(reply("Notes", "press cmd+n", "type hi"), cancelled=lambda: next(checks, True))
    assert got == Result("cancelled") and log == [CMD_N]


def test_an_unchanged_screen_means_another_way_and_the_same_steps_twice_means_stop(work):
    click = reply("Notes", "click 5")
    got, log, _, prompts, _ = work(click, click, screens=[STATE])
    assert got.status == "done" and log == [("click", 5, 1)] and "try another way" in prompts[1]


def test_typed_text_is_never_typed_twice_when_the_app_does_not_list_it(work):
    got, log, *_ = work(reply("Notes", "type hi"), screens=[STATE])
    assert got.status == "done" and log == [("act", "Notes", "hi")]


def test_paragraphs_are_kept_where_people_write_and_never_press_return_elsewhere(work):
    essay = "type The Moon\n\n" + "It is bright. " * 100
    got, log, *_ = work(reply("Notes", essay))
    enter = ("act", "Notes", [[36, 0]])
    assert got.status == "done" and log == [("act", "Notes", "The Moon"), enter, enter, ("act", "Notes", essay[14:].strip())]
    assert recipe._step("type a\nb", {**STATE, "app": "Slack"}) == ("type", "a b")
    assert recipe._step("type a\nb", None) == ("type", "a b")


def test_it_waits_for_a_page_before_typing_into_it(work, monkeypatch):
    monkeypatch.setattr(recipe, "PAGE", 0)
    monkeypatch.setattr(Panel, "front", lambda self: Path("/A/Safari.app"), raising=False)
    got, log, _, prompts, _ = work(reply("Notes", "open https://docs.google.com/document/create", "type hi"),
                                   reply("Safari", "type hi"))
    assert got.status == "done" and "Done so far: open https://docs" in prompts[1]
    assert log == [("open", "https://docs.google.com/document/create"), ("act", "Safari", "hi")]


DOC = "open https://docs.google.com/document/create"


@pytest.mark.parametrize("front, replies, status, typed", [
    ("Safari", [reply("Notes", DOC, again=True), reply("Safari", "type hi")], "done", True),  # it asked to see the page
    ("Safari", [reply("Notes", DOC, "type hi"), *[reply("Safari", DOC, "type hi")] * 2], "look", False),  # not one new document after another
    ("Notes", [reply("Notes", DOC, "type hi")] * 2, "failed", False),  # no browser came: not into the app from before
])
def test_after_a_page_opens(work, monkeypatch, front, replies, status, typed):
    monkeypatch.setattr(recipe, "PAGE", 0)
    monkeypatch.setattr(Panel, "front", lambda self: Path(f"/A/{front}.app") if front == "Safari" else APPS["notes"], raising=False)
    got, log, *_ = work(*replies)
    assert got.status == status and sum(step[0] == "open" for step in log) == 1 and (("act", front, "hi") in log) == typed


def test_a_yes_is_asked_for_what_is_really_done(work, monkeypatch):
    monkeypatch.setattr(recipe, "PAGE", 0)
    monkeypatch.setattr(Panel, "front", lambda self: Path("/A/Safari.app"), raising=False)
    got, log, asked, *_ = work(reply("Notes", DOC, "type hi", "press return"), reply("Safari", "type other", "press return"), yes=False)
    assert got.status == "cancelled" and len(asked) == 1 and [step[0] for step in log] == ["open"]


def test_an_app_that_is_not_installed_does_not_crash(work):
    got, log, *_ = work(reply("Canvas", again=True), NEW)
    assert got.status == "done" and log == [CMD_N]


@pytest.mark.parametrize("app, step, focus, asks", [
    ("Notes", "type a\nb", "Note", False), ("Slack", "type a\nb", "Message", True),
    ("Cursor", "type a\nb", "main.py", False), ("Cursor", "type a\nb", "Terminal 1, zsh", True), ("Cursor", "type a\nb", "", True),
    ("Cursor", "type ab", "", False)])
def test_line_breaks_ask_where_they_could_run_or_send_something(app, step, focus, asks):
    state = {**screen(item(1, "area", focus, focused=True), item(2, "tab", "Terminal 1, zsh")), "app": app}
    do = (tuple(step.split(" ", 1)),)
    assert bool(recipe.final(do, state, app)) is asks
    if app == "Cursor" and "\n" in step:
        assert recipe.final((("click", "2"), *do), state, app) and recipe.final((("press", "ctrl+`"), *do), state, app)


@pytest.mark.parametrize("raw", ["set 6 hi\nthere", "say a\nb", "open https://google.com/\nx"])
def test_a_line_break_is_only_for_typing(raw):
    assert plan(raw).look


def test_only_a_request_to_write_something_gets_the_hint_for_it():
    seen = []
    for request in ("write an essay about the moon", "write thanks for your help", "close this tab"):
        recipe.plan(request, APPS["notes"], STATE, lambda system, user: seen.append(recipe.COMPOSE_HINT in user) or "{}")
    assert seen == [True, False, False]


def test_could_not_is_a_failure_not_done(work):
    got, *_ = work(reply("Notes", "press cmd+n", again=True), reply("Notes", "say Forbidden. Not trusted."))
    assert (got.status, got.said) == ("failed", "Forbidden. Not trusted.")


def test_a_site_it_does_not_know_is_searched_for():
    assert "q=canvas+login" in recipe._unknown_site("check my grades on canvas", STATE)
    assert not recipe._unknown_site("search for cats on youtube", STATE)
    assert not recipe._unknown_site("check my grades on canvas", screen(title="Canvas dashboard"))
    assert not recipe._unknown_site("go back", STATE)


def test_code_is_pasted_whole_into_an_editor_but_not_into_its_terminal():
    code = "def f():\n    if x:\n\treturn 1"
    editor = {**STATE, "app": "Visual Studio Code"}
    step = recipe._step("type " + code, editor)
    assert step == ("type", code)
    panel = Panel(editor)
    recipe._take(step, Path("/A/Visual Studio Code.app"), editor, panel, lambda: False)
    assert panel.log == [("paste", "Visual Studio Code", code)]
    terminal = {**editor, "items": [{**STATE["items"][5], "name": "Terminal 1, zsh", "focused": True}]}
    assert recipe._step("type a\nb", terminal) == ("type", "a b")


def test_only_the_users_own_html_pages_open(monkeypatch, tmp_path):
    monkeypatch.setattr(recipe.Path, "home", lambda: tmp_path)
    found = []
    monkeypatch.setattr(recipe.subprocess, "run", lambda *a, **k: NS(stdout="\n".join(map(str, found))))
    old, new, hidden = tmp_path / "old/index.html", tmp_path / "my site/index.html", tmp_path / ".x/index.html"
    for n, file in enumerate((old, new, hidden)):
        file.parent.mkdir()
        file.write_text("hi")
        os.utime(file, (n, n))
        found.append(file)
    (tmp_path / "notes.txt").write_text("hi")
    newest = new.resolve().as_uri()
    assert recipe._step("open index.html", STATE) == ("open", newest) and recipe.shown(("open", newest)) == "opened index.html"
    assert recipe._step(f"open {old}", STATE) == ("open", old.resolve().as_uri())
    assert recipe._step(f"open {newest}", STATE) == ("open", newest)
    downloaded, script, link = tmp_path / "Downloads/index.html", tmp_path / "run.command", tmp_path / "link.html"
    downloaded.parent.mkdir()
    downloaded.write_text("hi")
    script.write_text("hi")
    link.symlink_to(script)
    found.append(downloaded)
    assert recipe._step("open index.html", STATE) == ("open", newest)
    for bad in (downloaded, link):
        with pytest.raises(ValueError):
            recipe._step(f"open {bad}", STATE)
    found.clear()
    for bad in (tmp_path / "notes.txt", "missing.html", 'a" || b.html', "https://evil.example/index.html"):
        with pytest.raises((ValueError, KeyError)):
            recipe._step(f"open {bad}", STATE)


def test_a_forgotten_bracket_after_the_steps_is_put_back():
    raw = '{"app": "Notes", "steps": ["type She said \\"hi\\", ok.", "again": false, "risky": false}'
    got = recipe.plan("do it", APPS["notes"], STATE, lambda *_: raw)
    assert got.steps == (("type", 'She said "hi", ok.'),) and not got.look


def test_an_answer_is_said_and_not_remembered(work):
    got, log, _, _, learned = work(reply("Notes", "say 14 miles"))
    assert got == Result("done", "14 miles", APPS["notes"]) and log == []
    assert learned.recall("do it", "Notes") is None


def test_what_worked_before_is_done_without_the_model(work, tmp_path):
    learned = Learned(tmp_path / "l.json")
    learned.keep("do it", "Notes", ["press cmd+n"])
    got, log, _, prompts, _ = work(learned=learned)
    assert got.status == "done" and log == [CMD_N] and prompts == []


def test_looking_is_handed_back(work):
    got, log, *_ = work(reply("Notes", look=True))
    assert got == Result("look", app=APPS["notes"]) and log == []


def test_nothing_is_deleted_when_its_row_did_not_get_selected(work):
    rows = item(1, "row", "Old note"), {**item(2, "row", "My diary"), "on": True}, item(3, "button", "Delete")
    with pytest.raises(RuntimeError, match="could not select “Old note”"):
        work(reply("Notes", "click 1", "click 3"), state=screen(*rows), screens=[screen(*rows)])
    chosen = [{**rows[0], "on": True}, {**rows[1], "on": False}, rows[2]]
    _, log, asked, *_ = work(reply("Notes", "click 1", "click 3"), state=screen(*rows), screens=[screen(*chosen)])
    assert log == [("click", 1, 1), ("click", 3, 1)] and asked == ["Delete?"]


def test_a_choice_in_a_popup_is_opened_and_picked(work):
    state = screen(item(7, "popup", "Language"))
    choices = screen(item(1, "menuitem", "English"), item(2, "menuitem", "French (France)"))
    _, log, *_ = work(reply("Notes", "set 7 french"), state=state, screens=[choices])
    assert log == [("click", 7, 1), ("click", 2, 1)]


def test_a_control_that_is_gone_gets_one_other_try(work, monkeypatch):
    def gone(*_, **__):
        raise recipe.Gone("gone")

    monkeypatch.setattr(Panel, "click", gone)
    got, log, _, prompts, _ = work(reply("Notes", "click 5"), NEW)
    assert log == [CMD_N] and got.status == "done" and "did not work" in prompts[1]
    with pytest.raises(recipe.Gone):
        work(reply("Notes", "click 5"), reply("Notes", "click 5"), screens=[STATE], request="do it now")


def test_a_question_gets_its_answer_and_is_not_replayed_without_one(work):
    got, _, _, _, learned = work(reply("Notes", "press cmd+n", again=True), reply("Notes", "say maple-42"), request="what is the code")
    assert got.said == "maple-42" and learned.recall("what is the code", "Notes") is None
    assert work(reply("Notes", "press cmd+n", again=True), reply("Notes", "say ok"))[0].said == "Notes: ⌘N"


@pytest.mark.parametrize("name, asks", [("FaceTime", True), ("FaceTime Video", True), ("Start Video", True),
                                        ("Dial", True), ("Video", False), ("Hide FaceTime", False)])
def test_a_button_that_starts_a_call_asks(name, asks):
    assert bool(recipe.final([("click", "1")], screen(item(1, "button", name)), "Messages")) is asks


def test_a_new_email_is_looked_at_before_anything_is_typed():
    mail = {**STATE, "app": "Mail"}
    steps = "press cmd+n", "type sam", "press return", "type I am late"
    now = recipe.plan("email sam", APPS["mail"], mail, lambda *_: reply("Mail", *steps))
    assert now.steps == (("press", "cmd+n"),) and now.again
    assert len(plan(*steps).steps) == 4  # in Notes the cursor is where the words go


def test_a_name_is_not_an_address():
    assert plan("open mailto:sam?subject=Late&body=I am late").steps == (("open", "mailto:?subject=Late&body=I%20am%20late"),)
