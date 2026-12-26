import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from silent_dive import UNREVIEWED, actions, browse, live, memory, record
from silent_dive import settings as brains
from silent_dive.clip import list_clips
from silent_dive.recipe import Plan, Result

TAKE = (["frame", "frame"], [100.0, 101.0], None)


def handle(request, do=lambda request, think: ("done", f"did {request}"), cancelled=lambda: False, read=""):
    """What it showed."""
    shown = []

    def decide(take, think):
        if isinstance(request, Exception):
            raise request
        if read:
            think("Looks like that", read)
        return request() if callable(request) else request

    with ThreadPoolExecutor(1) as pool:
        live.handle(TAKE, decide, do, lambda *words: shown.append(words), cancelled, pool)
    return shown


def broken(*_):
    raise RuntimeError("the panel broke")


READING = ("think", "Reading your lips", "")


def test_it_says_what_it_does_and_does_it_at_once():
    assert handle("go back") == [READING, ("act", "Go back", ""), ("done", "did go back", "Understood: “go back”")]
    assert handle("go back", do=lambda *_: ("done", "Go back"))[-1] == ("done", "Go back", "")  # once is enough
    assert handle("x", do=lambda *_: ("cancelled", ""))[-1][:2] == ("stop", "Cancelled")
    assert handle("x", do=broken)[-1] == ("error", "the panel broke")
    assert handle("x", do=lambda *_: ("stopped", "stopped"))[-1] == ("error", "stopped", "Understood: “x”")
    assert handle(ValueError("I saw no words."))[-1] == ("error", "I saw no words.", live.AGAIN)
    assert handle(None)[-1] == ("error", "I did not get that", live.AGAIN)
    assert "“open the pile”" in handle(None, read="open the pile")[-1][2]
    assert handle(KeyError("5"))[-1][1] == "Something went wrong"  # not a bare '5'
    assert ("act", "X", "Clicked") in handle("x", do=lambda r, think: think("Clicked") or ("done", ""))


NOTES = Path("/A/Notes.app")
LOOK, NEW_NOTE = Plan(NOTES, look=True), Plan(NOTES, (("press", "cmd+n"),))
DRAFT, SEND = Plan(NOTES, (("open", "sms:&body=hello"),)), Plan(NOTES, (("press", "return"),))


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(live.recipe, "installed", lambda: {"notes": NOTES})
    monkeypatch.setattr(live.recipe, "SETTLE", 0)
    return memory.Memory(":memory:")


@pytest.mark.parametrize("request_, steps, yes, asked, did", [
    ("go back", None, False, 0, ["key"]),
    ("make a new note", NEW_NOTE, False, 0, ["steps"]),
    ("quit this app", None, False, 1, []),
    ("text mom hello", DRAFT, False, 0, ["steps"]),
    ("delete this note", NEW_NOTE, False, 1, []),
    ("send this message now", SEND, False, 1, []),
    ("send this message now", SEND, True, 1, ["steps"]),
])
@pytest.mark.parametrize("acting", [True, False])
def test_the_quickest_way_and_only_what_cannot_be_undone_asks(monkeypatch, notes, request_, steps, yes, asked, did,
                                                              acting):
    asks, done = [], []
    monkeypatch.setattr(live.recipe, "plan", lambda *_, **k: steps)
    monkeypatch.setattr(live.recipe, "open_it", lambda what: done.append("steps"))
    panel = NS(ask=lambda title, text, cancelled: asks.append(title) or yes, front=lambda: Path("/A/Notes.app"),
               press=lambda *_: done.append("key"), read=lambda *_, **k: {},
               act=lambda *_, **k: done.append("steps"), settle=lambda *_, **k: None)
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel, None, acting, lambda: False, pool, notes)
        status, _ = do(request_, lambda words: None)
    if acting:
        assert (len(asks), done, status) == (asked, did, "done" if did else "cancelled")
    else:
        assert asks == [] and done == [] and status == "done"
    assert [task["ended"] for task in notes.recent()] == [status]


def test_a_dry_run_only_says_that_it_would_look(monkeypatch, notes):
    monkeypatch.setattr(live.recipe, "plan", lambda *_: LOOK)
    panel = NS(front=lambda: NOTES, read=lambda *_, **k: {})
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel, None, False, lambda: False, pool, notes)
        assert do("read this page", lambda words: None) == (
            "done", "Would do: look at a picture of Notes's window and go on from there")


def test_cancel_while_working_frees_the_user_and_is_remembered_as_cancelled(monkeypatch, notes):
    going = threading.Event()
    monkeypatch.setattr(live.recipe, "work", lambda *_: going.wait(5) and Result("done"))
    panel = NS(front=lambda: NOTES, read=lambda *_, **k: {})
    answers = iter([False])  # not while the app is read, then while it works
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel, None, True, lambda: next(answers, True), pool, notes)
        assert do("make a new note", lambda words: None) == ("cancelled", "")
        assert notes.recent() == [{"taken_for": "make a new note", "ended": "cancelled"}]  # before work() finds out
        going.set()


def test_an_error_ends_the_task_and_is_still_raised(monkeypatch, notes):
    monkeypatch.setattr(live.recipe, "work", broken)
    panel = NS(front=lambda: NOTES, read=lambda *_, **k: {})
    with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="broke"):
        live.doer(panel, None, True, lambda: False, pool, notes)("make a new note", lambda words: None)
    assert notes.recent()[0]["ended"] == "failed"


def test_the_planner_hears_what_was_asked_before_and_forgets_on_request(monkeypatch, notes):
    heard = []
    monkeypatch.setattr(live.recipe, "plan", lambda request, here, state, chat, before="": heard.append(before) or NEW_NOTE)
    panel = NS(front=lambda: NOTES, read=lambda *_, **k: {}, press=lambda *_: None)
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel, None, False, lambda: False, pool, notes)
        do("write a page about llamas", lambda words: None)
        do("put it in blue", lambda words: None)
        assert "llamas" not in heard[0] and "llamas" in heard[1]
        assert do("forget everything", lambda words: None)[0] == "done"
        do("put it in green", lambda words: None)
    assert "llamas" not in heard[2] and len(heard) == 3  # forgetting took no model


@pytest.mark.parametrize("yes", [True, False])
def test_forgetting_everything_asks_first(notes, yes):
    notes.begin("write a page about llamas", "Notes").end("done")
    asked = []
    panel = NS(ask=lambda why, text, cancelled: asked.append((why, text)) or yes)
    with ThreadPoolExecutor(1) as pool:
        status, _ = live.doer(panel, None, True, lambda: False, pool, notes)("forget everything", lambda words: None)
    assert asked == [("Forget everything I remember?", "Understood: “forget everything”")] and status == ("done" if yes else "cancelled")
    assert bool(notes.recent()) is not yes


@pytest.mark.parametrize("missing, acting, stops", [
    ([], True, False), (["Screen Recording"], True, False), (["Accessibility"], True, True), (["Accessibility"], False, False)])
def test_only_what_acting_cannot_do_without_stops_the_start(capsys, missing, acting, stops):
    with pytest.raises(RuntimeError, match="Accessibility") if stops else nullcontext():
        live.check_allowed(NS(missing=lambda: missing), acting)
    assert ("Note:" in capsys.readouterr().out) == (bool(missing) and not stops)


def test_reading_ahead_does_not_pile_up_and_its_errors_stay_inside(monkeypatch, capsys):
    going, reads = threading.Event(), []

    def look_at(panel):
        reads.append(panel)
        going.wait(5)
        raise RuntimeError("panel closed")

    monkeypatch.setattr(live.recipe, "look_at", look_at)
    eyes = live.Eyes("panel", None)
    eyes.open()
    eyes.front = "Terminal: zsh"
    eyes.open()
    assert eyes.front == ""  # another app may be in front by now
    going.set()
    assert eyes.last.result(5) is None and reads == ["panel"]
    eyes.open()
    eyes.pool.shutdown()
    assert reads == ["panel", "panel"] and "Not read in advance: panel closed" in capsys.readouterr().out


def test_the_ai_is_told_what_is_in_front(monkeypatch):
    monkeypatch.setattr(live.recipe, "look_at", lambda panel: (Path("/A/Safari.app"), {"title": "ChatGPT"}))
    monkeypatch.setattr(live.recipe, "warm", lambda *_: None)
    eyes, seen = live.Eyes("panel", None), []
    eyes.open()
    eyes.last.result(5)
    monkeypatch.setattr(live, "mouth", lambda *_: "crops")
    monkeypatch.setattr(live, "readings", lambda *_: ["ask the child hi"])
    monkeypatch.setattr(live, "closest", lambda *a, **k: (["go back"], False))
    chat = lambda system, user: seen.append(user) or '["ask chatgpt hi"]'  # noqa: E731
    decide = live.decider(None, None, chat, front=lambda: eyes.front)
    assert decide((np.zeros(2), [0.0, 1.0], None), lambda *_: None) == "ask chatgpt hi"
    assert '"in_front": "Safari: ChatGPT"' in seen[0] and "recent" not in seen[0]
    decide((np.zeros(2), [0.0, 1.0], None), lambda *_: None)
    assert '"recent": [{"read": "ask the child hi", "taken_for": "ask chatgpt hi"}]' in seen[1]
    ended = [{"taken_for": "ask chatgpt hi", "ended": "cancelled"}]
    decide = live.decider(None, None, chat, ended=lambda: ended)
    for _ in range(2):
        decide((np.zeros(2), [0.0, 1.0], None), lambda *_: None)
    assert '"taken_for": "ask chatgpt hi", "ended": "cancelled"' in seen[-1]  # so it is not guessed again


def test_cancel_while_reading_frees_the_user_and_does_nothing():
    going = threading.Event()
    before = iter([False, False, False])

    def cancelled():
        if next(before, True):
            going.set()
            return True
        return False

    def slow():
        going.wait(5)
        return "go back"

    assert [s[:2] for s in handle(slow, do=broken, cancelled=cancelled)] == [READING[:2], ("stop", "Cancelled")]


def test_the_reader_tells_the_user_what_it_is_thinking(monkeypatch):
    def mouth(frames, times, points):
        assert times.tolist() == [0.0, 1.0]  # not the camera's clock
        return "crops"

    said = []
    monkeypatch.setattr(live, "mouth", mouth)
    monkeypatch.setattr(live, "readings", lambda *_: ["open the pile"])
    take = (np.zeros(2), [100.0, 101.0], None)
    for sure, request in ((True, "go back"), (False, "open the file")):
        monkeypatch.setattr(live, "closest", lambda *a, **k: (["go back"], sure))
        assert live.decider(None, None, lambda *_: '["open the file"]')(take, lambda text, read: said.append(text)) == request
    assert len(said) == 1 and "open the pile" in said[0]


class Still:
    """The user's hands, doing nothing."""

    stopped = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.fixture
def app(monkeypatch, notes):
    log = NS(closed=[], shown=[], pressed=[], takes=[TAKE], request="tell sam hello", held=None, chosen={}, stored=[], read_with=[],
             missing=[])

    class Closes:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            return NS(
                chat=lambda *_: "", missing=lambda: log.missing, held=lambda: next(log.held), presses=0, ready=lambda: None,
                read=lambda *_, **k: {},
                ask=lambda *a, **k: True, show=lambda state, title, text: log.shown.append((state, title)),
                press=lambda *keys: log.pressed.append(keys), lips=None, front=lambda: Path("/A/Notes.app"))

        def __exit__(self, *_):
            log.closed.append(self.name)

    def remember(path="on disk"):  # never runs/memory.db
        log.stored.append(path)
        return NS(begin=notes.begin, command=notes.command, recent=notes.recent, recall=notes.recall,
                  similar=notes.similar, close=lambda: log.closed.append("memory"))

    def film(held, camera, tracker, show, lips):
        if not log.takes:
            raise KeyboardInterrupt
        return log.takes.pop()

    monkeypatch.setattr(live.recipe, "plan", lambda *_: NEW_NOTE)
    monkeypatch.setattr(live.recipe, "work", lambda *_: Result("done", "did it"))
    monkeypatch.setattr(memory, "Memory", remember)
    monkeypatch.setattr(brains, "settings", lambda: log.chosen)  # never the user's .env
    fakes = dict(planner=NS(Planner=lambda model: Closes("planner")),
                 panel=NS(Panel=lambda: Closes("panel")),
                 listen=NS(film=film, TalkKey=lambda: Closes("key"), Camera=lambda: Closes("camera")))
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, f"silent_dive.{name}", fake)
    monkeypatch.setattr(live, "Tracker", lambda: nullcontext())
    monkeypatch.setattr(live, "TAP_SECONDS", 0)  # this film takes no time, which would be a tap
    monkeypatch.setattr(live, "MANNERS", Path("/nowhere/instructions.txt"))
    monkeypatch.setitem(sys.modules, "silent_dive.watch", NS(Hands=Still))
    monkeypatch.setattr(live, "in_use", lambda p: f"{p}-chosen")  # never the user's runs/
    monkeypatch.setattr(live, "load_reader", lambda p: (log.read_with.append(p), (NS(), None))[1])
    monkeypatch.setattr(live, "quick", lambda *_: None)
    monkeypatch.setattr(live, "decider", lambda *_: lambda take, think: log.request)
    monkeypatch.setattr(live, "decode", lambda video: TAKE[:2])

    def run(*args, request="tell sam hello", chosen=None):
        log.request, log.chosen = request, chosen or {}
        log.held = iter([True, False, True])  # pressed, let go, pressed again: then film ends the session
        monkeypatch.setattr(sys, "argv", ["live", "--participant", "p1", *args])
        live.main()
        return log

    return run


def test_default_is_dry_run_and_ctrl_c_closes_everything(app):
    log = app()
    assert log.stored == [":memory:"]  # what it would do was not done
    assert log.shown[-1] == ("done", "Dry run. Would do: Notes: ⌘N")  # or it looks as if it had acted
    assert log.closed == ["panel", "camera", "memory", "planner", "panel", "key"]


def test_only_act_acts(app, capsys):
    log = app("--act")
    assert log.stored == ["on disk"] and log.shown[-1] == ("done", "did it")
    assert "Tap right Option" in capsys.readouterr().out


def test_a_shortcut_is_pressed_at_once_and_only_when_acting(app):
    log = app(request="open a new tab")
    assert log.pressed == [] and log.shown[-1] == ("done", "Dry run. Would do: open a new tab")
    log.takes.append(TAKE)
    app("--act", request="open a new tab")
    assert log.pressed == [("keys", actions.strokes("cmd+t"))]


def test_replay_runs_once_in_dry_run(app, tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"x")
    log = app("--replay", str(tmp_path / "v.mp4"))
    assert log.shown[-1] == ("done", "Dry run. Would do: Notes: ⌘N") and log.takes == [TAKE]


@pytest.mark.parametrize("options, trust", [((), True), (("--no-trust-checks",), False)])
def test_trust_checks_are_on_unless_turned_off(app, monkeypatch, capsys, options, trust):
    seen = []
    monkeypatch.setattr(live, "doer", lambda *a: seen.append(a[-1]) or (lambda request, think: ("done", "")))
    app("--act", *options)
    assert seen == [trust] and ("TRUST CHECKS OFF" in capsys.readouterr().out) != trust


def test_replay_with_act_is_refused(app):
    with pytest.raises(SystemExit, match="dry run"):
        app("--replay", "v.mp4", "--act")


def test_bad_participant_is_refused(app):
    with pytest.raises(SystemExit, match="letters"):
        app("--participant", "../x")


def test_it_says_that_all_stays_here(app, capsys):
    app()
    assert "Everything stays on this Mac" in capsys.readouterr().out


def test_another_brain_is_named_and_the_key_is_not(app, capsys, monkeypatch):
    brain = sys.modules["silent_dive.planner"].Planner  # the same fake, under another name
    monkeypatch.setitem(sys.modules, "silent_dive.openrouter", NS(OpenRouter=lambda model, key: brain(model)))
    monkeypatch.setattr(brains, "settings", lambda: {"SILENT_DIVE_BRAIN": "openrouter", "SILENT_DIVE_MODEL": "a/b",
                                                    "OPENROUTER_API_KEY": "sk-secret"})
    log = app()
    out = capsys.readouterr().out
    assert "openrouter, a/b" in out and "picture of its window" in out and "sk-secret" not in out
    assert log.closed == ["panel", "camera", "memory", "planner", "panel", "key"]


def test_reads_with_the_models_in_use(app):
    assert app().read_with == ["p1-chosen"]


@pytest.mark.parametrize("chosen", [{"SILENT_DIVE_BRAIN": "gpt"}, {"SILENT_DIVE_BRAIN": "openrouter"}])
def test_a_wrong_choice_fails_before_the_models_load(app, monkeypatch, chosen):
    monkeypatch.setattr(brains, "settings", lambda: chosen)
    monkeypatch.setattr(live, "load_reader", lambda p: pytest.fail("loaded the models"))
    with pytest.raises(SystemExit, match="BRAIN|OPENROUTER_API_KEY"):
        app()


def test_no_planner_runs_a_known_command_without_a_model(app):
    log = app("--act", "--no-planner", request="open a new tab")
    assert log.pressed == [("keys", actions.strokes("cmd+t"))]
    assert "planner" not in log.closed  # it was not started
    assert log.shown[-1][0] == "done"


def test_no_planner_refuses_what_needs_a_model(app, capsys):
    log = app("--act", "--no-planner", request="tell sam hello")
    assert log.pressed == [] and "planner" not in log.closed
    assert log.shown[-1] == ("error", "That needs the planner. Start again without --no-planner.")
    assert "No planner" in capsys.readouterr().out


def test_a_tap_while_the_app_is_read_cancels_before_a_known_command_runs(monkeypatch, notes):
    pressed = []
    monkeypatch.setattr(live.recipe, "installed", lambda: {"safari": Path("/Applications/Safari.app")})
    state = {"cancelled": False}

    def read(*_, **k):
        state["cancelled"] = True  # the user tapped right Option during the read, which then comes back empty
        return {}

    panel = NS(ask=lambda *a, **k: True, front=lambda: Path("/Applications/Safari.app"), press=lambda *k: pressed.append(k), read=read)
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel, None, True, lambda: state["cancelled"], pool, notes, False)
        assert do("close this tab", lambda words: None) == ("cancelled", "")
    assert pressed == []


def test_no_planner_does_not_read_freely_when_unsure(monkeypatch):
    monkeypatch.setattr(live, "mouth", lambda *a: np.zeros(2))
    monkeypatch.setattr(live, "readings", lambda *a: pytest.fail("free reading is wasted without a planner"))
    monkeypatch.setattr(live, "closest", lambda *a, **k: (["go back"], False))
    take = (np.zeros(2), [100.0, 101.0], None)
    assert live.decider(None, None, live.NoPlanner.chat)(take, lambda *_: None) is None
    monkeypatch.setattr(live, "closest", lambda *a, **k: (["go back"], True))
    assert live.decider(None, None, live.NoPlanner.chat)(take, lambda *_: None) == "go back"


def test_no_planner_in_dry_run_starts_nothing_and_refuses(app):
    log = app("--no-planner", request="tell sam hello")
    assert "planner" not in log.closed and log.pressed == [] and log.shown[-1][0] == "error"


# --free-text without a planner: typing and searches from the user's own free reading, confirmed first

def free_decider(monkeypatch, texts, sure=False):
    monkeypatch.setattr(live, "mouth", lambda *a: np.zeros(2))
    monkeypatch.setattr(live, "closest", lambda *a, **k: (["go back"], sure))
    monkeypatch.setattr(live, "readings", lambda *a: texts if texts is not None else pytest.fail("no free reading"))
    decide = live.decider(None, None, live.NoPlanner.chat, free_text=True)
    return decide((np.zeros(2), [100.0, 101.0], None), lambda *_: None)


def test_free_text_takes_the_best_reading_that_types_or_searches(monkeypatch):
    assert free_decider(monkeypatch, ["tip hello world", "type hello world", "search for cats"]) == "type hello world"
    assert free_decider(monkeypatch, ["search youtube for cats"]) == "search youtube for cats"
    assert free_decider(monkeypatch, ["open github", "go back now", "next tab"]) is None  # commands are not free text
    assert free_decider(monkeypatch, ["a", "b", "c", "type four"]) is None  # only the first three readings count


def test_a_sure_command_never_reads_freely(monkeypatch):
    assert free_decider(monkeypatch, None, sure=True) == "go back"


def test_free_text_is_off_by_default(monkeypatch):
    monkeypatch.setattr(live, "mouth", lambda *a: np.zeros(2))
    monkeypatch.setattr(live, "closest", lambda *a, **k: (["go back"], False))
    monkeypatch.setattr(live, "readings", lambda *a: pytest.fail("free reading is off without --free-text"))
    assert live.decider(None, None, live.NoPlanner.chat)((np.zeros(2), [100.0, 101.0], None), lambda *_: None) is None


@pytest.mark.parametrize("request_,kind,shown", [
    ("type hello world", "type", "Type “hello world”?"),
    ("search youtube for cats", "open", "Search youtube for cats?"),
])
@pytest.mark.parametrize("yes", [True, False])
def test_no_planner_shows_the_words_and_runs_only_on_yes(monkeypatch, notes, request_, kind, shown, yes):
    asks, done = [], []
    monkeypatch.setattr(live.actions, "open_it", lambda target: done.append(("open", target)))
    panel = NS(ask=lambda title, text, cancelled: asks.append(title) or yes, press=lambda *a: done.append(a),
               front=lambda: pytest.fail("no need to read the app"), read=lambda *_, **k: {})
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel, None, True, lambda: False, pool, notes, False)
        status, _ = do(request_, lambda words: None)
    assert asks == [shown]
    if yes:
        assert status == "done" and len(done) == 1
        assert done[0] == ("type", "hello world") if kind == "type" else done[0][1].startswith("https://www.youtube.com/")
    else:
        assert (status, done) == ("cancelled", [])


def test_no_planner_dry_run_only_says_what_it_would_type(notes):
    panel = NS(ask=lambda *a, **k: pytest.fail("a dry run asks nothing"), press=lambda *a: pytest.fail("pressed"))
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel, None, False, lambda: False, pool, notes, False)
        assert do("type hello", lambda words: None) == ("done", "Would do: Typed hello")


def test_from_words():
    assert actions.from_words(actions.find("type hello"))
    assert actions.from_words(actions.find("search for cats"))
    assert actions.from_words(actions.find("search youtube for cats"))
    assert actions.from_words(actions.find("translate hello to spanish"))
    assert not actions.from_words(actions.find("open github"))
    assert not actions.from_words(actions.find("pause music"))
    assert not actions.from_words(None)


def test_no_planner_ignores_env(app, capsys):
    log = app("--act", "--no-planner", request="open a new tab", chosen={"SILENT_DIVE_BRAIN": "openrouter"})
    assert "planner" not in log.closed and "Thinking:" not in capsys.readouterr().out


def test_takes_are_saved_only_when_asked(app, monkeypatch):
    saved = []
    monkeypatch.setattr(live, "save", lambda *a: saved.append(a))
    app()
    assert saved == []


def test_a_saved_take_says_what_it_was_taken_for(app, monkeypatch, capsys):
    saved = []
    monkeypatch.setattr(live, "save", lambda *a: saved.append(a))
    app("--save-takes")
    [(take, who, _, outcome)] = saved
    assert take == TAKE and who == "p1" and outcome == {"taken_for": "tell sam hello", "outcome": "done"}
    assert "SAVING" in capsys.readouterr().out


def test_a_replay_is_never_saved(app, monkeypatch, tmp_path):
    monkeypatch.setattr(live, "save", lambda *a: pytest.fail("saved"))
    video = tmp_path / "x.mp4"
    video.write_bytes(b"x")
    app("--save-takes", "--replay", str(video))


def filmed(seconds=1.0, face=1.0):
    n = 6
    points = np.full((n, 478, 2), 0.5, np.float32)
    points[round(n * face):] = np.nan
    return [np.zeros((16, 16, 3), np.uint8)] * n, list(np.linspace(0, seconds, n)), list(points)


def test_a_saved_take_waits_where_nothing_trains_on_it(tmp_path, capsys):
    outcome = {"taken_for": "go back", "outcome": "done"}
    live.save(filmed(), "p1", "s1", outcome, tmp_path)
    assert list_clips(tmp_path) == []
    [clip] = list_clips(tmp_path / UNREVIEWED)
    assert clip.meta["taken_for"] == "go back" and clip.meta["phrase"] == ""
    live.save(filmed(seconds=0.3), "p1", "s1", outcome, tmp_path)  # a tap
    live.save(filmed(face=0.3), "p1", "s1", outcome, tmp_path)  # tuning could not read it
    assert len(list_clips(tmp_path / UNREVIEWED)) == 1
    (tmp_path / "file").write_text("")
    live.save(filmed(), "p1", "s1", outcome, tmp_path / "file")  # as a full disk: said, not raised
    assert "Take not saved" in capsys.readouterr().out


def test_review_files_a_take_under_what_was_really_mouthed(tmp_path, monkeypatch, capsys):
    for request in ("go back", "close tab", "play music", None):
        live.save(filmed(), "p1", "s1", {"taken_for": request, "outcome": "done"}, tmp_path)
    ids = {c.meta["taken_for"]: c.id for c in list_clips(tmp_path / UNREVIEWED)}
    played = []
    monkeypatch.setattr(browse, "play", lambda clip: played.append(clip.meta["taken_for"]))
    answers = {"go back": [""], "close tab": ["r", "call 911", "Close five tabs."], "play music": ["d"], None: ["", "s"]}
    monkeypatch.setattr("builtins.input", lambda _: answers[played[-1]].pop(0))
    browse.main(["review", "p1"], tmp_path)
    kept = {c.id: c.meta["phrase"] for c in list_clips(tmp_path, participant="p1")}
    assert kept == {ids["go back"]: "go back", ids["close tab"]: "close five tabs"}
    assert [c.id for c in list_clips(tmp_path / UNREVIEWED)] == [ids[None]]  # skipped: asked again next time
    assert played.count("close tab") == 3
    queue = record.build_queue("command")
    assert record.pending(queue, list_clips(tmp_path), "s2") == queue  # the recorder can still resume


def test_a_tap_asks_for_a_typed_request():
    held, heard = iter([True, True, True]), []

    def film():
        if len(heard) == 2:
            raise KeyboardInterrupt
        return TAKE if heard else None

    with pytest.raises(KeyboardInterrupt):
        live.run(film, lambda take: heard.append("lips"), lambda: next(held), NS(open=lambda: None), lambda: heard.append("typed"))
    assert heard == ["typed", "typed"]  # also when it got a few frames


def test_speed_and_own_instructions(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(live.recipe, "SETTLE", 1)
    monkeypatch.setattr(live.recipe, "_manners", "old")
    panel, words = NS(), tmp_path / "instructions.txt"
    live.set_up(panel, "", words)
    assert (live.recipe.SETTLE, panel.slowly, live.recipe._manners) == (0.35, 0, "")
    words.write_text("Use Apple Mail for email.\n")
    live.set_up(panel, "Deliberate", words)
    assert panel.slowly > 0 and live.recipe._manners == "Use Apple Mail for email."
    assert "Apple Mail" not in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="deliberate, balanced, fast"):
        live.set_up(panel, "warp", words)


def test_names_on_the_screen_go_to_the_ai_and_a_wipe_needs_none(monkeypatch):
    monkeypatch.setattr(live, "mouth", lambda *_: "crops")
    monkeypatch.setattr(live, "closest", lambda *a, **k: (["go back"], False))
    texts, seen = ["open to modify"], []
    monkeypatch.setattr(live, "readings", lambda *_: texts)
    decide = live.decider(None, None, lambda system, user: seen.append(user) or '["open spotify"]', names=lambda: ["Spotify", "Mail"])
    take = (np.zeros(2), [0.0, 1.0], None)
    assert decide(take, lambda *_: None) == "open spotify" and '"on_screen": ["spotify"]' in seen[0]
    texts[:] = ["remove it"]
    monkeypatch.setattr(live.recipe, "wipes", lambda words: words == "remove it")
    assert decide(take, lambda *_: None) == "clear the drawing" and len(seen) == 1


def test_every_example_in_the_box_is_a_command_that_needs_no_ai():
    named = {say for pair in [*live.EXAMPLES.values(), live.ANYWHERE] for say in pair} | {live.FIRST}
    named |= set(re.findall("“([^”…]+)”", actions.CAN_SAY))
    assert len(named) > 6 and [say for say in named if not actions.find(say)] == []
    assert live.FIRST in actions.vocabulary()  # so the lips can pick it
    assert "close this tab" in live.such_as("Safari: Apple") and "open notes" in live.such_as("")


@pytest.mark.parametrize("ended, back", [(("failed", "no"), "tell sam hello"), (("cancelled", ""), "tell sam hello"), (("done", "sent"), "")])
def test_a_tap_after_a_request_that_went_wrong_brings_its_words_back(app, monkeypatch, ended, back):
    asked = []
    monkeypatch.setattr(live, "doer", lambda *_: lambda request, think: ended)

    def run(film, one, held, eyes, typed):
        one(TAKE)
        typed()

    monkeypatch.setattr(live, "run", run)
    fake = sys.modules["silent_dive.panel"].Panel

    def with_compose():
        made = fake()
        enter = type(made).__enter__

        class Typing(type(made)):
            def __enter__(self):
                panel = enter(self)
                panel.compose = lambda title, words, cancelled: asked.append(words) or ""
                return panel

        made.__class__ = Typing
        return made

    monkeypatch.setattr(sys.modules["silent_dive.panel"], "Panel", with_compose)
    app()
    assert asked == [back]


def test_thought_bubble_lip_reading_replies_and_non_cancel(monkeypatch):
    from contextlib import contextmanager
    from silent_dive.panel import Panel

    # interpret_reply handles yes/no confirmations and open compose questions
    assert live.interpret_reply("ask", "Send it?", ["yes please"], live.NoPlanner.chat) == "yes"
    assert live.interpret_reply("ask", "Send it?", ["no cancel"], live.NoPlanner.chat) == "no"
    assert live.interpret_reply("ask", "Send it?", ["hmm"], lambda s, u: "yes") == "yes"
    assert live.interpret_reply("compose", "What time?", ["thursday at four"], live.NoPlanner.chat) == "typed thursday at four"
    assert live.interpret_reply("compose", "What time?", ["thurs day four pm"], lambda s, u: '"Thursday at 4 PM"') == "typed Thursday at 4 PM"

    # Panel.compose + Panel.ask with on_prompt & mouth_reply: pressing right Option answers instead of cancelling
    key = NS(presses=0, down=False)
    answering = [False]
    ref = [0]
    cancelled = lambda: (not answering[0] and key.presses != ref[0])  # noqa: E731

    @contextmanager
    def in_prompt():
        answering[0] = True
        try:
            yield
        finally:
            ref[0] = key.presses
            answering[0] = False

    monkeypatch.setattr(live, "mouth", lambda *_: "crops")
    monkeypatch.setattr(live, "TAP_SECONDS", 0.0)
    monkeypatch.setattr(live, "readings", lambda *_: ["Thursday at 4pm"])

    shown = []
    p = Panel([sys.executable, "-c", "import sys\nfor _ in sys.stdin:\n    pass\n"])
    try:
        p.on_prompt = in_prompt
        orig_show = p.show
        p.show = lambda state, title="", text="", note="": shown.append((state, title)) or orig_show(state, title, text, note)

        def fake_film(show_fn):
            key.presses += 1  # user pressed right Option while bubble is open!
            assert not cancelled(), "pressing right Option inside a question bubble must not cancel the task"
            show_fn("go")
            key.down = False
            return (np.zeros((2, 4, 4, 3), dtype=np.uint8), [0.0, 0.5], None)

        p.mouth_reply = live.mouth_answerer(lambda: key.down, fake_film, None, None, live.NoPlanner.chat, p)
        key.down = True
        ans = p.compose("What day and time next week?", cancelled=cancelled, note="No secrets")
        assert ans == "Thursday at 4pm" and not cancelled(), (ans, cancelled())
        assert ("bubble_status", "Reading your lips…") in shown

        # Mouthing "yes" on an ask confirmation bubble also answers without cancelling
        monkeypatch.setattr(live, "readings", lambda *_: ["yes go ahead"])
        key.down = True
        assert p.ask("Send this email?", cancelled=cancelled) is True and not cancelled()
    finally:
        p.close()
