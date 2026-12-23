import threading
from pathlib import Path

import pytest

from silent_dive import live, recipe
from silent_dive.ahead import Ahead
from silent_dive.memory import Memory

STATE = {"app": "Notes", "title": "Notes", "menus": [["File > New Note", "cmd+n"]],
         "items": [{"n": 1, "role": "button", "name": "Share", "value": "", "on": False, "focused": False}]}
HERE = Path("/A/Notes.app")


@pytest.fixture
def chat():
    asked = []

    def ask(system, user, *more, **named):
        asked.append((system, user, *more, *named))
        return f"answer {len(asked)}"

    ask.asked = asked
    return ask


def test_the_same_question_is_asked_once_and_its_answer_used_once(chat):
    ahead = Ahead(chat)
    ahead.start("s", "Write A Poem")
    assert ahead("s", "write a poem") == "answer 1" and len(chat.asked) == 1 and ahead.used == 1
    assert ahead("s", "write a poem") == "answer 2"


@pytest.mark.parametrize("args, named", [(("s", "other"), {}), (("t", "u"), {}), (("s", "u"), {"picture": b"x"}), (("s", "u", 1), {})])
def test_any_other_question_is_really_asked(chat, args, named):
    ahead = Ahead(chat)
    ahead.start("s", "u")
    ahead._asked[1].result()
    assert ahead(*args, **named) == "answer 2" and ahead.used == 0


def test_an_early_error_is_not_the_users():
    tries = []

    def ask(system, user):
        tries.append(user)
        if len(tries) == 1:
            raise RuntimeError("busy")
        return "fine"

    ahead = Ahead(ask)
    ahead.start("s", "u")
    assert ahead("s", "u") == "fine"


def test_it_does_not_wait_behind_an_older_question():
    go = threading.Event()

    def ask(system, user):
        if user == "old":
            go.wait(5)
        return user

    ahead = Ahead(ask)
    ahead.start("s", "old")
    ahead.start("s", "new")
    assert ahead("s", "new") == "new" and not go.is_set()
    go.set()


class Eyes:
    panel = None
    seen = HERE, STATE


def test_what_is_asked_early_is_what_the_planner_then_asks(chat, tmp_path):
    memory = Memory(tmp_path / "m.db")
    done = memory.begin("open my notes", "Notes")
    done.end("done", "Notes: opened", "Notes", steps=["press cmd+n"], state=STATE)
    ahead = Ahead(chat)
    live.starter(ahead, Eyes, memory)("WRITE A POEM ABOUT THE OCEAN")
    before = [tuple(r) for r in memory._db.execute("SELECT * FROM tasks")]
    assert len(before) == 1  # starting early leaves no trace
    ahead._asked[1].result()
    request = "write a poem about the ocean"
    task = memory.begin(request, "Notes")
    recipe.plan(request, HERE, STATE, ahead, "\n".join(filter(None, [*recipe._worked(memory, request, "Notes"), task.context()])))  # what counts is that nothing was asked again
    assert ahead.used == 1


@pytest.mark.parametrize("request_", ["circle the share button", "clear the drawing", "go back"])
def test_nothing_starts_early_for_a_picture_a_wipe_or_a_known_command(chat, tmp_path, request_):
    live.starter(Ahead(chat), Eyes, Memory(tmp_path / "m.db"))(request_)
    assert chat.asked == []


def test_another_kind_of_question_meanwhile_leaves_the_early_answer_alone():
    ahead = Ahead(lambda system, user: f"{system} {user}")
    ahead.start("plan", "open notes")
    assert ahead("general", "open notes") == "general open notes" and ahead.used == 0
    assert ahead("plan", "open notes") == "plan open notes" and ahead.used == 1
