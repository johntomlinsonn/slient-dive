import json
from pathlib import Path

import pytest

from silent_dive import recipe
from silent_dive.panel import Gone
from silent_dive.sketch import parse
from test_recipe import APPS, LOOK, NEW, Panel, item, reply, screen, work  # noqa: F401


class Board(Panel):
    def __init__(self, *screens):
        super().__init__(*(screens or (screen(item(1, "button", "Share")),)))
        self.up, self.drawings, self.gone = False, [], 0

    def draw(self, shapes, over=None, into=None, cancelled=None):
        if self.gone:
            self.gone -= 1
            raise Gone("moved")
        self.up = not into
        self.drawings.append((len(shapes), over and over.stem, into and into.stem))

    def drawn(self):
        return self.up

    def wipe(self):
        self.up = False
        self.log.append("wipe")


@pytest.fixture(autouse=True)
def fresh():
    recipe._sketch = (None, [])
    recipe._look_first.clear()
    yield
    recipe._sketch = (None, [])


def test_shapes_are_read():
    assert parse("rect brown 300 500 400 300") == {"kind": "rect", "color": 0x9C6B4A, "at": [300, 500, 400, 300], "text": ""}
    assert parse("note #ffffff 10 20 Buy milk")["text"] == "Buy milk"
    assert parse("arrow red 0 0 400 100", (800, 200))["at"] == [0, 0, 500, 500]  # pixels of a picture


@pytest.mark.parametrize("bad", ["", "rect", "rect red 1 2 3", "rect red 1 2 3 4 5", "blob red 1 2 3 4", "rect mauve 1 2 3 4", "shape red 1 2 3 4",
                                 "path red 1 2 3", "note red 1 2", "line red nan 1 2 3", "rect red 1 2 99999 4", "text red 1 2 x y"])
def test_what_is_no_shape_is_refused(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_it_draws_on_the_screen_adds_to_it_and_clears_it(work):  # noqa: F811
    board = Board()
    got, log, asked, *_ = work(reply("Notes", "draw rect red 0 0 10 10", "draw oval blue 0 0 10 10"), request="draw a house on my screen", panel=board)
    assert got.status == "done" and board.drawings == [(2, None, None)] and log == [] and asked == []
    _, _, _, prompts, _ = work(reply("Notes", "draw line red 0 0 10 10"), request="add a line", panel=board)
    assert board.drawings[-1][0] == 3 and "On it now" in prompts[0]
    got, log, _, prompts, _ = work(request="clear the drawing", panel=board)
    assert got.status == "done" and log == ["wipe"] and prompts == [] and not board.up


def test_a_drawing_the_user_closed_is_not_brought_back(work):  # noqa: F811
    board = Board()
    work(reply("Notes", "draw rect red 0 0 10 10"), request="draw a box on my screen", panel=board)
    board.up = False
    work(reply("Notes", "draw oval red 0 0 10 10"), request="draw a ball on my screen", panel=board)
    assert board.drawings[-1][0] == 1


def test_in_an_app_for_drawing_it_is_put_into_the_app(work):  # noqa: F811
    board = Board()
    work(reply("Notes", "draw rect red 0 0 10 10"), request="draw a house", panel=board)
    assert board.drawings == [(1, None, "Notes")]


def test_marks_on_what_is_there_need_a_picture_and_look_again_when_the_window_moved(work, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recipe, "_size", lambda picture: (800, 600))
    board = Board()
    board.gone = 1
    arrow = reply("Notes", "draw arrow red 0 0 80 60")
    got, *_ = work(arrow, arrow, request="point an arrow at the share button", panel=board)
    assert got.status == "done" and board.drawings == [(1, "Notes", None)] and all(work.pictures) and len(work.pictures) == 2


def test_a_second_version_in_an_app_says_that_the_first_is_still_there(work):  # noqa: F811
    board = Board()
    work(reply("Notes", "draw rect red 0 0 10 10"), request="draw a house", panel=board)
    got, *_ = work(reply("Notes", "draw oval red 0 0 10 10"), request="add a sun to the drawing", panel=board)
    assert board.drawings[-1] == (2, None, "Notes") and "still there" in got.said


def test_what_is_drawn_over_an_app_is_told_in_the_pixels_of_the_new_picture():
    recipe._sketch = ((APPS["notes"], False), [parse("box red 100 100 200 200")])
    assert "box #e5484d 80 60 160 120" in recipe._sketch_hint("make it bigger", "Notes", (800, 600))
    recipe._sketch = ((APPS["notes"], True), recipe._sketch[1])
    assert recipe._sketch_hint("open my mail", "Safari", None) == ""


def test_remove_it_means_the_drawing_only_while_there_is_one(work):  # noqa: F811
    assert not recipe.wipes("remove it")
    board = Board()
    work(reply("Notes", "draw rect red 0 0 10 10"), request="draw a box on my screen", panel=board)
    assert recipe.wipes("remove it") and recipe.wipes("remove the circle") and not recipe.wipes("remove the line about taxes")
    got, log, _, prompts, _ = work(request="remove it", panel=board)
    assert got.status == "done" and log == ["wipe"] and prompts == []


def test_the_steps_before_a_drawing_are_not_remembered_as_the_whole_request(work, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recipe, "_size", lambda picture: (800, 600))
    recipe._look_first.add("notes")
    *_, end = work(reply("Notes", "press cmd+n", again=True), reply("Notes", "draw rect red 0 0 10 10"), request="draw a house", panel=Board())
    assert end.status == "done" and not getattr(end, "steps", None)
