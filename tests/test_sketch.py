import json
from pathlib import Path

import pytest

from silent_dive import recipe
from silent_dive.panel import Gone
from silent_dive.sketch import lines, parse
from test_recipe import APPS, LOOK, NEW, Panel, drawn, item, reply, screen, work  # noqa: F401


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


class Site(Board):
    """A drawing site: what was done to it shows in the picture."""

    def shot(self, app, cancelled=None):
        return drawn(*((100 + 90 * n, 300, "line") for n in range(len(self.log))))

    def stroke(self, app, points, cancelled=None):
        self.log.append(("stroke", points))


CHROME = {**screen(item(8, "radio", "Hand (panning tool)"), title="Board"), "url": "https://draw.example/"}


@pytest.mark.parametrize("request_, front, yes", [  # the first five from Jack's session of 2026-12-22, 22:10
    ("draw a plane using the websites toosl", "", True),
    ("Using the websites pen draw a boat", "", True),
    ("Using your mouse movement draw a boat with the websites pen", "", True),
    ("draw a boat on the website", "", True),
    ("copy the drawing on my screen onto the website using the website's tools", "", True),
    ("draw a boat", "https://excalidraw.com/", True),
    ("draw a boat on my screen", "https://excalidraw.com/", False),
    ("draw a boat", "", False),
    ("circle the login button on this website", "", False),  # a mark on what they see
    ("draw an arrow to the login button on this website", "", False),
    ("buy a new pen", "", False),
    ("draw a mouse on my screen", "", False),
    ("draw a circle around the pen tool", "", False),
    ("open the drawing tools", "", False),
])
def test_when_the_apps_own_pen_is_meant(monkeypatch, request_, front, yes):
    monkeypatch.setattr(recipe, "_pen_in", ("", ""))
    assert recipe._by_pen(request_, "Google Chrome", {"url": front, "title": ""}) == yes


@pytest.mark.parametrize("request_, yes", [("try panning using this website's tools", True), ("pan left a bit", True),
                                           ("find a pan for pancakes", False), ("open the japan page", False)])
def test_panning_takes_a_picture_at_once(request_, yes):
    assert recipe._needs_eyes(request_, "Google Chrome", CHROME) == yes


def test_shapes_become_lines_of_a_pen():
    assert lines(parse("box black 100 200 300 400")) == [[100, 200, 400, 200, 400, 600, 100, 600, 100, 200]]
    assert lines(parse("shape black 20 20 30 20 30 30")) == [[20, 20, 30, 20, 30, 30, 20, 20]]
    [ring] = lines(parse("ring black 400 400 200 100"))
    assert ring[:2] == ring[-2:] == [600, 450] and min(ring[::2]) == 400 and max(ring[1::2]) == 500
    [curve] = lines(parse("path black 20 20 100 100 200 20 300 100"))
    assert curve[:2] == [20, 20] and curve[-2:] == [300, 100] and len(curve) == 18
    assert len(lines(parse("arrow black 0 0 100 0"))) == 2 and lines(parse("text black 1 1 20 hi")) == []
    assert lines(parse("line black -100 0 1200 1000")) == [[10, 10, 990, 990]]  # the edge would resize the window
    long = lines(parse("path black " + " ".join(f"{20 + 15 * n} {100 + n % 2 * 400}" for n in range(60))))  # can be stopped in between
    assert len(long) > 5 and all(4 <= len(part) <= 50 for part in long) and all(a[-2:] == b[:2] for a, b in zip(long, long[1:]))


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setattr(recipe, "_size", lambda picture: (1000, 1000))
    monkeypatch.setattr(recipe, "_pen_in", ("", ""))
    monkeypatch.setattr(recipe, "_follow", lambda sent, now, step: step if site.same else None)
    site.same = True
    return Site(CHROME)


PEN = ("press p", "draw line black 20 30 40 50", "draw box black 60 60 20 20", "draw text black 20 20 20 boat", "draw ring black 90 90 20 20")


def test_it_draws_with_the_pen_of_the_site_in_one_go(work, site, monkeypatch):  # noqa: F811
    checks = []
    monkeypatch.setattr(recipe, "_follow", lambda sent, now, step: checks.append(step) or step)
    got, log, asked, prompts, _ = work(reply("Notes", *PEN, last=True), request="draw a boat on the website", panel=site, state=CHROME)
    assert got.status == "done" and len(prompts) == 1 and work.pictures[0] and asked == []
    assert log[0][0] == "act" and [step[0] for step in log[1:]] == ["stroke"] * 3 and log[1] == ("stroke", [20, 30, 40, 50])
    assert site.drawings == [] and got.said.count("drew with its pen") == 1
    assert len(checks) == 1  # its own lines are no reason to stop


def test_it_does_not_draw_when_the_page_changed_first(work, site, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recipe, "_follow", lambda *_: None)
    _, log, _, prompts, _ = work(reply("Notes", *PEN, last=True), reply("Notes", "say Could not draw here"), request="draw a boat on the website",
                                 panel=site, state=CHROME)
    assert [step[0] for step in log] == ["act"] and "the screen changed" in prompts[1]


def test_what_is_drawn_over_the_screen_can_be_copied(work, site):  # noqa: F811
    recipe._sketch = ((None, False), [parse("line red 100 200 300 400")])
    site.up = True
    _, _, _, prompts, _ = work(reply("Notes", *PEN, last=True), request="copy the drawing onto the website using the website's tools", panel=site, state=CHROME)
    assert "line 100 200 300 400" in prompts[0] and "its own pen" in prompts[0]


def test_going_on_with_the_drawing_stays_with_the_pen(work, site):  # noqa: F811
    work(reply("Notes", *PEN, last=True), request="draw a boat on the website", panel=site, state=CHROME)
    for more in ("continue drawing the boat", "add a sail to the boat", "add even more detail"):
        assert recipe._by_pen(more, "Notes", CHROME)
        assert not recipe._by_pen(more, "Mail", CHROME) and not recipe._by_pen(more, "Notes", {**CHROME, "url": "https://mail.example/"})


def test_a_line_that_would_start_on_a_button_is_not_drawn(work, site):  # noqa: F811
    site.under = lambda app, x, y, cancelled=None: {"role": "button", "name": "Send"} if x == 60 else {}
    _, log, _, prompts, _ = work(reply("Notes", *PEN, last=True), reply("Notes", "say Could not draw here"), request="draw a boat on the website",
                                 panel=site, state=CHROME)
    assert [step[0] for step in log] == ["act", "stroke"] and "starts on a button" in prompts[1]


def test_drawing_something_and_sending_it_asks(work, site):  # noqa: F811
    *_, log, asked, _, _ = work(reply("Notes", *PEN, last=True), request="draw a heart with the website's pen and send it", panel=site, state=CHROME, yes=False)
    assert asked and log == []


def test_words_alone_are_not_called_a_drawing(work, site):  # noqa: F811
    words = reply("Notes", "press p", "draw text black 1 1 20 boat", last=True)
    got, log, _, prompts, _ = work(words, words, words, request="draw a boat on the website", panel=site, state=CHROME)
    assert got.status == "failed" and log == [] and "nothing is drawn" in prompts[1]


def test_a_tool_and_its_drag_go_in_one_reply(work, site):  # noqa: F811
    _, log, _, prompts, _ = work(reply("Notes", "click 8", "drag 100 100 300 300", last=True), request="try panning using the website's tools",
                                 panel=site, state=CHROME)
    assert [step[0] for step in log] == ["click", "drag"] and len(prompts) == 1


@pytest.mark.parametrize("request_, status", [("Using the websites pen draw a boat", "failed"), ("read me the last message", "done")])
def test_i_cannot_is_a_failure_only_when_it_is_about_the_drawing(work, site, request_, status):  # noqa: F811
    said = reply("Notes", "say I can't come tonight, sorry")
    got, *_ = work(said, said, request=request_, panel=site, state=CHROME)
    assert got.status == status


def test_a_line_may_start_where_a_welcome_text_was(work):  # noqa: F811
    welcome, empty, dialog = (recipe._grey(p) for p in (drawn((500, 300, "Welcome")), drawn(), drawn((500, 300, "Delete all?"))))
    line = ("stroke", "500.0 500.0 600.0 600.0")
    assert recipe._follow(welcome, empty, line) == line and recipe._follow(welcome, dialog, line) is None
    assert recipe._follow(welcome, empty, ("drag", "500 500 600 600")) is None  # that was about the thing itself
