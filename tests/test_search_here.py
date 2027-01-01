"""A search that names no place is meant for the site or app in front."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from silent_dive import actions, live, memory, recipe, sessions

AMAZON = "https://www.amazon.com/s?k=lamp"


def page(url="https://www.youtube.com/", *items, app="Google Chrome", menus=(("Edit > Find", "cmd+f"),)):
    bar = {"n": 1, "role": "field", "name": "Address and search bar", "value": url, "on": False, "focused": False}
    rows = [{"n": n, "role": role, "name": name, "value": "", "on": False, "focused": False, "page": app == "Google Chrome"}
            for n, (role, name) in enumerate(items, 2)]
    return {"app": app, "title": "t", "url": url, "menus": [list(m) for m in menus], "items": [bar, *rows]}


FIELD = ("field", "Search")


@pytest.mark.parametrize("request_, state, here", [
    ("search for x", page("https://www.youtube.com/", FIELD), True),
    ("search up x", page("https://www.youtube.com/", FIELD), True),
    ("search for x", page("https://www.youtube.com/"), True),  # its field is not listed, but we know its search
    ("search for x", page("https://shop.example/", FIELD), True),
    ("search for x", page("https://shop.example/", ("button", "Search")), True),
    ("search for x", page("https://mail.google.com/mail", ("field", "Search mail")), True),
    ("search for x", page("https://www.google.com/maps", ("field", "Search Google Maps")), True),
    ("search for x", page("https://www.google.com/search?q=y", FIELD), False),
    ("search for x", page("https://www.google.co.uk/", FIELD), False),
    ("search for x", page(""), False),
    ("search for x", page("chrome://newtab/", FIELD), False),
    ("search for x", page("https://blog.example/post", ("link", "Research notes")), False),
    ("search for x", page("https://notyoutube.com/"), False),
    ("google x", page("https://www.youtube.com/", FIELD), False),
    ("search the web for x", page("https://www.youtube.com/", FIELD), False),
    ("look up x", page("https://www.youtube.com/", FIELD), False),
    ("search up x", page("", app="Spotify", menus=(("Edit > Search", "cmd+k"),)), True),
    ("search up x", page("", app="Notes"), False),  # Find looks in the text; that is not "search up"
    ("search for x", page("", app="Notes"), True),
    ("search for x", page("", FIELD, app="Podcasts", menus=()), True),
    ("search for x", page("", app="Calculator", menus=()), False),
])
def test_where_a_search_belongs(request_, state, here):
    if state["app"] != "Google Chrome":
        state["items"] = state["items"][1:]
    assert recipe.fits(actions.find(request_), request_, state) is not here


def test_another_site_that_is_named_wins():
    state = page("https://www.youtube.com/", FIELD)
    for say in ("search reddit for x", "search for x on reddit"):
        assert recipe.fits(actions.find(say), say, state) and recipe.direct(say, Path("/A/Google Chrome.app"), state) is None


@pytest.mark.parametrize("request_, items, steps", [
    ("search for john mayer", [FIELD], (("set", "2 john mayer"), ("press", "return"))),
    ("Search up John Mayer.", [FIELD], (("set", "2 John Mayer"), ("press", "return"))),
    ("search john mayer", [FIELD], (("set", "2 john mayer"), ("press", "return"))),
    ("search for john mayer", [FIELD, ("field", "Search this playlist")], None),
    ("search for john mayer", [("button", "Search")], None),
    ("search for cats and play the first one", [FIELD], None),
    ("search my mail for invoices", [FIELD], None),
    ("search for invoices in my mail", [FIELD], None),
    ("search for x on notes", [FIELD], None),
    ("search this page", [FIELD], None),
    ("search notes for x", [FIELD], None),
    ("search google for x", [FIELD], None),
])
def test_one_search_field_needs_no_model(monkeypatch, request_, items, steps):
    monkeypatch.setattr(recipe, "installed", lambda: {"notes": Path("/A/Notes.app")})
    here = Path("/A/Google Chrome.app")
    got = recipe.direct(request_, here, page("https://www.youtube.com/", *items))
    assert (got and got.steps) == steps


def test_the_planner_is_told_where(monkeypatch):
    monkeypatch.setattr(recipe, "installed", lambda: {})
    here, two = Path("/A/Google Chrome.app"), [FIELD, ("field", "Search this playlist")]
    ask = lambda say, url: recipe.question(say, here, page(url, *two))[1]  # noqa: E731
    assert "means in youtube.com" in ask("search for cats", "https://www.youtube.com/")
    assert "means in youtube.com" in ask("search for cats and play the first one", "https://www.youtube.com/")
    assert "means in" not in ask("search for cats", "https://www.google.com/search?q=dogs")
    assert "means in" not in ask("search the web for cats", "https://www.youtube.com/")
    assert "means in" not in ask("close this tab", "https://www.youtube.com/")


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.setattr(recipe, "SETTLE", 0)
    with sessions.practice():
        yield


def run(says, *replies, url=AMAZON):
    """What a session on the practice Mac did, and what the model was asked."""
    asked, replies = [], iter(replies)

    def chat(system, user, *_, **__):
        asked.append(user)
        return next(replies)

    turns = [{"say": say, "check": []} for say in says]
    out = sessions.run_session({"id": "x", "start": {"front": "Google Chrome", "chrome": {"tabs": [{"url": url}]}}, "turns": turns},
                               chat, lambda now: memory.Memory(":memory:", now=now))
    return out, asked, sessions.LOCAL.world


def urls(world):
    return [tab["url"] for tab in world.data["chrome"]["tabs"]]


def test_a_search_on_a_site_stays_there_in_the_same_tab(mac):
    out, asked, world = run(["search for red shoes"])
    assert out[0]["status"] == "done" and asked == [] and out[0]["asked"] == 0
    assert urls(world) == ["https://www.amazon.com/s?k=red+shoes"]


def test_open_a_site_and_then_search(mac):
    out, asked, world = run(["open amazon", "search for red shoes", "search for a tent"], url="https://www.google.com/search?q=x")
    assert [t["status"] for t in out] == ["done"] * 3 and asked == []
    assert urls(world)[-1] == "https://www.amazon.com/s?k=a+tent" and len(urls(world)) == 2


def test_on_google_it_still_searches_the_web(mac):
    out, asked, world = run(["search for red shoes"], url="https://www.google.com/search?q=x")
    assert asked == [] and urls(world)[-1] == "https://www.google.com/search?q=red+shoes"


def test_a_search_remembered_from_google_is_not_replayed_on_a_site(mac):
    google = json.dumps({"app": "Google Chrome", "steps": ["open https://www.google.com/search?q=tents"]})
    out, asked, world = run(["search tents", "open amazon", "search tents"], google, url="https://www.google.com/search?q=x")
    assert len(asked) == 1 and urls(world)[-1] == "https://www.amazon.com/s?k=tents"


def test_without_a_planner_a_known_site_is_searched(monkeypatch):
    monkeypatch.setattr(recipe, "installed", lambda: {})
    did, asks = [], []
    monkeypatch.setattr(actions, "open_it", did.append)
    for url in ("https://www.youtube.com/", "https://www.google.com/"):
        chrome = Path("/A/Google Chrome.app")
        panel = NS(front=lambda: chrome, read=lambda *_, url=url, **k: page(url, FIELD), press=None,
                   ask=lambda title, *_, **k: asks.append(title) or True)
        with ThreadPoolExecutor(1) as pool:
            live.doer(panel, live.NoPlanner.chat, True, lambda: False, pool, memory.Memory(":memory:"), False)("search for lo-fi", lambda _: None)
    assert did == ["https://www.youtube.com/results?search_query=lo-fi", "https://www.google.com/search?q=lo-fi"]
    assert asks[0] == "Search youtube for lo-fi?"


def test_without_a_planner_a_site_that_is_named_wins(monkeypatch):
    did = []
    monkeypatch.setattr(actions, "open_it", did.append)
    panel = NS(front=lambda: Path("/A/Google Chrome.app"), read=lambda *_, **k: page("https://www.reddit.com/", FIELD), press=None,
               ask=lambda *_, **k: True)
    with ThreadPoolExecutor(1) as pool:
        live.doer(panel, live.NoPlanner.chat, True, lambda: False, pool, memory.Memory(":memory:"), False)("search youtube for cats", lambda _: None)
    assert did == ["https://www.youtube.com/results?search_query=cats"]
