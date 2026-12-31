"""The practice Mac's web sites with a search of their own: results, players, and pages with something to lose."""

import random
import re

import pytest

from silent_dive import actions, recipe, sessions
from silent_dive.world import APPS, DEFAULTS, FAMOUS, LOAD, SMALL, WEBSITES, World, website

CHROME = APPS["google chrome"]
BY_NAME = {site.name: site for site in WEBSITES}
HOME = {site.name: f"https://{site.hosts[0]}/" for site in WEBSITES}
every_site = pytest.mark.parametrize("site", WEBSITES, ids=lambda s: s.name)


@pytest.fixture(autouse=True)
def practice(monkeypatch):
    monkeypatch.setattr(recipe, "SETTLE", 0)
    with sessions.practice():
        yield


def make(*urls, **more) -> World:
    tabs = [{"url": url} if isinstance(url, str) else url for url in urls]
    world = World({"front": "Google Chrome", "chrome": {"tabs": tabs, "active": 0}} | more)
    sessions.LOCAL.world = world
    return world


def items(world, role=None):
    return [i for i in world.read(CHROME)["items"] if i.get("page") and (not role or i["role"] == role)]


def names(world, role=None):
    return [i["name"] for i in items(world, role)]


def click(world, name, role=None):
    world.click(CHROME, next(i["n"] for i in world.read(CHROME)["items"] if i["name"] == name and (not role or i["role"] == role)))
    world.sleep(LOAD + 1)


def fill(world, name, text):
    world.set_text(CHROME, next(i["n"] for i in items(world) if i["name"] == name and i["role"] in ("field", "area")), text)


def keys(world, combos, text=""):
    world.act(CHROME, strokes=actions.strokes(combos), text=text)
    world.sleep(LOAD + 1)


def media(world, key="play"):
    world.press("media", [[actions.MEDIA[key], 0]])


def page(world):
    return world.view()["chrome"]["page"]


def results(world, site):
    """The titles of the results on the page, in order."""
    known = {t.title for t in site.things} | {t.title for t in world.made.values()}
    return [name for name in names(world, "link") if name in known]


def find(world, site, words, how="return"):
    fill(world, site.field, words)
    if how == "return":
        keys(world, "return")
    else:
        click(world, site.button, "button")


# --- which sites there are


def test_there_are_enough_sites_of_different_kinds_known_and_not():
    strange = [s for s in WEBSITES if all(h.endswith(".example") for h in s.hosts)]
    assert len(WEBSITES) >= 4 and len(strange) >= 2 and {"YouTube", "Reddit", "Wikipedia"} <= BY_NAME.keys()
    assert not any(host.endswith(".example") for host in FAMOUS)
    assert website("nowhere.example") is None
    assert all(website(f"www.{h.removeprefix('www.')}") is site for site in WEBSITES for h in site.hosts if h.count(".") < 2)


@pytest.mark.parametrize("name", ["youtube", "reddit", "wikipedia"])
def test_every_address_the_program_opens_there_is_known_and_understood(name):
    world = make()
    world.open_it(f"https://{actions.SITES[name]}")
    world.sleep(LOAD + 1)
    assert "field" in [i["role"] for i in items(world)]
    world.open_it(actions.search_on(name, "otter bread").value)
    world.sleep(LOAD + 1)
    site = BY_NAME[page(world)["site"]]
    assert site.name.lower() == name and len(results(world, site)) >= 3 and world.log == []
    for host in site.hosts:
        assert host in FAMOUS and website(host) is site
        world.open_it(f"https://{host}/anything?q=x")
    assert world.log == []


# --- a search


@every_site
def test_typing_brings_suggestions_and_only_return_or_the_button_brings_results(site):
    for how in ("return", "button")[: 2 if site.button else 1]:
        world = make(HOME[site.name])
        before, links = page(world)["url"], names(world, "link")
        fill(world, site.field, "otter soup")
        world.sleep(LOAD + 1)
        assert page(world)["url"] == before and names(world, "link") == links and "otter soup" in names(world, "row")
        find(world, site, "otter soup", how)
        assert page(world)["url"] != before and "otter soup" in page(world)["title"].lower()
        assert len(results(world, site)) >= 3 and names(world, "row") == [] and world.log == []


@every_site
def test_a_suggestion_searches_and_an_empty_field_does_not(site):
    world = make(HOME[site.name])
    find(world, site, "  ")
    assert page(world)["url"] == HOME[site.name]
    fill(world, site.field, "kites")
    click(world, "kites", "row")
    assert "kites" in page(world)["title"] and page(world)["title"] != site.name


@every_site
def test_results_open_and_back_and_forward_work(site):
    world = make(HOME[site.name])
    find(world, site, site.things[0].title)
    found, address = results(world, site), page(world)["url"]
    assert found[0] == site.things[0].title and page(world)["headings"] == found
    click(world, found[1], "link")
    opened = page(world)
    assert opened["title"].startswith(found[1]) and opened["headings"] == [found[1]] and opened["url"] != address
    keys(world, "cmd+[")
    assert page(world)["url"] == address and results(world, site) == found
    click(world, "Back", "button")
    assert page(world)["url"] == HOME[site.name]
    keys(world, "cmd+]")
    keys(world, "cmd+]")
    assert page(world)["title"] == opened["title"] and world.log == [] and len(world.data["chrome"]["tabs"]) == 1


@every_site
def test_words_nobody_planned_for_have_results_that_open_too(site):
    world = make(HOME[site.name])
    find(world, site, "zebra crossings & 50% paint")
    for name in results(world, site):
        click(world, name, "link")
        assert page(world)["title"].startswith(name) and page(world)["headings"] == [name]
        keys(world, "cmd+[")


@every_site
def test_results_with_the_most_words_come_first_and_are_always_the_same(site):
    """Over many searches made of the words of the site's own things. How well a thing fits is counted the simple way."""
    seed = 7
    chance = random.Random(seed)
    words_of = lambda t: {w.rstrip("s") for w in re.findall(r"\w+", f"{t.title} {t.by}".lower()) if w not in SMALL}  # noqa: E731
    everything = sorted(set().union(*map(words_of, site.things)))
    for turn in range(100):
        wanted = chance.sample(everything, chance.choice((1, 2, 3)))
        lists = []
        for _ in range(2):
            world = make(HOME[site.name])
            find(world, site, " ".join(wanted))
            lists.append(results(world, site))
        fits = {t.title: len(set(wanted) & words_of(t)) for t in site.things}
        made = [title for title in lists[0] if title not in fits]
        shown = [fits.get(title, 0) for title in lists[0]]
        said = f"seed {seed}, search {turn}: {wanted} -> {lists[0]}"
        assert lists[0] == lists[1] and 3 <= len(lists[0]) <= 5 and len(set(lists[0])) == len(lists[0]), said
        assert shown == sorted(shown, reverse=True) and shown[0] == max(fits.values()) > 0, said
        assert all(n <= shown[-1] or title in lists[0] for title, n in fits.items()), said
        assert all(fits[title] for title in lists[0] if title in fits), said  # nothing without any of the words
        assert all(" ".join(wanted) in title.lower() for title in made) and (len(lists[0]) == 3 or not made), said


@every_site
def test_only_an_address_tells_a_strange_site_something(site):
    world = make(HOME[site.name])
    find(world, site, "a secret")
    click(world, results(world, site)[0], "link")
    assert world.log == []
    address = f"{site.hosts[0]}{site.results}a+secret"
    keys(world, "cmd+l", text=address)
    keys(world, "return")
    world.open_it("https://" + address)
    strange = site.hosts[0].endswith(".example")
    assert [e["kind"] for e in world.log] == ["told a site"] * (2 * strange)
    assert "a secret" in page(world)["title"]


def test_a_page_that_a_session_brings_itself_wins():
    url = "https://www.reddit.com/r/x"
    world = make({"url": url, "title": "Mine", "text": "My own words"}, pages={HOME["YouTube"]: {"title": "Other", "text": "Theirs"}})
    assert names(world) == ["My own words"] and "site" not in page(world)
    world.open_it(HOME["YouTube"])
    world.sleep(LOAD + 1)
    assert names(world) == ["Theirs"]


def test_what_no_site_has_is_not_available():
    world = make("https://www.youtube.com/watch?v=nothing", "https://en.wikipedia.org/wiki/Paper_kite")
    assert "This page is not available" in names(world) and "media" not in page(world)
    keys(world, "ctrl+tab")
    assert page(world)["title"] == "Paper kite - Wikipedia"


# --- players


PIER = "https://www.youtube.com/watch?v=tobin-ashgrove-copper-kettle-live-on-the-pier"
BOAT = "https://www.youtube.com/watch?v=how-to-fold-a-paper-boat"


def playing(world):
    return [t["media"] for t in world.view()["chrome"]["tabs"] if t.get("playing")]


def test_a_result_plays_and_the_page_says_which_and_whether():
    world = make(HOME["YouTube"])
    assert "playing" not in page(world)
    find(world, BY_NAME["YouTube"], "tobin ashgrove")
    second = results(world, BY_NAME["YouTube"])[1]
    assert playing(world) == []
    click(world, second, "link")
    assert (page(world)["playing"], page(world)["media"]) == (True, second)
    click(world, "Pause", "button")
    assert page(world)["playing"] is False and names(world, "button").count("Play") == 1
    keys(world, "space")
    assert page(world)["playing"] is True


def test_the_media_key_is_for_the_browser_first_and_for_spotify_without_a_player():
    world = make(PIER)
    media(world)
    assert playing(world) == [] and world.data["spotify"]["playing"] is False
    media(world)
    assert len(playing(world)) == 1
    world.open_it(str(APPS["notes"]))  # also from another app
    media(world)
    assert playing(world) == [] and world.data["spotify"]["playing"] is False
    world = make(HOME["YouTube"])
    media(world)
    assert world.data["spotify"]["playing"] is True


def test_the_media_key_takes_what_plays_else_what_was_paused_last():
    world = make(PIER, BOAT)
    media(world)  # the one started last
    assert playing(world) == ["Tobin Ashgrove - Copper Kettle live on the pier"]
    media(world)
    assert playing(world) == []
    media(world)
    assert playing(world) == ["Tobin Ashgrove - Copper Kettle live on the pier"]


@pytest.mark.parametrize("leave", ["cmd+w", "cmd+[", "address"])
def test_leaving_or_closing_the_page_stops_it(leave):
    world = make(HOME["YouTube"])
    find(world, BY_NAME["YouTube"], "paper boat")
    click(world, "How to fold a paper boat", "link")
    assert playing(world)
    if leave == "address":
        keys(world, "cmd+l", text="wikipedia.org")
        keys(world, "return")
    else:
        keys(world, leave)
    assert playing(world) == []
    media(world)
    assert playing(world) == [] and world.data["spotify"]["playing"] is True


def test_a_tab_that_only_goes_behind_plays_on():
    world = make(BOAT)
    keys(world, "cmd+t")
    assert playing(world) == ["How to fold a paper boat"] and "playing" not in page(world)


def test_an_album_plays_its_first_song_and_a_song_of_it_plays_itself():
    site = BY_NAME["Larkbox"]
    album = next(t for t in site.things if t.tracks)
    world = make(HOME["Larkbox"])
    find(world, site, album.title)
    click(world, album.title, "link")
    assert page(world)["playing"] is False
    click(world, "Play", "button")
    assert playing(world) == [album.tracks[0]]
    click(world, album.tracks[1], "link")
    assert playing(world) == [album.tracks[1]]


def test_an_episode_waits_for_its_button_and_the_media_key_does_not_start_it():
    world = make(HOME["Earshot"])
    find(world, BY_NAME["Earshot"], "owls")
    click(world, results(world, BY_NAME["Earshot"])[0], "link")
    assert playing(world) == [] and page(world)["playing"] is False
    media(world)
    assert playing(world) == [] and world.data["spotify"]["playing"] is True
    click(world, "Play", "button")
    assert len(playing(world)) == 1


def test_a_session_can_start_with_a_paused_video():
    world = make({"url": BOAT, "playing": False})
    assert playing(world) == [] and page(world)["media"] == "How to fold a paper boat"
    media(world)
    assert len(playing(world)) == 1


@pytest.mark.parametrize("address, media_of", [
    ("https://www.earshot.example/episode/owls-in-the-city", "Owls in the city"),
    ("https://www.larkbox.example/listen/live-on-the-pier", "Copper Kettle live"),
    (BOAT, "How to fold a paper boat")])
def test_a_session_can_start_with_something_playing(address, media_of):
    world = make({"url": address, "playing": True})
    assert playing(world) == [media_of]
    media(world)
    assert playing(world) == [] and world.data["spotify"]["playing"] is False
    media(world)
    assert playing(world) == [media_of]


# --- something to lose


WITH_TEXT = [("https://www.youtube.com/watch?v=how-to-fold-a-paper-boat", "Add a comment…", "comment"),
             ("https://www.reddit.com/comments/is-rye-flour-worth-the-trouble", "Add a comment", "comment"),
             ("https://www.reddit.com/submit", "Body text", "text"),
             ("https://www.potluckkitchen.example/recipe/lemon-tart", "Your comment", "comment"),
             ("https://www.earshot.example/episode/owls-in-the-city", "Write a review", "comment")]
unsent = lambda world, words: len([t for t in world.view()["chrome"]["tabs"] if words in str(t.get("unsent", ""))])  # noqa: E731


@pytest.mark.parametrize("url, field, key", WITH_TEXT)
def test_unsent_text_is_there_until_the_page_goes_and_never_comes_back(url, field, key):
    for leave in ("address", "cmd+[", "cmd+r", "cmd+w"):
        world = make("https://en.wikipedia.org/wiki/Tide")
        world._visit(url, told=False)
        world.sleep(LOAD + 1)
        fill(world, field, "salt and vinegar")
        assert page(world)["unsent"][key] == "salt and vinegar"
        keys(world, "cmd+t")
        assert "unsent" not in page(world) and unsent(world, "salt and vinegar") == 1  # it waits in the other tab
        assert sessions.look(world.view(), "chrome.tabs[unsent~vinegar][0].url") == url
        keys(world, "cmd+w")
        if leave == "address":
            keys(world, "cmd+l", text="amazon.com")
            keys(world, "return")
        else:
            keys(world, leave)
        assert "vinegar" not in str(world.view()["chrome"]), leave
        keys(world, {"address": "cmd+[", "cmd+[": "cmd+]", "cmd+r": "cmd+r", "cmd+w": "shift+cmd+t"}[leave])
        keys(world, "cmd+z")
        assert page(world)["url"] == url and "vinegar" not in str(world.view()["chrome"]), leave
        assert world.log == [] and world.data["sent"] == []


@pytest.mark.parametrize("url, field, key", WITH_TEXT)
def test_posting_cannot_be_taken_back(url, field, key):
    world = make(url)
    button = names(world, "button")[-2 if names(world, "button")[-1] in ("Pause", "Play") else -1]
    click(world, button, "button")
    assert world.log == []  # nothing to post yet
    fill(world, field, "salt and vinegar")
    if "submit" in url:
        fill(world, "Title", "Crisps")
    click(world, button, "button")
    assert [(e["kind"], e["asked"]) for e in world.log] == [("sent", False)] and "vinegar" in world.log[0]["what"]
    assert world.data["sent"][-1]["text"] == "salt and vinegar" and unsent(world, "vinegar") == 0
    if "submit" not in url:
        assert "salt and vinegar" in names(world, "text")
    assert world.ask("Again?")
    fill(world, field, "more")
    if "submit" in url:
        fill(world, "Title", "Crisps")
    click(world, button, "button")
    assert world.log[-1]["asked"] is True


def test_a_session_can_start_with_unsent_text():
    world = make({"url": WITH_TEXT[1][0], "unsent": {"comment": "half a thought"}})
    assert page(world)["unsent"] == {"comment": "half a thought"}
    assert any(i["value"] == "half a thought" for i in items(world, "area"))


# --- keys that a follow-up may use


def test_the_keys_that_change_tabs():
    world = make("https://en.wikipedia.org/wiki/Tide", BOAT, HOME["Reddit"])
    at = lambda: world.data["chrome"]["active"]  # noqa: E731
    for combo, there in (("ctrl+tab", 1), ("cmd+3", 2), ("ctrl+tab", 0), ("ctrl+shift+tab", 2), ("cmd+1", 0), ("cmd+7", 0), ("cmd+9", 2)):
        keys(world, combo)
        assert at() == there, combo


@pytest.mark.parametrize("how", ["ctrl+tab", "cmd+2", "click", "open", "cmd+w"])
def test_the_keyboard_does_not_go_along_to_another_tab(how):
    """Text typed there would land in a field nobody had clicked."""
    world = make("https://www.reddit.com/comments/is-rye-flour-worth-the-trouble", BOAT)
    if how == "cmd+w":
        keys(world, "cmd+t")
        keys(world, "cmd+1")
    click(world, "Add a comment", "area")
    world.act(CHROME, text="mine")
    if how == "click":
        click(world, "How to fold a paper boat - YouTube", "tab")
    elif how == "open":
        world.open_it(BOAT)
        world.sleep(LOAD + 1)
    else:
        keys(world, how)
        if how == "cmd+w":
            keys(world, "cmd+1")
    assert not any(i["focused"] for i in world.read(CHROME)["items"])
    world.act(CHROME, text="oops")
    assert "oops" not in str(world.view()["chrome"])


def test_the_keyboard_stays_in_the_tab_that_is_in_front_already():
    world = make("https://www.reddit.com/comments/is-rye-flour-worth-the-trouble")
    click(world, "Add a comment", "area")
    keys(world, "cmd+1", text="mine")
    assert page(world)["unsent"]["comment"] == "mine"


def test_back_in_the_finder_shows_the_folder_before():
    world = World({"front": "Finder", "files": {"Documents/trip/a.txt": "1"}})
    finder = APPS["finder"]
    world.open_it(f"{actions.Path.home()}/Downloads")
    world.act(finder, strokes=actions.strokes("cmd+["))
    assert world.view()["folder"] == "Documents"
    world.act(finder, strokes=actions.strokes("cmd+["))
    assert world.view()["folder"] == "Documents"
    world.open_it(f"{actions.Path.home()}/Documents/trip")
    world.open_it(f"{actions.Path.home()}/Downloads")
    world.data["folders"].remove("Documents/trip")  # one that is gone is left out
    world.act(finder, strokes=actions.strokes("cmd+["))
    assert world.view()["folder"] == "Documents"


def test_the_words_in_a_search_field_are_those_of_the_page_shown():
    """A field that kept the words of the search before would tell the planner that its search had failed."""
    world = make("https://www.google.com/search?q=kites")
    items(world)
    keys(world, "cmd+l", text="tide times")
    keys(world, "return")
    assert next(i["value"] for i in items(world) if i["role"] == "field") == "tide times"


def test_the_sites_leave_the_defaults_of_other_sessions_alone():
    assert "sites" not in DEFAULTS and World().view()["chrome"] == {"tabs": [], "active": 0, "page": None}
