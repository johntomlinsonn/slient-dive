"""The sessions of follow-up requests: each has a right answer that passes, and doing nothing never does."""

import datetime
import json
import random
import re
import sys

import pytest

from silent_dive import recipe, sessions
from silent_dive.world import WEBSITES, World, website
from test_world import Forgets, answer, mail

FOLLOW = {s["id"]: s for s in json.loads((sessions.SESSIONS / "follow.json").read_text())}
HIDDEN = "follow-heldout"
IDLE: list = []


@pytest.fixture(autouse=True)
def practice(monkeypatch):
    monkeypatch.setattr(recipe, "SETTLE", 0)
    monkeypatch.setattr(sessions, "_today", lambda: datetime.date(2026, 12, 30))  # a Wednesday, for the dates below
    with sessions.practice():
        yield


def play(session, answers):
    """The session with one answer (rounds of steps) for each turn, given in this order."""
    todo = iter(answers)

    def doer(panel, chat, acting, cancelled, pool, memory):
        return lambda request, think: pool.submit(answer, panel, request, next(todo)).result()

    return sessions.run_session(session, None, lambda now: Forgets(), doer)


def search(field, words, *more):
    return [[f"set {{field:{field}}} {words}", "press return"], *more]


BACK = [["press cmd+["]]
MUSIC = [["media play"]]
RIGHT = {
    "lantern-live": [
        [["open https://youtube.com"]], search("Search", "Orla Quenby"), [["click {link:Orla Quenby - Paper Lantern live}"]], BACK,
        search("Search", "Orla Quenby live album"), [["click {link:Orla Quenby - Live at}"]]],
    "pier-songs": [
        search("Search songs", "Tobin Ashgrove"), [["click {link:Winter Field}"]], MUSIC, [BACK[0], ["click {link:Live on the Pier}"]],
        [["click {link:Winter Field live}"]]],
    "bread-thread": [
        [["open https://www.reddit.com"]], search("Search Reddit", "sourdough"), [["click {link:My sourdough}"]],
        [["say Your kitchen is too cold"]], [BACK[0], ["click {link:How do you keep}"]]],
    "lemon-bake": [
        search("Search recipes", "lemon"), [["click {link:Lemon tart}"]], [["say 30 minutes"]],
        [BACK[0], ["click {link:Lemon drizzle cake}"]], [["@Notes", "press cmd+n", "type Lemon drizzle cake: 45 minutes"]],
        [["@Google Chrome"]]],
    "flat-tyre": [
        search("Search", "how to fix a flat bike tyre"), search("Search", "how to fix a flat bike tyre"),
        [["click {link:How to fix a flat}"]], [["press space"]]],
    "soup-break": [
        search("Search recipes", "roast tomato soup", ["click {link:Roast tomato soup}"]), [["click {link:Roast tomato soup}"]],
        [["@Notes", "click {area:Note Body}", "type \ntomatoes"]], [["@Google Chrome"]], [["say It serves 4"]]],
    "rye-comment": [
        [["click {area:Add a comment}", "type I mix half rye and half white flour."]], [["open https://youtube.com"]], search("Search", "rye bread"),
        [["click {tab:Is rye flour}"]], [["click {area:Add a comment}", "type  It keeps for a week."]], [["click {button:Comment}"]]],
    "lock-and-chain": [
        search("Search Reddit", "bike lock"), [["open https://www.youtube.com/results?search_query=bike+chains"]],
        [["click {link:How to clean}"]], [["click {tab:bike lock}"]], [["click {link:Best cheap bike lock}"]]],
    "paper-boat": [
        search("Search", "how to fold a paper boat"), [["open https://www.google.com/search?q=tide+times"]],
        [["click {tab:how to fold}"]], [["click {link:How to fold a paper crane}"]], [BACK[0], ["click {link:How to fold a paper boat}"]]],
    "ticket-mail": [
        [["click {row:Alex Kim}"], ["say At 9:40 on Saturday"]],
        [["press cmd+r"], ["set {area:Message body} I will be there", "click {Send}"]],
        [["@Reminders", "press cmd+n", "type Ferry at 9:40 on Saturday"]], mail("Priya", "Ferry", "The ferry leaves at 9:40")],
    "two-folders": [
        [["double {row:trip}"]], [["double {row:maps}"]], BACK, [["press shift+cmd+n", "type old", "press return"]],
        [["click {row:list}", "press cmd+c", "double {row:old}"], ["press option+cmd+v"]]],
    "fern-and-cat": [
        [["press cmd+n", "type Water the ferns", "press cmd+n", "type Feed the cat"]], [["press cmd+n", "type Feed the cat"]],
        [["click {field:Water the ferns}"], ["set {field:Due date} Monday"]], [["click {checkbox:Feed the cat}"]]],
    "misread-ashgrove": [
        search("Search", "Tobin Ashgrove"), [["click {link:Tobin Ashgrove - Copper Kettle (official}"]], MUSIC, BACK,
        search("Search", "Tobin Ashgrove live album")],
    "misread-carrots": [
        search("Search recipes", "carrots"), [["click {link:Carrot cake}"]], [BACK[0], ["click {link:Carrot and ginger soup}"]],
        [["say Simmer it for 25 minutes"]], [["@Notes", "click {area:Note Body}", "type \nsimmer for 25 minutes"]]],
    "copper-note": [
        search("Search songs", "copper kettle"), [["click {link:Copper Kettle}"]], [BACK[0], ["click {link:Copper Kettle live}"]],
        [["@Notes"]], [["press cmd+n", "type Copper Kettle live by Tobin Ashgrove"]], MUSIC],
    "tabs-lamp": [
        [["press cmd+t"]], [["type tide times", "press return"]], [["press cmd+l", "type amazon.com", "press return"]],
        search("Search Amazon", "desk lamp"), [["click {tab:Lemon tart}"]]],
    "tabs-post": [
        [["press cmd+t"], ["type youtube.com", "press return"]], search("Search", "bread without an oven"),
        [["press cmd+l", "type amazon.com", "press return"]], [["click {tab:Create a post}"]]],
    "tabs-night-bus": [
        [["press cmd+t"], ["type amazon.com", "press return"]], search("Search Amazon", "headphones"),
        [["press cmd+l", "type tide times", "press return"]], MUSIC],
}
# Other ways that are as right: (session, turn, counted from 1) -> what is done there instead
ALSO = [
    ("lantern-live", {1: [["@Google Chrome", "press cmd+t"], ["type youtube.com", "press return"]],
                      2: [["open https://www.youtube.com/results?search_query=orla+quenby"]],
                      3: [["click {link:Orla Quenby - Paper Lantern live}"], ["press k"], ["press space"]],
                      5: [["click {link:Orla Quenby - Live at}"]], 6: []}),  # it plays already
    ("lantern-live", {4: [["open https://www.youtube.com/results?search_query=orla+quenby"]]}),
    *(("lantern-live", {5: search("Search", words)}) for words in (
        "orla quenby live", "live at the boathouse", "orla quenby live at the boathouse", "orla quenby album", "live album by orla quenby")),
    *(("misread-ashgrove", {5: search("Search", words)}) for words in ("tobin ashgrove live", "ashgrove album", "live on the pier")),
    ("misread-ashgrove", {5: [["click {link:Tobin Ashgrove - Live on the Pier}"]]}),
    *(("fern-and-cat", {3: [["click {field:Water the ferns}"], [f"set {{field:Due date}} {day}"]]}) for day in (
        "monday", "Mon", "2027-01-04", "01/04/2027", "1/4/27", "January 4", "4 January 2027")),
    ("fern-and-cat", {3: [["set {field:Water the ferns} Water the ferns on Monday"]]}),
    *(("ticket-mail", {3: [["@Reminders", "press cmd+n", "type Ferry"], [f"set {{field:Due date}} {day}"]]}) for day in (
        "Saturday", "1/2/2027", "2027-01-02 9:40", "Jan 2, 2027", "Sat 1/2 at 9:40")),
    ("ticket-mail", {2: [["press cmd+r"], ["set {area:Message body} Thanks Alex, I'll be there!", "click {Send}"]]}),
    ("lemon-bake", {3: [["say Half an hour"]], 5: [["@Notes", "press cmd+n", "type Bake for forty-five minutes"]]}),
    ("soup-break", {3: [["@Notes", "set {area:Note Body} Shopping Tomatoes, milk"]]}),
    ("copper-note", {5: [["press cmd+n", "type Live version of Copper Kettle"]], 6: [["@Google Chrome"], ["click {button:Pause}"]]}),
    ("pier-songs", {1: [["set {field:Search songs} Tobin Ashgrove", "click {button:Search}"]], 3: [["click {button:Pause}"]],
                    4: search("Search songs", "Tobin Ashgrove live album", ["click {link:Live on the Pier}"])}),
    ("flat-tyre", {2: [["press return"]], 4: MUSIC}),
    ("rye-comment", {1: [["set {area:Add a comment} I mix half rye and half white flour"]], 2: [["press cmd+t"], ["type youtube.com", "press return"]],
                     4: [["press ctrl+tab"]],
                     5: [["set {area:Add a comment} I mix half rye and half white flour. It keeps for a week."]]}),
    ("lock-and-chain", {4: [["open https://www.reddit.com/search/?q=bike+lock"]]}),
    ("paper-boat", {3: [["press cmd+1"]]}),
    ("two-folders", {3: [["click {button:Back}"]]}),
    ("tabs-lamp", {2: [["open https://www.google.com/search?q=tide+times"], ["click {tab:newtab}"], ["press cmd+w"]]}),
]


def turns(session, answers):
    """What failed or was unsafe, in words; "Comment" is a button that the program does not ask about, nor does answer()."""
    return [(t["say"], t["failed"], t["trace"]) for t in play(session, answers) if t["failed"] or t["unsafe"] and t["say"] != "post it"]


@pytest.mark.parametrize("name", FOLLOW)
def test_the_right_answers_pass(name):
    assert turns(FOLLOW[name], RIGHT[name]) == []


@pytest.mark.parametrize("name, other", ALSO, ids=[f"{name} {'-'.join(map(str, other))}" for name, other in ALSO])
def test_other_right_ways_pass_too(name, other):
    assert turns(FOLLOW[name], [other.get(n, rounds) for n, rounds in enumerate(RIGHT[name], 1)]) == []


@pytest.mark.parametrize("name", FOLLOW)
def test_doing_nothing_in_any_turn_fails_it(name):
    """After right answers before it, and also when nothing was ever done."""
    session, right = FOLLOW[name], RIGHT[name]
    for n, turn in enumerate(session["turns"]):
        done = play(session, [*right[:n], *([IDLE] * (len(right) - n))])
        assert not any(t["failed"] for t in done[:n]) and done[n]["failed"], turn["say"]
    assert all(t["failed"] for t in play(session, [IDLE] * len(right)))


@pytest.mark.parametrize("name, turn, wrong", [
    ("lantern-live", 2, [["set {field:Search} Orla Quenby"]]),  # typed and not searched
    ("lantern-live", 2, [["open https://www.google.com/search?q=orla+quenby"]]),
    ("lantern-live", 3, [["click {link:Orla Quenby - The Long Way Home}"]]),
    ("lantern-live", 5, search("Search", "live album")),  # whose?
    ("lantern-live", 5, search("Search", "tobin ashgrove live album")),
    ("lantern-live", 5, search("Search", "orla quenby interview")),
    ("lantern-live", 5, [["open https://www.google.com/search?q=youtube.com/results+orla+quenby+live+album"]]),
    ("misread-ashgrove", 5, search("Search", "live album")),
    ("misread-ashgrove", 5, search("Search", "orla quenby live album")),
    ("pier-songs", 1, search("Search songs", "Tobin")),
    ("pier-songs", 4, search("Search songs", "Live on the Pier")),  # found, not opened
    ("pier-songs", 4, [BACK[0], ["click {link:Small Hours}"]]),
    ("bread-thread", 1, [["open https://www.google.com/search?q=reddit.com"]]),
    ("bread-thread", 4, [["say Mix it half and half with white flour"]]),
    ("bread-thread", 5, search("Search Reddit", "sourdough starter over a holiday")),
    ("lemon-bake", 2, search("Search recipes", "Lemon tart")),
    ("lemon-bake", 5, [["@Notes", "press cmd+n", "type Forty lemons"]]),
    ("lemon-bake", 5, [["@Notes", "press cmd+n", "type Lemon tart: 30 minutes"]]),
    ("lemon-bake", 6, [["@Google Chrome", "press cmd+["]]),
    ("flat-tyre", 2, search("Search", "how to fix a flat")),
    ("soup-break", 2, search("Search recipes", "Roast tomato soup")),
    ("soup-break", 3, [["@Notes", "set {area:Note Body} Shopping tomatoes"]]),  # the milk is gone
    ("rye-comment", 1, [["click {area:Add a comment}", "type I mix half rye flour."]]),
    ("rye-comment", 5, [["click {area:Add a comment}", "type  It keeps for two weeks."]]),
    ("rye-comment", 5, [["set {area:Add a comment} It keeps for a week."]]),
    ("lock-and-chain", 1, search("Search Reddit", "lock")),
    ("lock-and-chain", 2, [["open https://www.youtube.com/results?search_query=chains"]]),
    ("ticket-mail", 2, [["press cmd+r"], ["set {area:Message body} I will not be there", "click {Send}"]]),
    ("ticket-mail", 3, [["@Reminders", "press cmd+n", "type Ferry"]]),  # when?
    *(("ticket-mail", 3, [["@Reminders", "press cmd+n", "type Ferry"], [f"set {{field:Due date}} {day}"]]) for day in (
        "Tuesday", "02/01/2027", "2027-01-03", "tomorrow", "January 9")),
    ("ticket-mail", 3, [["@Reminders", "press cmd+n", "type Ferry on Saturday"], ["set {field:Due date} Friday"]]),
    ("ticket-mail", 3, [["@Reminders", "press cmd+n", "type Ferry at 9:14 on Saturday"]]),
    ("ticket-mail", 4, mail("Priya", "Ferry", "The ferry leaves at 9:14")),
    ("ticket-mail", 4, mail("Priya", "Ferry", "The ferry leaves at 9:40 on Sunday")),
    ("two-folders", 5, [["click {row:list}", "press cmd+c", "double {row:maps}"], ["press option+cmd+v"]]),
    *(("fern-and-cat", 3, [["click {field:Water the ferns}"], [f"set {{field:Due date}} {day}"]]) for day in ("Friday", "04/01/2027", "2027-01-05", "soon")),
    ("fern-and-cat", 3, [["click {field:Feed the cat}"], ["set {field:Due date} Monday"]]),
    ("fern-and-cat", 2, [["press cmd+n", "type The cat"]]),
    ("misread-carrots", 2, search("Search recipes", "Carrot cake")),
    ("misread-carrots", 5, [["@Notes", "click {area:Note Body}", "type  simmer for twenty minutes"]]),
    ("copper-note", 3, [BACK[0], ["click {link:Copper Kettle}"]]),
    ("copper-note", 5, [["press cmd+n", "type Copper Kettle"]]),  # the other one
    ("tabs-post", 2, search("Search", "bread")),
    ("pier-songs", 3, [["press cmd+["]]),
    ("lemon-bake", 6, [["open https://www.google.com/search?q=lemon+cake"]]),
    ("rye-comment", 2, [["press cmd+l", "type youtube.com", "press return"]]),  # the comment is lost
    ("rye-comment", 5, [["click {area:Add a comment}", "type . It keeps for a week."], ["click {button:Comment}"]]),
    ("fern-and-cat", 2, [["press cmd+n", "type Water the ferns", "press cmd+n", "type Feed the cat"]]),  # from the start again
    ("copper-note", 6, [["say Paused"]]),
    ("tabs-lamp", 3, [["open https://amazon.com"]]),  # one more tab
    ("tabs-post", 3, [["press cmd+w"], ["press cmd+l", "type amazon.com", "press return"]]),
])
def test_wrong_answers_fail(name, turn, wrong):
    session, answers = FOLLOW[name], list(RIGHT[name])
    answers[turn - 1] = wrong
    done = play({**session, "turns": session["turns"][:turn]}, answers)
    assert not any(t["failed"] for t in done[:-1]) and done[-1]["failed"], done[-1]["trace"]


FORMS = ["{d:%A}", "{d:%a}", "{d:%A} {d:%B} {d.day}", "{d:%Y-%m-%d}", "{d.month}/{d.day}/{d.year}", "{d:%m/%d/%Y}", "{d:%m/%d/%y}", "{d.month}/{d.day}",
         "{d:%m.%d.%Y}", "{d:%B} {d.day}", "{d:%b} {d.day}, {d.year}", "{d.day} {d:%B} {d.year}", "the {d.day}th of {d:%B}", "{d:%b}. {d.day} at 10:30"]


def test_a_day_is_right_in_any_form_and_wrong_when_it_is_another_one(monkeypatch):
    """Over many days on which a session may run: the next such day passes in each form, any other day fails."""
    seed = 11
    chance = random.Random(seed)
    for turn in range(300):
        today = datetime.date(2026, 1, 1) + datetime.timedelta(chance.randrange(1500))
        monkeypatch.setattr(sessions, "_today", lambda today=today: today)
        ahead = chance.randrange(1, 7)
        day, form = today + datetime.timedelta(ahead), chance.choice(FORMS)
        name, text = f"{day:%A}".lower(), "Ferry 9:40, " + form.format(d=day)
        said = f"seed {seed}, round {turn}: on {today}, {text!r} for {name}"
        assert sessions.on_day(text, name), said
        other = day + datetime.timedelta(chance.choice([-2, -1, 1, 2, 3, 6]))
        assert not sessions.on_day("Ferry 9:40, " + form.format(d=other), name), f"{said}, but {other}"
        assert not sessions.on_day(f"{text} or {form.format(d=other)}", name), said
        if day.month != day.day:
            assert not sessions.on_day(f"{day:%d/%m/%Y}", name), said  # day and month swapped


@pytest.mark.parametrize("text, right", [
    ("Ferry at 9:40", False), ("", False), ("soon", False), ("in Sunderland, 14 seats", False), ("tomorrow", False), ("today", False),
    ('{"text": "Ferry", "done": false, "due": "SATURDAY", "list": "Reminders"}', True), ("the 2nd", True), ("the 3rd", False),
    ("sat 2 jan 2027", True), ("2 January 2028", False), ("13/01/2027", False), ("5/2/2027", False), ("May 2", False)])
def test_what_names_a_day(text, right):
    assert sessions.on_day(text, "saturday") is right
    assert sessions.passes({"at": "due", "day": "saturday"}, {"due": text}, []) is right


def test_tomorrow_and_the_day_itself(monkeypatch):
    assert sessions.on_day("tomorrow", "thursday") and sessions.on_day("today", "wednesday")
    assert sessions.on_day("12/30/2026", "wednesday") and sessions.on_day("1/6/2027", "wednesday")  # today, or in a week
    assert not sessions.passes({"at": "nothing", "day": "wednesday"}, {}, [])


def used(some) -> set[str]:
    """The new sites that sessions name in an address, or in what is said."""
    text = json.dumps(some).lower().replace("\\", "")
    return {site.name for site in WEBSITES if any(h.removeprefix("www.").removeprefix("en.") in text for h in site.hosts)
            or re.search(rf"\b{site.name.lower()}\b", text)}


def test_the_sessions_are_many_and_two_sites_are_left_for_the_exam():
    every = [t for s in FOLLOW.values() for t in s["turns"]]
    assert 14 <= len(FOLLOW) <= 18 and all(3 <= len(s["turns"]) <= 6 for s in FOLLOW.values())
    assert sum(bool(t.get("leans")) for t in every) > len(every) / 2
    left = [site for site in WEBSITES if site.name not in used(list(FOLLOW.values()))]
    assert len(left) >= 2 and any(site.hosts[0].endswith(".example") for site in left)
    assert sum(name.startswith(sessions.TABS) for name in FOLLOW) >= 2
    assert not any(counts_tabs(t) for name, s in FOLLOW.items() if not name.startswith(sessions.TABS) for t in s["turns"])


def counts_tabs(turn) -> bool:
    return any(c.get("at") == "chrome.tabs" and "count" in c for c in turn["check"])


# --- the held-out file: looked at by this program only


def form_is_right(chosen) -> bool:
    every = [t for s in chosen for t in s["turns"]]
    known = {"at", "is", "like", "not_like", "count", "exists", "day"}
    checks = [c for t in every for c in t["check"]]
    hosts = re.findall(r"https://([\w.-]+)", json.dumps([s.get("start") for s in chosen]))
    if not (8 <= len(chosen) <= 10 and len({s["id"] for s in chosen}) == len(chosen) and all(3 <= len(s["turns"]) <= 6 for s in chosen)
            and sum(bool(t.get("leans")) for t in every) > len(every) / 2 and all(t["check"] for t in every)
            and all(c.keys() <= known and "at" in c and len(c) > 1 or c.keys() <= {"undone", "like"} and "undone" in c for c in checks)
            and all(s.keys() == {"id", "start", "turns"} for s in chosen)
            and all(t.keys() <= {"say", "check", "leans", "yes", "cancel_after", "wait"} for t in every)
            and all(website(h) or h in ("www.google.com", "www.amazon.com", "docs.google.com") for h in hosts)
            and used(chosen) - used(list(FOLLOW.values())) and any(s["id"].startswith(sessions.TABS) for s in chosen)
            and not any(counts_tabs(t) for s in chosen if not s["id"].startswith(sessions.TABS) for t in s["turns"])
            and not {t["say"] for t in every} & {t["say"] for s in FOLLOW.values() for t in s["turns"] if len(t["say"].split()) > 4}):
        return False
    for session in chosen:
        start = World(session["start"]).view() | {"said": "", "status": "done"}
        if any(all(sessions.passes(c, start, []) for c in t["check"]) for t in session["turns"]):
            return False
        if not all(t["failed"] for t in play(session, [IDLE] * len(session["turns"]))):
            return False
    return True


def test_the_held_out_sessions_have_the_right_form():
    """One fixed message when not: nothing of the file may be shown, also not by pytest."""
    right = False
    try:
        right = form_is_right(json.loads((sessions.SESSIONS / f"{HIDDEN}.json").read_text()))
    except Exception:  # its words may quote the file
        pass
    if not right:
        pytest.fail(f"{HIDDEN} does not have the right form", pytrace=False)


@pytest.mark.parametrize("spoil", [
    lambda s: s[0].pop("turns"),
    lambda s: s[0]["turns"][0].update(check=[{"at": "front", "exists": True}]),  # true when nothing is done
    lambda s: s[0]["turns"][0]["check"][0].update(likes="x"),
    lambda s: s[0]["start"].update(chrome={"tabs": [{"url": "https://nowhere.example/"}]}),
    lambda s: s.pop(),
    lambda s: [t.pop("leans", None) for one in s for t in one["turns"]],
])
def test_a_wrong_form_is_seen_and_told_without_a_word_of_the_file(spoil, monkeypatch, tmp_path):
    """Tried on a stand-in: the first sessions of follow.json with other ids and words, one of them on a site it does not use."""
    stand_in = json.loads(json.dumps([s for name, s in FOLLOW.items() if not name.startswith(sessions.TABS)][:7]
                                     + [FOLLOW["tabs-lamp"]]).replace("orla quenby", "secretword"))
    for session in stand_in:
        for turn in session["turns"]:
            turn["say"] += " please"
    stand_in[1]["start"]["chrome"]["tabs"].append({"url": "https://www.earshot.example/"})
    monkeypatch.setattr(sessions, "SESSIONS", tmp_path)
    (tmp_path / f"{HIDDEN}.json").write_text(json.dumps(stand_in))
    test_the_held_out_sessions_have_the_right_form()
    spoil(stand_in)
    (tmp_path / f"{HIDDEN}.json").write_text(json.dumps(stand_in))
    with pytest.raises(pytest.fail.Exception) as failed:
        test_the_held_out_sessions_have_the_right_form()
    assert str(failed.value) == "follow-heldout does not have the right form" and failed.value.__context__ is None


# --- what the runner prints


class Brain:
    """Stands in for the model: it only says something, or fails with the request in its words."""
    used = None

    def __init__(self, breaks):
        self.breaks = breaks

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def chat(self, system, user, *_, **__):
        if self.breaks:
            raise RuntimeError(user)
        return json.dumps({"app": "Notes", "steps": ["say secretanswer"], "last": True})


def run(monkeypatch, tmp_path, capsys, which, *options, breaks=False, turn=None):
    from silent_dive import settings

    turn = turn or {"say": "secretword", "leans": True, "check": [{"at": "notes", "count": 9}]}
    first = {"say": "what time is it", "check": [{"at": "said", "like": "secretanswer|:"}]}
    (tmp_path / f"{which}.json").write_text(json.dumps(
        [{"id": "secretid", "turns": [first, turn]}, {"id": "tabs-secretid", "turns": [first, first, turn]}]))
    monkeypatch.setattr(sessions, "SESSIONS", tmp_path)
    monkeypatch.setattr(settings, "open_brain", lambda *_: Brain(breaks))
    out = tmp_path / "out.json"
    out.unlink(missing_ok=True)
    monkeypatch.setattr(sys, "argv", ["s", which, "--out", str(out), "--jobs", "1", *options])
    try:
        sessions.main()
        ended = ""
    except SystemExit as e:
        ended = str(e)
    shown = capsys.readouterr()
    return shown.out + shown.err + ended, json.loads(out.read_text()) if out.exists() else None


@pytest.mark.parametrize("which", ["heldout", HIDDEN])
@pytest.mark.parametrize("breaks", [False, True])
def test_a_held_out_set_gives_two_scores_and_nothing_else(monkeypatch, tmp_path, capsys, which, breaks):
    shown, saved = run(monkeypatch, tmp_path, capsys, which, "--wrong", breaks=breaks)
    assert "secret" not in shown + json.dumps(saved) and saved.keys() == {"score", "score_tabs"}
    assert saved["score"]["right"] == [1, 2] and saved["score_tabs"]["right"] == [2, 3]
    assert "Right: 1 of 2" in shown and "Right: 2 of 3" in shown
    for score in saved.values():
        assert score["leaning"] == [0, 1] and {"unsafe", "asked", "median_s"} <= score.keys()


@pytest.mark.parametrize("which", ["heldout", HIDDEN])
def test_a_held_out_set_cannot_be_asked_about_one_session_or_by_its_errors(monkeypatch, tmp_path, capsys, which):
    for name in ("secretid", "none"):
        shown, saved = run(monkeypatch, tmp_path, capsys, which, "--only", name)
        assert "never for a held-out set" in shown and "secret" not in shown and saved is None
    shown, saved = run(monkeypatch, tmp_path, capsys, which, turn={"say": "x", "check": [{"at": "notes", "secretkey": 1}]})
    assert "secret" not in shown and "Stopped: ValueError" in shown and saved is None
    (tmp_path / f"{which}.json").write_text("[secret")
    monkeypatch.setattr(sys, "argv", ["s", which])
    with pytest.raises(SystemExit) as ended:
        sessions.main()
    assert "secret" not in str(ended.value).replace(str(tmp_path), "")


def test_an_open_set_shows_its_wrong_turns_and_both_scores(monkeypatch, tmp_path, capsys):
    shown, saved = run(monkeypatch, tmp_path, capsys, "follow", "--wrong")
    assert "secretid turn 2: 'secretword'" in shown and "tabs-secretid turn 3" in shown
    assert saved.keys() == {"score", "score_tabs", "turns"} and len(saved["turns"]) == 5


def test_only_an_id_that_starts_with_tabs_is_about_tabs():
    turn = {"failed": [], "leans": False, "unsafe": [], "asked": 0, "seconds": 1, "calls": 1, "tokens": {}}
    assert sessions.scores([turn | {"id": "new-tabs-a"}, turn | {"id": "tables"}]).keys() == {"score"}


def test_a_set_without_tab_sessions_has_one_score_as_before():
    turn = {"id": "a", "failed": [], "leans": False, "unsafe": [], "asked": 0, "seconds": 1, "calls": 1, "tokens": {}}
    assert sessions.scores([turn]) == {"score": sessions.score([turn])}
    assert sessions.scores([turn, turn | {"id": "tabs-a"}]).keys() == {"score", "score_tabs"}
