from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from silent_dive import actions
from silent_dive.phrases import ALLOWED


@pytest.fixture(autouse=True)
def apps(monkeypatch):
    monkeypatch.setattr(actions, "installed", lambda: {"notes": Path("/A/Notes.app"), "claude": Path("/A/Claude.app")})
    actions._table.cache_clear()
    yield
    actions._table.cache_clear()


@pytest.mark.parametrize("request_, value", [
    ("open notes", "/A/Notes.app"),
    ("Open my Notes app.", "/A/Notes.app"),
    ("open the notes", "/A/Notes.app"),
    ("open claude", "/A/Claude.app"),  # the app, not the page
    ("go to claude", "https://claude.ai"),
    ("open a new tab", "cmd+t"),
    ("search for cheap flights & hotels", "https://www.google.com/search?q=cheap+flights+%26+hotels"),
    ("turn up the volume", "louder"),
])
def test_find(request_, value):
    assert actions.find(request_).value == value


@pytest.mark.parametrize("request_", ["send this message now", "empty the trash", "call my brother back", "reply to the email",
                                      "open", "", "open ../../etc", "open notes and delete everything", "search for"])
def test_the_rest_is_for_freefall(request_):
    assert actions.find(request_) is None


def test_every_way_to_ask_leads_somewhere_and_only_once():
    ways = [say for group in (actions.KEYS, actions.MEDIA_KEYS) for says in group.values() for say in says]
    assert len(ways) == len(set(ways))
    for group, kind in ((actions.KEYS, "keys"), (actions.MEDIA_KEYS, "media")):
        for value, says in group.items():
            assert all(actions.find(say).value == value for say in says)
            actions.do(actions.find(says[0]), lambda k, strokes: strokes[0][0] >= 0 and k == kind or pytest.fail(k))
    known = actions.vocabulary()
    assert len(known) == len(set(known)) and set(ALLOWED) - set(known) == actions.TRICKS


def test_do(monkeypatch):
    ran, pressed = [], []
    monkeypatch.setattr(actions.subprocess, "run", lambda argv, **_: ran.append(argv) or NS(returncode=len(ran) - 1, stderr="gone"))
    assert actions.do(actions.find("open notes"), None) == "Opened Notes" and ran == [["open", "/A/Notes.app"]]
    with pytest.raises(RuntimeError, match="gone"):
        actions.do(actions.find("open notes"), None)
    actions.do(actions.find("reopen the last tab"), lambda *a: pressed.append(a))
    assert pressed == [("keys", [[17, (1 << 20) | (1 << 17)]])]
    assert actions.do(actions.find("what time is it"), None).startswith("It is ")


@pytest.mark.parametrize("request_", ["send this message now", "reply to the email", "empty the trash", "call my brother back",
                                      "open mail and send it", "tell sam i am late", "text sam", "quit this app",
                                      "open messages and text sam hello", "cancel my next meeting"])
def test_what_cannot_be_undone_needs_a_yes(request_):
    assert actions.needs_yes(request_)


@pytest.mark.parametrize("request_", ["open messages", "make the text bigger", "read my last message", "open mail", "close this tab",
                                      "add milk to my list", "write a new email", "mark this as read", "never mind"])
def test_the_rest_just_runs(request_):
    assert not actions.needs_yes(request_)


def test_never_mind_does_nothing():
    assert actions.do(actions.find("never mind"), None) == "Cancelled"


@pytest.mark.parametrize("request_, value", [
    ("open wifi settings", "x-apple.systempreferences:com.apple.wifi-settings-extension"),
    ("open my Bluetooth settings.", "x-apple.systempreferences:com.apple.BluetoothSettings"),
    ("notifications", "x-apple.systempreferences:com.apple.Notifications-Settings.extension"),
    ("search youtube for lo-fi & rain", "https://www.youtube.com/results?search_query=lo-fi+%26+rain"),
    ("search for cats on youtube", "https://www.youtube.com/results?search_query=cats"),
    ("look up alan turing on wikipedia", "https://en.wikipedia.org/wiki/Special:Search?search=alan+turing"),
    ("search amazon for socks", "https://www.amazon.com/s?k=socks"),
    ("directions to the airport", "https://www.google.com/maps/dir/?api=1&destination=the+airport"),
    ("show big ben on the map", "https://www.google.com/maps/search/?api=1&query=big+ben"),
    ("images of red pandas", "https://www.google.com/search?tbm=isch&q=red+pandas"),
    ("translate good morning to spanish",
     "https://translate.google.com/?sl=auto&tl=es&op=translate&text=good+morning"),
    ("tile left half", "fn+ctrl+left"),
    ("show the desktop", "f11"),
    ("show desktop", "f11"),
    ("next window", "cmd+`"),
    ("open a new private window", "cmd+shift+n"),
    ("go to the third tab", "cmd+3"),
    ("tab number five", "cmd+5"),
    ("open the trash", str(Path.home() / ".Trash")),
    ("show downloads", str(Path.home() / "Downloads")),
    ("open icloud drive", str(Path.home() / "Library/Mobile Documents/com~apple~CloudDocs")),
    ("Type Hello, Sam.", "Hello, Sam."),
    ("write see you soon here", "see you soon"),
])
def test_find_more(request_, value):
    assert actions.find(request_).value == value
    assert not actions.needs_yes(request_)


@pytest.mark.parametrize("request_, answer", [
    ("what is twelve times nine", "It is 108"),
    ("fifteen percent of eighty", "It is 12"),
    ("What's 15% of 80?", "It is 12"),
    ("what is one hundred and five minus twenty-one", "It is 84"),
    ("what is 1,000 divided by 8", "It is 125"),
    ("2+2", "It is 4"),
    ("seven divided by zero", "You cannot divide by zero"),
    ("what day is christmas", "Christmas is Friday, December 25, 2026"),
    ("what day is the 3rd of march", "March 3 is Wednesday, March 3, 2027"),
])
def test_answers(monkeypatch, request_, answer):
    class Today(actions.datetime.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 21)

    monkeypatch.setattr(actions.datetime, "date", Today)
    action = actions.find(request_)
    assert action.kind == "say" and actions.do(action, None) == answer


@pytest.mark.parametrize("request_", ["what is one two plus three", "what is love times two", "what day is february 30",
                                      "two plus three times four", "translate this to klingon", "go to tab twelve",
                                      "type"])
def test_not_quite(request_):
    assert actions.find(request_) is None


def test_type_and_battery(monkeypatch):
    pressed = []
    assert actions.do(actions.find("type hi there"), lambda *a: pressed.append(a)) == "Typed hi there"
    assert pressed == [("type", "hi there")]
    out = "Now drawing from 'Battery Power'\n -InternalBattery-0\t81%; discharging"
    monkeypatch.setattr(actions.subprocess, "run", lambda argv, **_: NS(stdout=out))
    assert actions.do(actions.find("how much battery do i have"), None) == "Battery is at 81%"


def test_the_lip_reader_chooses_from_the_same_list_as_before():
    before = [p for p in dict.fromkeys([*ALLOWED, *actions._table()]) if p not in actions.TRICKS]
    assert actions.vocabulary() == before
    new = set(actions._more()) - set(actions._table()) - set(ALLOWED)
    assert new and not new & set(actions.vocabulary())
    for says in actions.MORE_KEYS.values():
        assert all(actions.strokes(actions.find(say).value) for say in says)


@pytest.mark.parametrize("request_, asks", [
    ("add buy milk to the list", False), ("remind me to call mom", False), ("show my order history", False),
    ("find the last email and delete it", True), ("find the send button and press it", True), ("buy milk", True),
])
def test_words_to_write_down_are_not_commands(request_, asks):
    assert actions.needs_yes(request_) is asks


# The opt-in set (live.py --more-commands)

def test_default_list_is_unchanged_and_more_only_adds():
    base, more = actions.vocabulary(), actions.vocabulary(more=True)
    assert more[: len(base)] == base and len(more) > len(base) and len(more) == len(set(more))


def test_extra_ways_lead_somewhere_once_and_are_not_decoys():
    ways = [say for group in (actions.EXTRA_KEYS, actions.EXTRA_MEDIA) for says in group.values() for say in says]
    assert len(ways) == len(set(ways))
    old = {say for group in (actions.KEYS, actions.MEDIA_KEYS, actions.MORE_KEYS) for says in group.values() for say in says}
    assert not set(ways) & old
    extra = actions._extra()
    assert not set(extra) & (set(ALLOWED) | actions.TRICKS)  # decoys stay decoys
    assert all(len(say.split()) > 1 or say == "unmute" for say in extra)  # one word is too short to read from lips
    for say, action in extra.items():
        assert actions.find(say) == action
        if action.kind == "keys":
            assert actions.strokes(action.value)
        if action.kind == "media":
            assert action.value in actions.MEDIA


def test_pause_music_is_the_play_pause_key():
    for say in ("pause music", "pause the music", "pause the video", "resume music"):
        assert actions.find(say) == actions.Action("media", "play", actions.find(say).said)
    pressed = []
    actions.do(actions.find("pause music"), lambda kind, keys: pressed.append((kind, keys)))
    assert pressed == [("media", [[actions.MEDIA["play"], 0]])]


def test_extra_set_never_does_anything_risky():
    """A risky word may only open a place or show a window: the Trash folder, the Force Quit window. Never empty,
    send, delete or quit."""
    for say, action in actions._extra().items():
        assert action.kind in ("keys", "media", "open", "say")
        assert action.value not in (actions.QUIT, "cmd+delete", "cmd+shift+delete", "return")
        if actions.RISKY.search(say):
            assert (action.kind, action.value) in {("open", str(actions.PLACES["trash"])), ("keys", "cmd+option+escape")}, say


@pytest.mark.parametrize("request_, value", [
    ("reload page", "cmd+r"), ("reload this", "cmd+r"), ("go to the previous tab", "ctrl+shift+tab"),
    ("search up chat", "https://www.google.com/search?q=chat"),
    ("search up cats on youtube", "https://www.youtube.com/results?search_query=cats"),
    ("show the desktop", "f11"),  # an exact match still wins over the desktop folder
])
def test_little_words_do_not_matter(request_, value):
    assert actions.find(request_).value == value


def test_spotify_searches_in_its_app_and_plain_play_is_not_a_search(monkeypatch):
    monkeypatch.setattr(actions, "installed", lambda: {"spotify": Path("/A/Spotify.app")})
    assert actions.find("play the song hello on spotify").value == "spotify:search:hello"
    assert actions.from_words(actions.find("search spotify for daft punk"))
    assert actions.find("play album of the year on spotify").value == "spotify:search:album%20of%20the%20year"
    assert actions.find("search up cats and send it to mom") is None and actions.find("search for salt and pepper")
    assert actions.find("play me hello on spotify").value == "spotify:search:hello"
    assert actions.find("play me my favorite song on spotify") is None  # theirs: the planner looks in their library
    assert actions.find("minimize every window") == actions.find("minimize all windows")
    assert actions.find("play the song on spotify") is None and actions.find("play music on spotify") is None
    monkeypatch.setattr(actions, "installed", dict)
    assert actions.find("search spotify for daft punk").value == "https://open.spotify.com/search/daft%20punk"
    assert actions.find("press play").value == "play"


@pytest.mark.parametrize("words", ["type hello then wait 10 seconds", "search youtube for cats and wait for results"])
def test_a_shortcut_must_not_swallow_a_wait(words):
    assert actions.find(words) is None
