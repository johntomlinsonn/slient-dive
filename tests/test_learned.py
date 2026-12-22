import stat

from silent_dive import learned
from silent_dive.learned import Learned


def state(*items):
    return {"items": [{"n": n, "role": role, "name": name} for n, role, name in items]}


def test_recall_same_words_same_app_after_reload(tmp_path):
    path = tmp_path / "runs" / "learned.json"
    assert Learned(path).keep("Open a new note!", "Notes", ["press cmd+n"])
    again = Learned(path)
    assert again.recall("open  a new note", "notes") == ["press cmd+n"]
    assert again.recall("open a new note", "Mail") is None
    assert again.recall("open a new notes", "Notes") is None
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(path.parent.iterdir()) == [path]


def test_items_are_found_again_by_role_and_name(tmp_path):
    memory = Learned(tmp_path / "l.json")
    before = state((4, "button", "Save"), (5, "field", "Name"), (6, "button", "Save As"))
    assert memory.keep("save it as bob", "App", ["set 5 bob  smith", "click 4", "double 6"], before)
    moved = state((1, "button", "Save As"), (2, "text", "Save"), (7, "button", "Save"), (9, "field", "Name"))
    assert memory.recall("save it as bob", "App", moved) == ["set 9 bob  smith", "click 7", "double 1"]
    look_alikes = state((1, "button", "Save As"), (5, "field", "Name"), (3, "button", "save"))
    assert memory.recall("save it as bob", "App", look_alikes) is None
    twice = state((4, "button", "Save"), (5, "field", "Name"), (6, "button", "Save As"), (8, "button", "Save"))
    assert memory.recall("save it as bob", "App", twice) is None
    assert memory.recall("save it as bob", "App") is None


def test_what_is_never_kept(tmp_path):
    memory = Learned(tmp_path / "l.json")
    assert not memory.keep("what is it", "Notes", ["say a list"])
    assert not memory.keep("send it", "Mail", ["press cmd+shift+d"], asked=True)
    assert not memory.keep("click that", "Notes", ["click 4"])
    assert not memory.keep("click that", "Notes", ["click 4"], state((4, "button", "")))
    assert not memory.keep("click that", "Notes", ["click 4"], state((4, "row", "a"), (5, "row", "a")))
    assert not memory.keep("nothing", "Notes", [])
    assert not (tmp_path / "l.json").exists()


def test_forget(tmp_path):
    memory = Learned(tmp_path / "l.json")
    memory.keep("new note", "Notes", ["press cmd+n"])
    memory.forget("New note.", "NOTES")
    assert Learned(tmp_path / "l.json").recall("new note", "Notes") is None


def test_similar_best_first_above_floor(tmp_path):
    memory = Learned(tmp_path / "l.json")
    memory.keep("open a new note", "Notes", ["press cmd+n"])
    memory.keep("open a new tab", "Safari", ["press cmd+t"])
    memory.keep("open a new window", "Notes", ["press cmd+shift+n"])
    memory.keep("empty the bin", "Finder", ["menu Finder > Empty Bin"])
    memory.keep("open a new one", "Notes", ["click 1"], state((1, "button", "One")))
    found = memory.similar("open a new tab", "Notes")
    assert [r for r, _ in found] == ["open a new tab", "open a new window", "open a new note"]
    assert memory.similar("open a new tab", "Notes", n=1) == [("open a new tab", ["press cmd+t"])]
    assert memory.similar("play the song", "Music") == []


def test_broken_file_is_set_aside(tmp_path):
    path = tmp_path / "l.json"
    for bad in (b"{not json", b"\xff\xfe", b'{"a": 1}', b"[1]", b'[["a", "b", [1]]]'):
        path.write_bytes(bad)
        assert Learned(path).recall("a", "b") is None
        assert not path.exists()
        assert (tmp_path / "l.json.broken").read_bytes() == bad


def test_cap_drops_least_recently_used(tmp_path, monkeypatch):
    monkeypatch.setattr(learned, "CAP", 2)
    memory = Learned(tmp_path / "l.json")
    memory.keep("one", "a", ["press 1"])
    memory.keep("two", "a", ["press 2"])
    memory.recall("one", "a")
    memory = Learned(tmp_path / "l.json")
    memory.keep("three", "a", ["press 3"])
    assert memory.recall("two", "a") is None
    assert memory.recall("one", "a") and memory.recall("three", "a")
