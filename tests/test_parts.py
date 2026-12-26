"""The measure of step 12's second part (parts.py)."""

import json
from collections import Counter

import cv2
import numpy as np
import pytest

from silent_dive import parts, recipe


def test_a_reply_from_the_file_is_put_into_the_numbers_of_this_screen():
    then, now = "In front: Notes\n3 row Milk (on)\n4 button Add\nRequest: x", "In front: Notes\n7 button Add\n9 row Milk\nRequest: x"
    reply = json.dumps({"steps": ["click 3", "set 4 7 eggs", "press cmd+3"]})
    assert json.loads(parts._renumbered(reply, parts._seen(reply, then), now))["steps"] == ["click 9", "set 7 7 eggs", "press cmd+3"]


def test_a_part_does_not_count_what_is_inside_it(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(parts, "perf_counter", lambda: now[0])
    watch = parts.Watch()
    inner = watch.timed("inner", lambda: now.__setitem__(0, now[0] + 2))
    watch.timed("outer", lambda: (now.__setitem__(0, now[0] + 1), inner()))()
    assert watch.spent == Counter(inner=2, outer=1)


@pytest.mark.skipif(not parts.REPLIES.exists(), reason="the saved replies are made with `parts --record`, which asks the model")
def test_a_replay_counts_every_request_and_leaves_the_practice_mac_as_it_was(monkeypatch, tmp_path):
    before = dict(vars(parts.World))
    one = json.loads((parts.sessions.SESSIONS / "dev.json").read_text())[:2]
    (tmp_path / "few.json").write_text(json.dumps(one))
    monkeypatch.setattr(parts, "SETS", ("few",))
    saved = json.loads(parts.REPLIES.read_text())
    monkeypatch.setattr(parts.sessions, "SESSIONS", tmp_path)
    found = parts.measure(saved, large=True)
    assert len(found) == sum(len(s["turns"]) for s in one) and dict(vars(parts.World)) == before
    assert all(run["right"] for run in found.values()) and sum(run[parts.WAITS] for run in found.values()) > 0


@pytest.mark.parametrize("pixels, by, differs", [(200, 60, False), (201, 60, True), (5000, 30, False), (5000, 31, True)])
def test_pictures_differ_by_the_same_limits_as_before(pixels, by, differs):
    a = np.full((100, 100), 100, np.uint8)
    b = a.copy()
    b.reshape(-1)[:pixels] += np.uint8(by)
    assert recipe._differ(a, b) is differs and recipe._differ(b, a) is differs and recipe._differ(a, a) is False
    assert recipe._differ(None, None) and recipe._differ(a, a[:50])


def test_a_picture_is_read_once_and_the_same_one_is_the_same(monkeypatch):
    monkeypatch.setattr(recipe, "own_grid", False)  # another test may have chosen a model with its own grid
    ok, data = cv2.imencode(".png", np.random.default_rng(1).integers(0, 255, (20, 30), np.uint8))
    assert ok and recipe._grey(data.tobytes()) is recipe._grey(bytes(data)) and recipe._size(data.tobytes()) == (30, 20)
    assert recipe._grey(b"") is None
