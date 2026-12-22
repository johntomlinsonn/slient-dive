import inspect
import json
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame
import pytest

from silent_dive import demo, freefall, phrases

# Frame is 1280x720: the centre is 640 360 and a page is 85% of 720.
EXPECTED = {
    "scroll down a page": ["scroll 640 360 0 612"],
    "scroll up a page": ["scroll 640 360 0 -612"],
    "go to next tab": ["press control+tab"],
    "go to previous tab": ["press control+shift+tab"],
    "open a new tab": ["press cmd+t"],
    "reload this page": ["press cmd+r"],
    "open the find bar": ["press cmd+f"],
    "go back a page": ["press cmd+["],
    "open the calendar": ['open "calendar"'],
    "open system settings": ['open "system settings"'],
}


@pytest.fixture(scope="module")
def brain():
    with freefall.Brain() as b:
        proc = b._proc
        yield b
    assert proc.poll() is not None, "brain still running"


def test_every_classifier_phrase(brain):
    planned = {p: brain.plan(p) for p in phrases.CLASSIFIER}
    print("\nNo instant command:", [p for p, v in planned.items() if v is None])
    assert planned == EXPECTED


def test_no_instant_command_does_not_hang(brain):
    assert brain.plan("close this tab") is None


def test_only_dry_run(brain, monkeypatch):
    assert list(inspect.signature(brain.plan).parameters) == ["text"]
    sent, real = [], freefall.connect

    def spy(*a, **kw):
        ws = real(*a, **kw)
        send = ws.send
        ws.send = lambda m: (sent.append(m), send(m))[1]
        return ws

    monkeypatch.setattr(freefall, "connect", spy)
    brain.plan("zoom in")
    create = [d["data"] for m in sent if isinstance(m, str) and (d := json.loads(m))["type"] == "session.create"]
    assert create == [{"mode": "dry-run", "modes": ["dry-run"], "platform": "macos"}]


class Camera:
    opened = released = 0

    def __init__(self):
        Camera.opened += 1

    def read(self):
        return True, np.zeros((120, 160, 3), np.uint8)

    def release(self):
        Camera.released += 1


class FakeRanker:
    def rank(self, clip):
        return [("scroll down a page", -1.0), ("scroll up a page", -2.0), ("go to next tab", -3.0)]


def key(k, kind=pygame.KEYDOWN):
    return pygame.event.Event(kind, key=k)


def test_demo_loop(brain, tmp_path):
    hold = [[key(pygame.K_SPACE)], [], [], [], [key(pygame.K_SPACE, pygame.KEYUP)]]
    # First attempt picks 1, second picks none, third is quit before picking.
    script = iter([*hold, [key(pygame.K_1)], *hold, [key(pygame.K_x)], *hold, [pygame.event.Event(pygame.QUIT)]])
    points = np.full((478, 2), 0.5, np.float32)
    done = demo.run("p1", FakeRanker(), brain, lambda rgb, t: points, Camera, events=lambda: next(script),
                    recordings=tmp_path / "rec", runs=tmp_path / "runs")
    logged = [json.loads(x) for x in (tmp_path / "runs" / "demo-p1.jsonl").read_text().splitlines()]
    assert logged == done and Camera.opened == Camera.released == 3
    assert [a["intended"] for a in done] == ["scroll down a page", "scroll up a page", "go to next tab"]
    assert [a["chosen"] for a in done] == ["scroll down a page", None, None]
    assert done[0]["planned"] == "scroll 640 360 0 612"
    assert [a["correct_first"] for a in done] == [True, False, False]
    assert all(a["correct_top3"] and a["seconds"] > 0 for a in done)
    assert len(list((tmp_path / "rec").glob("p1/*/demo-mouthed-*/video.mp4"))) == 3
    assert demo.summary(done).startswith("attempts: 3, first choice right: 1, top-3 right: 3, median seconds:")
