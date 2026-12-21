import os
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import pygame
import pytest

from silent_dive import browse, record
from silent_dive.clip import list_clips
from silent_dive.phrases import CLASSIFIER, COMMANDS, IDLE_CLIPS, OFF_LIST, fold_of

RATE = 16000
rng = np.random.default_rng(0)
QUIET = (rng.standard_normal(RATE) * 0.001).astype(np.float32)
LOUD = (rng.standard_normal(RATE) * 0.1).astype(np.float32)


def test_queue_order_and_counts():
    q = record.build_queue()
    assert q == record.build_queue()
    assert len(q) == 2 * len(COMMANDS) + len(OFF_LIST) + IDLE_CLIPS + 5 * len(CLASSIFIER)
    commands = record.build_queue("command")
    assert [m for _, m, _, _ in commands[:2]] == ["aloud", "mouthed"]
    phrases = [p for _, m, p, _ in commands if m == "mouthed"]
    assert sorted(phrases) == sorted(COMMANDS)
    assert all(fold_of(a) != fold_of(b) for a, b in zip(phrases, phrases[1:]))
    assert all(m == "mouthed" for _, m, _, _ in record.build_queue("offlist"))


def test_resume():
    class Fake:
        def __init__(self, kind, mode, phrase, take, session):
            self.meta = dict(kind=kind, mode=mode, phrase=phrase, take=take, session=session)

    q = record.build_queue()
    command, classifier = q[0], record.build_queue("classifier")[0]
    clips = [Fake(*command, "s1"), Fake(*classifier, "s1")]
    assert command not in record.pending(q, clips, "s2")
    assert classifier not in record.pending(q, clips, "s1")
    assert classifier in record.pending(q, clips, "s2")


def test_quality_check():
    quiet, loud = record.loudness(QUIET, RATE), record.loudness(LOUD, RATE)
    assert quiet == pytest.approx(-60, abs=2) and loud == pytest.approx(-20, abs=2)
    assert record.check("mouthed", 1, 1, quiet, -60) is None
    assert "Not silent" in record.check("mouthed", 1, 1, loud, -60)
    assert record.check("aloud", 1, 1, loud, -60) is None
    assert "Heard nothing" in record.check("aloud", 1, 1, quiet, -60)
    assert record.check("idle", 3, 1, loud, -60) is None
    assert "short" in record.check("mouthed", 0.4, 1, quiet, -60)
    assert "tracked" in record.check("mouthed", 1, 0.89, quiet, -60)
    assert "No sound" in record.check("mouthed", 1, 1, record.loudness(QUIET[:0], RATE), -60)


class Mic:
    rate = RATE

    def __init__(self, *takes):
        self.takes, self.recording = list(takes), False

    def start(self):
        self.recording = True

    def stop(self):
        was, self.recording = self.recording, False
        return self.takes.pop(0) if was else QUIET[:0]


class Camera:
    """Yields synthetic frames and presses keys at given frame numbers."""

    def __init__(self, script):
        self.script, self.n = script, 0

    def read(self):
        time.sleep(1 / 30)
        if self.n in self.script:
            kind, key = self.script[self.n]
            pygame.event.post(pygame.event.Event(kind, key=key))
        self.n += 1
        assert self.n < 500, "script never quit"
        return True, np.full((72, 128, 3), 90, np.uint8)


def tracker(rgb, t):
    return np.full((478, 2), 0.5, np.float32)


def session(tmp_path, script, mic, queue):
    pygame.init()
    screen = pygame.display.set_mode(record.SIZE)
    try:
        meta = {"participant": "p1", "session": "s1", "camera": {"index": 0, "width": 128, "height": 72, "fps": 30}}
        return record.run(screen, Camera(script), mic, tracker, queue, -60.0, meta, tmp_path)
    finally:
        pygame.quit()


DOWN, UP = pygame.KEYDOWN, pygame.KEYUP
HOLD = {1: (DOWN, pygame.K_SPACE), 22: (UP, pygame.K_SPACE)}
QUIT = (DOWN, pygame.K_q)


def test_loop_saves_a_quiet_mouthed_take(tmp_path):
    left = session(tmp_path, HOLD | {24: QUIT}, Mic(QUIET), [("command", "mouthed", "open mail app", 1)])
    [clip] = list_clips(tmp_path)
    assert left == 0 and clip.meta["silent"] and clip.meta["tracked"] == 1
    assert 0.5 <= clip.times[-1] < 1.5 and clip.times[0] == 0
    assert len(clip.frames()) == len(clip.times) <= 22  # nothing from before or after the key
    assert (clip.path / "audio.wav").exists()


def test_loop_refuses_a_noisy_mouthed_take(tmp_path):
    left = session(tmp_path, HOLD | {24: QUIT}, Mic(LOUD), [("command", "mouthed", "open mail app", 1)])
    assert left == 1 and list_clips(tmp_path) == []


def test_loop_redo_and_skip(tmp_path):
    queue = [("command", "aloud", "open mail app", 1), ("command", "mouthed", "open mail app", 1)]
    left = session(tmp_path, HOLD | {24: (DOWN, pygame.K_r), 26: (DOWN, pygame.K_s), 28: QUIT}, Mic(LOUD), queue)
    assert left == 2 and list_clips(tmp_path) == []


def test_quit_while_recording_saves_nothing(tmp_path):
    session(tmp_path, {1: (DOWN, pygame.K_SPACE), 20: QUIT}, Mic(QUIET), record.build_queue("idle"))
    assert list_clips(tmp_path) == []


def test_bad_names_rejected():
    for bad in ("../x", "Jack", "a" * 21, ""):
        with pytest.raises(SystemExit):
            record.main(["--participant", bad])


def test_browse_list_and_delete(tmp_path, monkeypatch, capsys):
    session(tmp_path, HOLD | {24: QUIT}, Mic(QUIET), [("command", "mouthed", "open mail app", 1)])
    [clip] = list_clips(tmp_path)
    browse.main(["--mode", "mouthed"], tmp_path)
    assert clip.id in capsys.readouterr().out
    browse.main(["play", clip.id], tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "")
    browse.main(["delete", clip.id], tmp_path)
    browse.main(["delete-session", "p1", "s1"], tmp_path)
    assert clip.path.exists()
    with pytest.raises(SystemExit):
        browse.main(["delete-session", "p1", ".."], tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    browse.main(["delete-session", "p1", "s1"], tmp_path)
    assert not (tmp_path / "p1" / "s1").exists()
