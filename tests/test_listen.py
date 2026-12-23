import numpy as np
import pytest

from silent_dive import listen

FACE, NOBODY = np.zeros((478, 2)), np.full((478, 2), np.nan)


class Camera:
    def __init__(self, opened=True, error=False):
        self.opened, self.error, self.released = opened, error, False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.error:
            raise OSError("boom")
        return True, np.full((4, 4, 3), (1, 2, 3), np.uint8)

    def release(self):
        self.released = True


def key(*states):
    """Plays the states, then stays at the last one."""
    states = list(states)
    return lambda: states.pop(0) if len(states) > 1 else states[0]


def tracker(*points):
    points = list(points)
    return lambda frame, t: points.pop(0) if len(points) > 1 else points[0]


def camera(*opened):
    """A listen.Camera whose real cameras are kept in .made; opened says how each opening goes."""
    made, states = [], list(opened or [True])
    out = listen.Camera(lambda: made.append(Camera(states.pop(0) if len(states) > 1 else states[0])) or made[-1])
    out.made = made
    return out


def test_hold_keeps_frames_from_the_first_face_and_the_camera_open():
    cam = camera()
    assert cam.ready()
    for _ in range(2):
        # not held at entry, one poll, press, three frames, release
        frames, times, points = listen.film(key(False, False, True, True, True, True, False), cam, tracker(NOBODY, FACE, NOBODY))
        assert len(frames) == len(times) == len(points) == 2 and times[0] == 0 and times[1] > 0
        assert frames[0][0, 0].tolist() == [3, 2, 1]  # RGB
    assert len(cam.made) == 1 and not cam.made[0].released
    cam.close()
    assert cam.made[0].released


def test_nothing_is_read_until_the_key_is_down():
    cam = camera()
    cam.ready()
    cam.made[0].error = True  # any read would raise
    with pytest.raises(StopIteration):
        listen.film(iter([False] * 5).__next__, cam, tracker(FACE))


@pytest.mark.parametrize("opened, face, says", [(True, NOBODY, "face"), (False, FACE, "camera")])
def test_no_picture_says_why(opened, face, says):
    shown = []
    assert listen.film(key(False, True, True, True, False), camera(opened), tracker(face), lambda *s: shown.append(s)) is None
    assert shown[-1][0] == "error" and says in shown[-1][1]


def test_a_refused_camera_is_opened_again_at_the_next_press():
    cam = camera(False, True)
    assert listen.film(key(True, False), cam, tracker(FACE)) is None
    assert listen.film(key(True, True, True, False), cam, tracker(FACE))


def test_a_camera_that_stops_is_opened_afresh(monkeypatch):
    monkeypatch.setattr(listen, "NO_PICTURE_SECONDS", 0.02)
    cam, shown = camera(), []
    cam.ready()
    cam.made[0].read = lambda: (False, None)
    before = iter([True])
    assert listen.film(lambda: next(before, not shown), cam, tracker(FACE), lambda *s: shown.append(s)) is None
    assert cam.made[0].released and "stopped" in shown[-1][1] and cam.ready() and len(cam.made) == 2


def test_stuck_key_ends_the_filming_and_waits_for_release(monkeypatch):
    monkeypatch.setattr(listen, "MAX_SECONDS", 0.05)
    states, before = [], iter([False])
    assert listen.film(lambda: next(before, True) and "wait" not in states, camera(), tracker(FACE),
                       lambda state, *_: states.append(state))
    assert states == ["go", "wait"]


def test_it_says_when_the_mouth_is_lost_and_when_it_is_back(monkeypatch):
    monkeypatch.setattr(listen, "UNSEEN_SECONDS", 0)
    states, bars = [], []
    frames, _, points = listen.film(key(True, True, True, True, True, True, False), camera(), tracker(NOBODY, FACE, NOBODY, NOBODY, FACE),
                                    lambda state, *_: states.append(state), bars.append)
    assert states == ["lost", "go", "lost", "go"]
    assert len(frames) == len(points) == 4 and bars == [0, 0]  # what is read is as before: all frames since the first face


def test_one_missed_frame_says_nothing():
    states = []
    listen.film(key(True, True, True, True, False), camera(), tracker(FACE, NOBODY, FACE), lambda state, *_: states.append(state))
    assert states == ["go"]


def test_bars_follow_the_lips():
    def mouth(gap):
        face = np.zeros((478, 2), np.float32)
        face[[13, 14, 78, 308]] = (.5, .5), (.5, .5 + gap), (.4, .5), (.6, .5)
        return listen.openness(face, 1000, 500)  # twice as wide as high: 0.2 across is 200, and so is 0.4 down

    assert mouth(0) == 0 and 0 < mouth(.04) < mouth(.1) < 1 and mouth(.4) == 1


def test_a_key_already_held_starts_at_once():
    """Holding it again while a list is up means: I am saying it again."""
    assert listen.film(key(True, True, True, False), camera(), tracker(FACE))


RIGHT_DOWN, LEFT_TOO, LEFT_ONLY = 0x80040, 0x80060, 0x80020  # flags with right Option, both, and only the left one down


@pytest.mark.parametrize("kind, keycode, flags, passed_on, held", [
    (12, 61, RIGHT_DOWN, False, True),
    (12, 61, LEFT_ONLY, False, False),  # right let go while left stays down
    (12, 58, LEFT_TOO, True, False),  # left Option belongs to the other apps
    (12, 55, 0x100008, True, False),  # Command too
])
def test_talk_key_takes_right_option_only(monkeypatch, kind, keycode, flags, passed_on, held):
    monkeypatch.setattr(listen._cg, "CGEventGetIntegerValueField", lambda e, f: keycode)
    monkeypatch.setattr(listen._cg, "CGEventGetFlags", lambda e: flags)
    key = listen.TalkKey()
    assert (key._event(None, kind, 7, None) == 7) is passed_on
    assert key.held() is held and key.presses == held
    key._event(None, kind, 7, None)
    assert key.presses == held  # still the same press


def test_talk_key_turns_itself_back_on(monkeypatch):
    calls = []
    monkeypatch.setattr(listen._cg, "CGEventTapEnable", lambda tap, on: calls.append(on))
    key = listen.TalkKey()
    key.down = True
    key._event(None, 0xFFFFFFFE, None, None)
    assert calls == [True] and not key.held()


def test_talk_key_without_permission_says_so(monkeypatch):
    monkeypatch.setattr(listen._cg, "CGEventTapCreate", lambda *_: None)
    with pytest.raises(RuntimeError, match="Accessibility"), listen.TalkKey():
        pass
