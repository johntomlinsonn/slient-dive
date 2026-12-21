import json

import numpy as np
import pytest

from silent_dive.clip import list_clips, save_clip
from silent_dive.phrases import ALLOWED, CLASSIFIER, COMMANDS, FOLDS, OFF_LIST

META = dict(phrase="open safari", mode="mouthed", kind="command", participant="p1", session="s1", take=1)


def test_round_trip_and_filter(tmp_path):
    frames = np.zeros((10, 64, 81, 3), np.uint8)  # odd width on purpose
    points = np.full((10, 478, 2), 0.5, np.float32)
    points[3:] = np.nan
    c = save_clip(frames, np.arange(10) / 30, points, META, audio=np.zeros(160), rate=16000, root=tmp_path)
    assert c.frames().shape == (10, 64, 80, 3)
    assert c.tracked == pytest.approx(0.3)
    assert {f.name for f in c.path.iterdir()} == {"video.mp4", "audio.wav", "landmarks.npz", "meta.json"}
    assert [x.id for x in list_clips(tmp_path, mode="mouthed")] == [c.id]
    assert list_clips(tmp_path, mode="aloud") == []
    c.delete()
    assert list_clips(tmp_path) == []


def test_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        save_clip(np.zeros((1, 2, 2, 3), np.uint8), [0], np.zeros((1, 478, 2)), META | {"mode": "x"}, root=tmp_path)


def test_phrase_lists():
    assert len(COMMANDS) == 50 and len(ALLOWED) == 100 and len(set(ALLOWED)) == 100
    assert len(OFF_LIST) == 10 and not set(OFF_LIST) & set(ALLOWED)
    assert len(CLASSIFIER) == 10 and set(CLASSIFIER) <= set(ALLOWED)
    assert all(len(f) == 10 for f in FOLDS)
