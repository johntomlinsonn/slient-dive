import json

import numpy as np
import pytest

from silent_dive import baseline
from silent_dive.clip import save_clip
from silent_dive.phrases import CLASSIFIER


def face(k, rng, n=30, fps=30.0):
    """Landmarks whose mouth motion depends on class k, at a random place, size and tilt."""
    t = np.arange(n) / fps
    pts = np.zeros((n, 478, 2))
    pts[:, baseline.EYES] = [[-0.5, 0], [0.5, 0]]
    ring = np.linspace(0, 2 * np.pi, len(baseline.LIPS), endpoint=False)
    move = np.sin(np.pi * t / t[-1])[:, None]
    a = 2 * np.pi * (0 if k is None else k) / len(CLASSIFIER)
    amp = 0 if k is None else 0.12
    pts[:, baseline.LIPS, 0] = (0.3 + amp * np.sin(a) * move) * np.cos(ring)
    pts[:, baseline.LIPS, 1] = 1.0 + (0.15 + amp * np.cos(a) * move) * np.sin(ring)
    pts[:, baseline.JAW] = [0, 1.5]
    pts += rng.normal(0, 0.003, pts.shape)
    return t, place(pts, rng.uniform(0.3, 0.7, 2), rng.uniform(0.15, 0.25), rng.uniform(-0.3, 0.3))


def place(pts, shift, scale, roll):
    rot = np.array([[np.cos(roll), -np.sin(roll)], [np.sin(roll), np.cos(roll)]])
    return pts @ rot.T * scale + shift


def test_features_ignore_position_scale_roll_and_aspect():
    t, pts = face(3, np.random.default_rng(0))
    moved = place(pts, np.array([0.1, -0.2]), 1.7, 0.4)
    np.testing.assert_allclose(baseline.features(moved, t), baseline.features(pts, t), atol=1e-5)
    wide = pts / [16 / 9, 1]  # the same face stored as 0..1 of a 16:9 frame
    np.testing.assert_allclose(baseline.features(wide, t, 16 / 9), baseline.features(pts, t), atol=1e-5)


def test_nan_gaps():
    t, pts = face(1, np.random.default_rng(0))
    full = baseline.features(pts, t)
    gappy = pts.copy()
    gappy[[0, 10, 11, 12, -1]] = np.nan
    x = baseline.features(gappy, t)
    assert x.shape == full.shape and np.isfinite(x).all()
    assert len(x) == 25  # 30 frames at 30 fps -> 25 fps
    assert baseline.features(np.full_like(pts, np.nan), t) is None


def add(root, rng, k, session, mode="mouthed", kind="classifier", phrase=None):
    t, pts = face(k, rng)
    meta = {"participant": "p1", "session": session, "mode": mode, "kind": kind,
            "phrase": CLASSIFIER[k] if phrase is None else phrase}
    return save_clip(np.zeros((len(t), 16, 16, 3), np.uint8), t, pts, meta, root=root)


def test_needs_two_sittings(tmp_path):
    add(tmp_path, np.random.default_rng(0), 0, "s1")
    with pytest.raises(SystemExit, match="2 sittings"):
        baseline.evaluate("p1", tmp_path)


def test_held_out_sitting(tmp_path, capsys):
    rng = np.random.default_rng(0)
    session = {}
    for s in ("s1", "s2"):
        for k in range(len(CLASSIFIER)):
            for _ in range(3):
                session[add(tmp_path, rng, k, s, kind="command").id] = s
        add(tmp_path, rng, None, s, kind="offlist", phrase="nobody told me about it")
        add(tmp_path, rng, None, s, mode="idle", kind="idle", phrase="")

    baseline.main(["--participant", "p1"], root=tmp_path, runs=tmp_path / "runs")
    result = json.loads((tmp_path / "runs" / "baseline-p1.json").read_text())

    assert result["top1"]["N"] == 60 and result["top1"]["rate"] > 0.8
    assert result["false_accept_offlist"]["N"] == result["false_accept_idle"]["N"] == 2
    assert sorted(f["held_out"] for f in result["folds"]) == ["s1", "s2"]
    for f in result["folds"]:
        assert {session[i] for i in f["test_ids"]} == {f["held_out"]}
        assert f["held_out"] not in {session[i] for i in f["train_ids"]}  # KeyError if a negative was trained on
    assert "top1" in capsys.readouterr().out
