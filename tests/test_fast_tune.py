"""Unit tests for `silent_dive.fast_tune` (Task 1 fast onboarding & Task 2 frontier full trainer)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from silent_dive import fast_tune, record, tune
from silent_dive.models import map_autoavsr_state_dict
from test_tune_opt import CountingClip, SyntheticModel


def test_train_fast_onboard_updates_weights_and_merges_cleanly():
    model = SyntheticModel("chaplin", seed=11)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    clips = [
        CountingClip("o1", "open mail app", mode="mouthed", kind="onboard", frames=16, seed=1),
        CountingClip("o2", "close this tab", mode="mouthed", kind="onboard", frames=18, seed=2),
        CountingClip("o3", "scroll down a page", mode="mouthed", kind="onboard", frames=20, seed=3),
    ]
    tuned = fast_tune.train_fast_onboard(
        model, start, clips, is_auto=False, epochs=2, n_views=2, batch_size=2, seed=0, device="cpu"
    )
    # 100% standard base state dict keys (zero lingering LoRA wrapper keys)
    assert all("lora_" not in k and ".base." not in k for k in tuned)
    assert set(tuned).issubset(set(start))
    # Frontend & decoder.embed stayed excluded
    assert all(not k.startswith(("encoder.frontend.", "frontend.", "decoder.embed.")) for k in tuned)
    assert all(torch.isfinite(v).all() for v in tuned.values())
    assert any(not torch.allclose(tuned[k], start[k]) for k in tuned)
    # Loading back into base model succeeds cleanly
    model.model.load_state_dict(start | tuned, strict=True)


def test_train_frontier_full_runs_with_lwf_and_two_stage_and_merges():
    model = SyntheticModel("chaplin", seed=12)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    clips = [
        CountingClip("a1", "open mail app", mode="aloud", kind="command", frames=16, seed=1),
        CountingClip("m1", "open mail app", mode="mouthed", kind="command", frames=16, seed=2),
        CountingClip("a2", "close this tab", mode="aloud", kind="command", frames=18, seed=3),
        CountingClip("m2", "close this tab", mode="mouthed", kind="command", frames=18, seed=4),
    ]
    tuned = fast_tune.train_frontier_full(
        model, start, clips, is_auto=True, epochs=2, n_views=2, batch_size=2, seed=0, device="cpu"
    )
    assert all("lora_" not in k for k in tuned)
    assert set(tuned).issubset(set(start))
    assert all(torch.isfinite(v).all() for v in tuned.values())
    assert any(not torch.allclose(tuned[k], start[k]) for k in tuned)
    model.model.load_state_dict(start | tuned, strict=True)


def test_autoavsr_key_roundtrip_mapping():
    chap_style = {
        "encoder.frontend.trunk.layer4.0.conv1.weight": torch.ones(2, 2),
        "encoder.embed.0.weight": torch.ones(3, 2),
        "encoder.encoders.0.norm_mha.weight": torch.ones(3),
    }
    native = fast_tune._extract_autoavsr_key_mapping(chap_style)
    assert "frontend.trunk.layer4.0.conv1.weight" in native
    assert "proj_encoder.weight" in native
    assert "encoder.encoders.0.norm_mha.weight" in native
    roundtrip = map_autoavsr_state_dict(native)
    assert set(roundtrip) == set(chap_style)


def test_onboard_kind_is_trained_and_recorder_triggers_fast_tune(tmp_path, monkeypatch):
    assert "onboard" in tune.TRAINED_KINDS
    q = record.build_queue("onboard")
    assert len(q) == 20
    assert all(item[0] == "onboard" and item[1] == "mouthed" for item in q)

    rec = record.Recorder(q, "p1", "test-sess", root=tmp_path)
    rec.log = tmp_path / "tune.log"
    seen_cmd = []

    class FakeProc:
        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        seen_cmd.extend(cmd)
        return FakeProc()

    monkeypatch.setattr(record.subprocess, "Popen", fake_popen)
    msg = rec.tune(b"")
    assert msg == "Tuning started."
    assert "--fast" in seen_cmd


def test_tune_personal_fast_writes_compatible_outputs(tmp_path, monkeypatch):
    clips = [
        CountingClip(f"onb-{i}", f"phrase {i} test words", mode="mouthed", kind="onboard", frames=16, seed=i)
        for i in range(4)
    ]
    monkeypatch.setattr(fast_tune, "list_clips", lambda root, participant: clips)
    monkeypatch.setattr(fast_tune, "DEVICE", "cpu")
    monkeypatch.setattr(fast_tune, "Chaplin", lambda dev="cpu": SyntheticModel("chaplin", seed=1))
    monkeypatch.setattr(fast_tune, "load_autoavsr_in_chaplin", lambda w=None, device="cpu": SyntheticModel("chaplin", seed=2))
    # Point WEIGHTS to a dir with dummy auto_avsr.pth so helper branch runs
    wdir = tmp_path / "weights"
    wdir.mkdir()
    (wdir / "auto_avsr.pth").write_bytes(b"")
    monkeypatch.setattr(fast_tune, "WEIGHTS", wdir)
    # Use 1 epoch for fast test
    real_fast = fast_tune.train_fast_onboard
    monkeypatch.setattr(
        fast_tune,
        "train_fast_onboard",
        lambda m, s, c, **kw: real_fast(m, s, c, **{**kw, "epochs": 1, "n_views": 2, "batch_size": 2, "device": "cpu"}),
    )

    out_dir = tmp_path / "runs"
    summary = fast_tune.tune_personal_fast("p9", tmp_path, out_dir=out_dir)
    assert summary["mode"] == "fast"
    assert summary["clips"] == 4
    assert (out_dir / "tuned-p9.pth").exists()
    assert (out_dir / "tuned-p9-helper.pth").exists()
    meta = json.loads((out_dir / "tuned-p9.json").read_text())
    assert meta["mode"] == "fast"
    assert meta["threshold"] == fast_tune.DEFAULT_THRESHOLD

    # Tagged output coexists cleanly and respects max_fast_clips submodular cap
    tagged = fast_tune.tune_personal_fast("p9", tmp_path, out_dir=out_dir, tag="fast", max_fast_clips=2)
    assert tagged["clips"] == 2
    assert tagged["tag"] == "fast"
    assert (out_dir / "tuned-p9-fast.pth").exists()
    assert (out_dir / "tuned-p9-fast-helper.pth").exists()
    assert (out_dir / "tuned-p9-fast.json").exists()
