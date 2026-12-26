"""Unit tests for `silent_dive.onboard_lab` (Website 1: Onboarding Studio & Website 2: p1/p2 Best Weights Tester)."""

from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import torch

from silent_dive import onboard_lab
from silent_dive.onboard import UNIVERSAL_ONBOARDING_20


class FakeSlot:
    def __init__(self):
        self.loaded_id = None
        self.calls = []

    def load(self, spec):
        self.loaded_id = spec["id"]

    def decode_crops(self, crops, *, beam_size=15, use_gnmt=True, use_llm=False, full_tta=True):
        self.calls.append((self.loaded_id, len(crops), beam_size, use_gnmt, use_llm))
        text = "open mail app" if self.loaded_id != "untuned" else "open map"
        return {
            "model_id": self.loaded_id,
            "text": text,
            "raw_text": text,
            "gnmt_text": text,
            "llm_text": "",
            "chaplin": text,
            "auto_avsr": text,
            "nbest": [text],
            "top_commands": ["open mail app"],
            "sure": True,
            "seconds": 0.2,
        }


def test_eval_prompts_disjoint_from_onboarding_script():
    onb_set = {p.lower() for p in UNIVERSAL_ONBOARDING_20}
    for p in onboard_lab.ONBOARD_EVAL_PROMPTS:
        assert p.lower() not in onb_set


def test_score_phrase_exact_and_partial():
    assert onboard_lab.score_phrase("open mail app", "open mail app")["word_accuracy"] == 100.0
    partial = onboard_lab.score_phrase("open mail app", "open map")
    assert partial["edits"] == 2
    assert partial["ref_words"] == 3
    assert abs(partial["word_accuracy"] - 33.3) < 0.2


def test_discover_models_prioritizes_frontier_then_fast_then_baseline(tmp_path):
    runs = tmp_path / "runs"
    lab = runs / "lab"
    runs.mkdir()
    lab.mkdir()
    for name, folder, meta in [
        ("tuned-p1", runs, {"threshold": -3.0}),
        ("tuned-p2", runs, {"threshold": -3.0}),
        ("tuned-p1-fast", lab, {"mode": "fast", "tag": "fast", "clips": 30, "total_s": 25.0}),
        ("tuned-p1-frontier", lab, {"mode": "full", "tag": "frontier", "clips": 300, "total_s": 300.0}),
        ("tuned-p2-frontier", lab, {"mode": "full", "tag": "frontier", "clips": 200, "total_s": 180.0}),
    ]:
        torch.save({}, folder / f"{name}.pth")
        torch.save({}, folder / f"{name}-helper.pth")
        (folder / f"{name}.json").write_text(json.dumps(meta))

    models = onboard_lab.discover_models("p1", runs_dir=runs, lab_dir=lab)
    ids = [m["id"] for m in models]
    assert ids[0] == "lab:p1-frontier"
    assert ids[1] == "lab:p2-frontier"
    assert "lab:p1-fast" in ids
    assert ids[-1] == "untuned"


def test_app_ab_compare_with_explicit_models_and_reference_scoring(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    lab = runs / "lab"
    runs.mkdir()
    lab.mkdir()
    torch.save({}, lab / "tuned-p2-frontier.pth")
    (lab / "tuned-p2-frontier.json").write_text(json.dumps({"mode": "full", "tag": "frontier", "clips": 200}))

    slot = FakeSlot()
    app = onboard_lab.OnboardLabApp("p1", root=tmp_path / "rec", runs_dir=runs, lab_dir=lab, slot=slot)
    monkeypatch.setattr(onboard_lab, "decode", lambda b: (np.zeros((25, 96, 96, 3), np.uint8), np.linspace(0, 1.0, 25)))
    monkeypatch.setattr(onboard_lab, "mouth", lambda f, t: np.zeros((25, 96, 96), np.uint8))

    out = app.read_video(
        b"fakevideo",
        active_model_id="lab:p2-frontier",
        compare_model_id="untuned",
        reference="open mail app",
        compare=True,
    )
    assert out["primary"]["model_id"] == "lab:p2-frontier"
    assert out["primary"]["score"]["word_accuracy"] == 100.0
    assert out["compare"]["model_id"] == "untuned"
    assert out["compare"]["score"]["word_accuracy"] < 100.0
    assert slot.loaded_id == "lab:p2-frontier"


def test_profile_switch_and_p2_soup_tune_trigger(tmp_path, monkeypatch):
    app = onboard_lab.OnboardLabApp("p1", root=tmp_path / "rec", runs_dir=tmp_path / "runs", lab_dir=tmp_path / "lab", slot=FakeSlot())
    st = app.set_onboard_profile("guest-1")
    assert st["onboard_participant"] == "guest-1"

    seen = []

    class FakeProc:
        returncode = None
        def poll(self):
            return None

    monkeypatch.setattr(onboard_lab.subprocess, "Popen", lambda cmd, **kw: (seen.extend(cmd), FakeProc())[1])
    st2 = app.start_tune("frontier_full", participant="p2", soup_seeds=2)
    assert st2["tuning"] is True
    assert "--participant" in seen and "p2" in seen
    assert "--soup-seeds" in seen and "2" in seen
    assert "--tag" in seen and "frontier" in seen
    assert app.tune_target_model == "lab:p2-frontier"


def test_both_http_websites_serve_distinct_pages_and_shared_state(tmp_path, monkeypatch):
    app = onboard_lab.OnboardLabApp("p1", root=tmp_path / "rec", runs_dir=tmp_path / "runs", lab_dir=tmp_path / "lab", slot=FakeSlot())
    monkeypatch.setattr(onboard_lab, "_check_lms_model", lambda *a, **k: False)
    srv1 = onboard_lab.make_server(app, tracker=lambda f, ts: np.zeros((478, 2)), port=0, default_page="onboard_lab.html")
    srv2 = onboard_lab.make_server(app, tracker=lambda f, ts: np.zeros((478, 2)), port=0, default_page="models_lab.html")
    p1, p2 = srv1.server_address[1], srv2.server_address[1]
    t1 = threading.Thread(target=srv1.serve_forever, daemon=True)
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{p1}/", timeout=5) as r:
            html1 = r.read().decode()
        assert "Website 1" in html1 and "Onboarding" in html1

        with urllib.request.urlopen(f"http://127.0.0.1:{p2}/", timeout=5) as r:
            html2 = r.read().decode()
        assert "Website 2" in html2 and "p1" in html2 and "p2" in html2

        with urllib.request.urlopen(f"http://127.0.0.1:{p2}/state", timeout=5) as r:
            st = json.loads(r.read().decode())
        assert len(st["onboard_eval_prompts"]) == 10
        assert len(st["models_test_prompts"]) == 10
    finally:
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()
