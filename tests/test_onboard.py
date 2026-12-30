"""CPU unit tests for `silent_dive.onboard` and `--kind onboard` recording queue."""

from __future__ import annotations

import random
import statistics
from contextlib import contextmanager

import pytest

from silent_dive import clip, onboard, record
from silent_dive.phrases import ALLOWED, CLASSIFIER, COMMANDS, OFF_LIST
from silent_dive.requests import REQUESTS
from silent_dive.train_requests import TRAIN_REQUESTS


def test_g2p_zero_oov_across_all_repo_lists():
    all_phrases = [*COMMANDS, *ALLOWED, *OFF_LIST, *CLASSIFIER, *REQUESTS, *TRAIN_REQUESTS, *onboard.UNIVERSAL_ONBOARDING_25]
    all_words = sorted({w for p in all_phrases for w in onboard.tokenize_words(p)})
    oov = [w for w in all_words if w not in onboard.LEXICON]
    assert oov == [], f"Unexpected OOV words in repo lists: {oov}"

    # Every phoneme in LEXICON maps cleanly to one of the 14 visemes
    for w in all_words:
        phones = onboard.word_to_phonemes(w)
        assert phones and all(p in onboard.PHONEME_SET for p in phones)
        vis = [onboard.phoneme_to_viseme(p) for p in phones]
        assert all(v in onboard.VISEME_SET for v in vis)

    # Stress-stripped alias & collapse_repeats behavior
    assert onboard.phoneme_to_viseme("IY1") == "FRONT"
    assert onboard.phoneme_to_viseme("H") == "KG"
    vis_raw = onboard.phrase_to_visemes("open mail app", collapse_repeats=False)
    vis_col = onboard.phrase_to_visemes("open mail app", collapse_repeats=True)
    assert len(vis_col) <= len(vis_raw)
    assert all(a != b for a, b in zip(vis_col, vis_col[1:]))
    assert onboard.phrase_to_viseme_bigrams("open mail app") == list(zip(vis_raw, vis_raw[1:]))

    # Rule-based fallback covers unseen words with valid 39-ARPAbet phonemes
    for unseen in ("whistleblower", "sunflower", "photographs", "knighthood"):
        ph = onboard.word_to_phonemes(unseen)
        assert ph and all(p in onboard.PHONEME_SET for p in ph)


def test_universal_onboarding_20_and_25_coverage():
    assert len(onboard.UNIVERSAL_ONBOARDING_20) == 20
    assert len(onboard.UNIVERSAL_ONBOARDING_25) == 25
    assert onboard.UNIVERSAL_ONBOARDING_20 == onboard.UNIVERSAL_ONBOARDING_25[:20]
    assert len(set(onboard.UNIVERSAL_ONBOARDING_25)) == 25

    for script in (onboard.UNIVERSAL_ONBOARDING_20, onboard.UNIVERSAL_ONBOARDING_25):
        rc = onboard.coverage_report(script, COMMANDS)
        rr = onboard.coverage_report(script, REQUESTS)
        assert rc["visemes_covered"] == len(onboard.VISEME_CLASSES) == 14
        assert rc["viseme_coverage_14"] == 1.0
        assert rc["missing_visemes"] == []
        assert rc["phonemes_covered"] == len(onboard.PHONEMES_39) == 39
        assert rc["phoneme_coverage_39"] == 1.0
        assert rc["missing_phonemes"] == []
        assert rc["target_viseme_bigram_coverage"] >= 0.95
        assert rr["target_viseme_bigram_coverage"] >= 0.94

    # 20-sentence onboarding script fits comfortably under 1 min active mouthing (~43.3s)
    r20 = onboard.coverage_report(onboard.UNIVERSAL_ONBOARDING_20, COMMANDS)
    assert 35.0 <= r20["estimated_active_mouthing_seconds"] <= 50.0
    assert onboard.estimate_mouthing_seconds("") == 0.0
    assert onboard.estimate_mouthing_seconds("one two") < onboard.estimate_mouthing_seconds("one two three four")


def test_check_onboard_list_zero_near_copies_and_catches_violations():
    assert onboard.check_onboard_list() == []
    assert onboard.check_onboard_list(onboard.UNIVERSAL_ONBOARDING_20) == []

    # Catches an external near-copy of a command or request
    assert onboard.check_onboard_list([COMMANDS[0]]) != []
    assert onboard.check_onboard_list([REQUESTS[0]]) != []

    # Catches an internal pairwise near-copy
    p = onboard.UNIVERSAL_ONBOARDING_20[0]
    assert onboard.check_onboard_list([p, p + " today"]) != []


def test_submodular_select_phrases_beats_random_and_edge_cases():
    assert onboard.submodular_select_phrases([], 5) == []
    assert onboard.submodular_select_phrases(TRAIN_REQUESTS, 0) == []
    assert len(onboard.submodular_select_phrases(["alpha beta", "alpha beta"], 5)) == 1

    sel = onboard.submodular_select_phrases(TRAIN_REQUESTS, 20)
    durs = {p: onboard.estimate_mouthing_seconds(p) for p in TRAIN_REQUESTS}
    sel_dur = onboard.submodular_select_phrases(TRAIN_REQUESTS, 20, durations=durs)
    assert len(sel) == 20 and len(set(sel)) == 20
    assert len(sel_dur) == 20 and len(set(sel_dur)) == 20

    sub_req = onboard.coverage_report(sel, REQUESTS)
    sub_cmd = onboard.coverage_report(sel, COMMANDS)
    dur_req = onboard.coverage_report(sel_dur, REQUESTS)

    rng = random.Random(42)
    rnd_req_bg, rnd_cmd_bg, rnd_ph = [], [], []
    for _ in range(50):
        sample = rng.sample(TRAIN_REQUESTS, 20)
        rr = onboard.coverage_report(sample, REQUESTS)
        rc = onboard.coverage_report(sample, COMMANDS)
        rnd_req_bg.append(rr["target_viseme_bigram_coverage"])
        rnd_cmd_bg.append(rc["target_viseme_bigram_coverage"])
        rnd_ph.append(rr["phoneme_coverage_39"])

    assert sub_req["target_viseme_bigram_coverage"] > statistics.mean(rnd_req_bg)
    assert sub_cmd["target_viseme_bigram_coverage"] > statistics.mean(rnd_cmd_bg)
    assert sub_req["selected_unique_viseme_bigrams"] > statistics.mean(
        onboard.coverage_report(rng.sample(TRAIN_REQUESTS, 20), REQUESTS)["selected_unique_viseme_bigrams"]
        for _ in range(30)
    )
    assert dur_req["target_viseme_bigram_coverage"] > statistics.mean(rnd_req_bg)
    assert dur_req["estimated_active_mouthing_seconds"] <= sub_req["estimated_active_mouthing_seconds"]

    # On shorter command phrases (40 -> 20), submodular beats random on both viseme bigrams and phonemes
    cmd_pool = COMMANDS[:40]
    cmd_sel = onboard.submodular_select_phrases(cmd_pool, 20)
    cmd_sub = onboard.coverage_report(cmd_sel, COMMANDS[40:])
    cmd_rnd_bg, cmd_rnd_ph = [], []
    for _ in range(50):
        r_rep = onboard.coverage_report(rng.sample(cmd_pool, 20), COMMANDS[40:])
        cmd_rnd_bg.append(r_rep["target_viseme_bigram_coverage"])
        cmd_rnd_ph.append(r_rep["phoneme_coverage_39"])
    assert cmd_sub["target_viseme_bigram_coverage"] > statistics.mean(cmd_rnd_bg)
    assert cmd_sub["phoneme_coverage_39"] >= statistics.mean(cmd_rnd_ph)


def test_record_build_queue_onboard_and_tuning_stays_enabled(monkeypatch, tmp_path):
    assert "onboard" in clip.KINDS

    q = record.build_queue("onboard")
    assert q == [("onboard", "mouthed", p, 1) for p in onboard.UNIVERSAL_ONBOARDING_20]
    assert q == record.build_queue("onboard")
    assert "onboard" not in {item[0] for item in record.build_queue("all")}

    # --part is rejected for --kind onboard
    with pytest.raises(SystemExit):
        record.main(["--participant", "p1", "--kind", "onboard", "--part", "1"])

    # Recorder.tune() stays enabled for --kind onboard (no_tuning == False)
    made = []

    class StopServer:
        def serve_forever(self):
            raise KeyboardInterrupt

    @contextmanager
    def fake_tracker():
        yield None

    monkeypatch.setattr("silent_dive.track.Tracker", fake_tracker)
    monkeypatch.setattr(record, "RUNS", tmp_path)
    monkeypatch.setattr(record, "list_clips", lambda **_: [])
    monkeypatch.setattr(record, "make_server", lambda recorder, *_: made.append(recorder) or StopServer())
    record.main(["--participant", "p1", "--kind", "onboard"])

    assert len(made) == 1
    assert len(made[0].queue) == 20
    assert made[0].no_tuning is False
    assert made[0].state()["can_tune"] is True
