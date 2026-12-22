"""Step 3 pair-cv: verdict, gain ranges, results text, split use, resume, record layout. Stand-in clips and fakes only:
no video, no weights, no models, no GPU."""
import contextlib
import json
import random
from collections import defaultdict
from concurrent.futures import Future
from pathlib import Path

import pytest
import torch

from silent_dive import pair_cv, pooled
from silent_dive.phrases import COMMANDS
from silent_dive.score import ALLOWED


class Fake:
    """Just what pair_cv and pooled read from a Clip: .meta, .id and .mouth()."""

    def __init__(self, phrase, kind="command", mode="mouthed", who="p1", take=1):
        self.meta = dict(phrase=phrase, kind=kind, mode=mode, participant=who, take=take)
        self.id = f"{who}-{phrase}-{kind}-{mode}-{take}"

    def mouth(self):
        return "crops-" + self.id


def everyone(who, takes=2):
    return [Fake(p, mode=m, who=who, take=t) for p in COMMANDS for m in ("aloud", "mouthed") for t in range(takes)]


# (1) verdict

def acc(chaplin, together):
    """chaplin, together: per-person lists, in the order p1, p2."""
    return {**{f"chaplin-p{i + 1}": a for i, a in enumerate(chaplin)},
            **{f"together-p{i + 1}": a for i, a in enumerate(together)}}


def v(g1, g2):
    return pair_cv.verdict(acc([0.5, 0.5], [0.5 + g1 / 100, 0.5 + g2 / 100]), ["p1", "p2"])


def test_limit_is_three_points_and_shared_with_pooled():
    assert pair_cv.MIN_GAIN == 3.0
    assert pooled.MIN_GAIN == 3.0


@pytest.mark.parametrize("gain,word", [(2.9, "FAIL"), (3.0, "PASS"), (3.1, "PASS")])
def test_mean_gain_boundary(gain, word):
    assert v(gain, gain).startswith(f"Check 1: {word}.")


def test_one_person_at_minus_a_tenth_fails_despite_big_mean():
    assert v(10.0, -0.1).startswith("Check 1: FAIL.")


def test_mean_reaches_limit_with_one_person_flat():
    assert v(6.0, 0.0).startswith("Check 1: PASS.")


def test_no_gain_and_losses_fail():
    assert v(0, 0).startswith("Check 1: FAIL.")
    assert v(-5, -5).startswith("Check 1: FAIL.")


def test_verdict_uses_together_minus_chaplin_not_the_other_way():
    out = pair_cv.verdict(acc([0.9, 0.9], [0.5, 0.5]), ["p1", "p2"])
    assert out.startswith("Check 1: FAIL.") and "-40.0" in out


def test_verdict_works_for_one_person():
    assert pair_cv.verdict(acc([0.5], [0.54]), ["p1"]).startswith("Check 1: PASS.")


@pytest.mark.parametrize("missing", ["chaplin-p1", "chaplin-p2", "together-p1", "together-p2"])
def test_missing_keys_give_not_run(missing):
    a = acc([0.5, 0.5], [0.9, 0.9])
    del a[missing]
    assert "NOT RUN" in pair_cv.verdict(a, ["p1", "p2"])


def test_empty_scores_give_not_run():
    assert "NOT RUN" in pair_cv.verdict({}, ["p1", "p2"])


def test_verdict_property_matches_rule():
    rng = random.Random(3)
    for _ in range(300):
        a1, a2, b1, b2 = (rng.random() for _ in range(4))
        g1, g2 = 100 * (b1 - a1), 100 * (b2 - a2)
        if abs((g1 + g2) / 2 - 3.0) < 1e-4 or abs(min(g1, g2)) < 1e-4:
            continue
        want = "PASS" if (g1 + g2) / 2 >= 3.0 and min(g1, g2) >= 0 else "FAIL"
        assert pair_cv.verdict(acc([a1, a2], [b1, b2]), ["p1", "p2"]).startswith("Check 1: " + want)


# (2) gain_ranges and results, on a small hand-made set

PHRASES = ["open mail app", "close this tab", "scroll down", "go back"]


def small(chaplin_texts, together_texts, who="p1"):
    clips = {who: [Fake(p, who=who) for p in PHRASES]}
    ids = [c.id for c in clips[who]]

    def recs(texts, ordered):
        out = {}
        for c, t in zip(clips[who], texts):
            out[c.id] = {"text": t, "seconds": 1.0}
            if ordered:
                out[c.id]["order"] = [c.meta["phrase"], "x", "y", "z"]
                out[c.id]["ranked"] = [[c.meta["phrase"], 0.0]]
        return out

    records = {f"chaplin-{who}": recs(chaplin_texts, True), f"together-{who}": recs(together_texts, True),
               f"auto_avsr-{who}": recs(chaplin_texts, False)}
    counts = {f"{s}-{who}": {0: "10", 1: "10"} for s in pair_cv.SYSTEMS}
    assert ids
    return clips, records, counts


def test_gain_ranges_hand_worked_gain():
    # Chaplin gets every word wrong in 2 of 4 two/three-word phrases, together gets all right: gain is positive and large.
    clips, records, _ = small(["", "", "scroll down", "go back"], PHRASES)
    text = pair_cv.gain_ranges(clips, records)
    # words: open mail app (3) + close this tab (3) of 10 words missing in chaplin => +60.0 points
    assert "mean +60.0" in text and "p1 +60.0" in text
    assert "Paired bootstrap" in text


def test_gain_ranges_zero_when_identical():
    clips, records, _ = small(PHRASES, PHRASES)
    assert "mean +0.0 (+0.0 to +0.0)" in pair_cv.gain_ranges(clips, records)


def test_results_text_has_both_checks_and_pass_count():
    clips, records, counts = small(["", "", "scroll down", "go back"], PHRASES)
    text = pair_cv.results(clips, records, counts, ["note line"], 20, 20)
    assert "Check 1: PASS." in text
    assert "Check 2: PASS, 20 training sets checked: no test phrase in any of them." in text
    assert "note line" in text and "SMOKE" not in text
    for s in pair_cv.SYSTEMS:
        assert f"| p1 | {s} |" in text


@pytest.mark.parametrize("checked,expected", [(19, 20), (21, 20), (0, 20)])
def test_check_2_fails_when_count_differs(checked, expected):
    clips, records, counts = small(PHRASES, PHRASES)
    text = pair_cv.results(clips, records, counts, [], checked, expected)
    assert f"Check 2: FAIL, {checked} training sets checked, {expected} expected." in text
    assert "Check 2: PASS" not in text


def test_smoke_flag_marks_check_1_as_not_counting():
    clips, records, counts = small(PHRASES, PHRASES)
    assert "SMOKE RUN, does not count: Check 1:" in pair_cv.results(clips, records, counts, [], 20, 20, smoke=True)
    assert "SMOKE RUN" not in pair_cv.results(clips, records, counts, [], 20, 20)


def test_auto_avsr_has_no_rank_columns_but_chaplin_and_together_do():
    clips, records, counts = small(PHRASES, PHRASES)
    rows = {r.split("|")[2].strip(): r for r in pair_cv.results(clips, records, counts, [], 20, 20).splitlines()
            if r.startswith("| p1 |")}
    assert "100% (4/4" in rows["chaplin"] and "100% (4/4" in rows["together"]
    assert [c.strip() for c in rows["auto_avsr"].split("|")[5:7]] == ["-", "-"]


def test_results_words_right_matches_hand_count():
    clips, records, counts = small(["", "", "scroll down", "go back"], PHRASES)
    rows = {r.split("|")[2].strip(): r for r in pair_cv.results(clips, records, counts, [], 20, 20).splitlines()
            if r.startswith("| p1 |")}
    assert "**40.0%**" in rows["chaplin"]  # 4 of 10 words
    assert "**100.0%**" in rows["together"]


# (3) the split, as pair_cv uses it

def test_pair_cv_uses_pooleds_split_objects():
    assert pair_cv.split is pooled.split and pair_cv.check_split is pooled.check_split and pair_cv.target is pooled.target


@pytest.mark.parametrize("fold", range(5))
def test_no_test_phrase_in_either_models_training_set(fold):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    others = [c for cs in clips.values() for c in pair_cv.split(cs, fold)[1]]
    for who, cs in clips.items():
        fit, test = pair_cv.split(cs, fold)
        assert test and fit
        pair_cv.check_split(fit, others)  # what run_fold calls for the auto_avsr training set
        assert {c.meta["phrase"] for c in fit}.isdisjoint(c.meta["phrase"] for c in others)
        assert {c.meta["phrase"] for c in pair_cv.target(test)}


class Done:
    """A finished future-like job."""

    def __init__(self, value):
        self.value = value

    def submit(self, fn, *args):
        f = Future()
        f.set_result(fn(*args))
        return f

    def done(self):
        return True

    def result(self):
        return self.value


def bare_trainer(clips, seed, tmp, folder):
    """A Trainer without Chaplin: __init__ would load the model."""
    t = object.__new__(pair_cv.Trainer)
    t.clips, t.seed, t.tmp, t.folder = clips, seed, tmp, folder
    t.settings = pooled.settings_of(clips, seed)
    t.records, t.counts, t.checked, t.waiting, t.gpu_gb = defaultdict(dict), defaultdict(dict), defaultdict(int), [], 0.0
    return t


def test_run_fold_checks_two_trainings_per_person_and_never_trains_on_a_test_phrase(monkeypatch, tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    trained, submitted = [], []
    t = bare_trainer(clips, 0, tmp_path, tmp_path)
    t.readers = Done(None)
    t.tuner = Done(None)
    t.tuner.submit = lambda fn, fit, seed, path: (trained.append(("auto_avsr", fit)), Done((1.0, 0.0)))[1]
    monkeypatch.setattr(pair_cv, "_tune_helper", lambda *a: None)
    monkeypatch.setattr(pair_cv.Trainer, "train", lambda self, label, fold, fit, first=None:
                        (pooled.check_split(fit, [c for cs in self.clips.values() for c in pooled.split(cs, fold)[1]]),
                         trained.append(("chaplin", fit)), self.checked.__setitem__(fold, self.checked[fold] + 1), {})[-1])
    monkeypatch.setattr(torch, "save", lambda obj, path: None)
    t.readers = type("R", (), {"submit": lambda self, fn, *a: (submitted.append(a), Done({}))[1]})()
    t.collect = lambda wait: None
    t.run_fold(2)
    assert t.checked[2] == 4  # 2 models x 2 people, for one fold
    assert [m for m, _ in trained] == ["chaplin", "auto_avsr", "chaplin", "auto_avsr"]
    test_phrases = {c.meta["phrase"] for cs in clips.values() for c in pooled.split(cs, 2)[1]}
    for _, fit in trained:
        assert test_phrases.isdisjoint(c.meta["phrase"] for c in fit)
    for a in submitted:  # (weights..., clips to read, commands): read only mouthed commands of the held-out fold
        assert {c.meta["phrase"] for c in a[2]} <= test_phrases
        assert all(c.meta["mode"] == "mouthed" for c in a[2])


# (4) resume and settings

def fake_saved(trainer, folds):
    """Write what a finished run of those folds would have saved."""
    for who, cs in trainer.clips.items():
        for fold in folds:
            test = pooled.target(pooled.split(cs, fold)[1])
            for s in pair_cv.SYSTEMS:
                trainer.records[f"{s}-{who}"] |= {c.id: {"text": c.meta["phrase"], "seconds": 1.0} for c in test}
                trainer.counts[f"{s}-{who}"][fold] = "7"
            trainer.checked[fold] += 2
    for s in pair_cv.systems_of(pair_cv.SYSTEMS, list(trainer.clips)):
        trainer.save(s)


def test_resume_returns_only_folds_finished_for_everyone(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    first = bare_trainer(clips, 0, tmp_path, tmp_path)
    fake_saved(first, [0, 1])
    second = bare_trainer(clips, 0, tmp_path, tmp_path)
    assert second.resume(range(5)) == [0, 1]
    assert second.checked[0] >= 4 and second.counts["together-p1"][0] == "7"
    assert set(second.records["chaplin-p2"]) == {c.id for f in (0, 1) for c in pooled.target(pooled.split(clips["p2"], f)[1])}


def test_resume_with_nothing_saved_returns_no_folds(tmp_path):
    t = bare_trainer({"p1": everyone("p1")}, 0, tmp_path, tmp_path)
    assert t.resume(range(5)) == []


def test_resume_redoes_a_fold_one_system_is_missing(tmp_path):
    clips = {"p1": everyone("p1")}
    first = bare_trainer(clips, 0, tmp_path, tmp_path)
    fake_saved(first, [0])
    (tmp_path / "auto_avsr-p1.json").unlink()
    assert bare_trainer(clips, 0, tmp_path, tmp_path).resume(range(5)) == []


def test_resume_refuses_a_different_seed(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    fake_saved(bare_trainer(clips, 0, tmp_path, tmp_path), [0])
    with pytest.raises(SystemExit, match="Cannot resume"):
        bare_trainer(clips, 1, tmp_path, tmp_path).resume(range(5))


def test_resume_refuses_other_clips_or_epochs(tmp_path, monkeypatch):
    clips = {"p1": everyone("p1")}
    fake_saved(bare_trainer(clips, 0, tmp_path, tmp_path), [0])
    with pytest.raises(SystemExit, match="Cannot resume"):
        bare_trainer({"p1": everyone("p1")[:-1]}, 0, tmp_path, tmp_path).resume(range(5))
    monkeypatch.setattr(pair_cv.tune, "EPOCHS", pair_cv.tune.EPOCHS + 1)
    with pytest.raises(SystemExit, match="Cannot resume"):
        bare_trainer(clips, 0, tmp_path, tmp_path).resume(range(5))


def test_resume_accepts_same_seed(tmp_path):
    clips = {"p1": everyone("p1")}
    fake_saved(bare_trainer(clips, 5, tmp_path, tmp_path), [3])
    assert bare_trainer(clips, 5, tmp_path, tmp_path).resume(range(5)) == [3]


# (5) record layout, with the models faked

def test_together_records_have_order_and_no_scores_chaplin_records_have_ranked(monkeypatch):
    clips = [Fake("open mail app"), Fake("go back")]
    ranked = [["open mail app", 0.1], ["go back", 0.5], ["scroll down", 0.9]]

    class FakeChaplin:
        def __init__(self):
            self.model = type("M", (), {"load_state_dict": lambda self, *a, **k: None})()

    class Helper:
        def submit(self, fn, *args):
            f = Future()
            f.set_result(fn(*args))
            return f

    @contextlib.contextmanager
    def start_helper(path):
        yield Helper()

    monkeypatch.setattr(pair_cv, "_reader", None)
    monkeypatch.setattr(pair_cv, "THREADS", torch.get_num_threads())
    monkeypatch.setattr(pair_cv, "Chaplin", FakeChaplin)
    monkeypatch.setattr(pair_cv, "LipRanker", lambda *a: "ranker")
    monkeypatch.setattr(pair_cv, "record", lambda model, c, cmds: {"text": "chap " + c.id, "seconds": 0.5, "ranked": ranked})
    monkeypatch.setattr(pair_cv.torch, "load", lambda *a, **k: {})
    monkeypatch.setattr(pair_cv.pair, "start_helper", start_helper)
    monkeypatch.setattr(pair_cv.pair, "_helper", type("H", (), {"read": lambda self, crops: "auto " + crops})(), raising=False)
    monkeypatch.setattr(pair_cv.pair, "read_together", lambda ranker, helper, crops: ["both " + crops, "second reading"])
    monkeypatch.setattr(pair_cv.pair, "rank_together",
                        lambda ranker, helper, crops, commands: ([("go back", -1.0), ("open mail app", -2.0)], -3.0))

    out = pair_cv._read_three_ways(Path("w"), Path("h"), clips, ["open mail app", "go back"])
    assert set(out) == set(pair_cv.SYSTEMS)
    for c in clips:
        assert out["chaplin"][c.id]["ranked"] == ranked
        assert out["chaplin"][c.id]["order"] == ["open mail app", "go back", "scroll down"]
        assert out["together"][c.id]["order"] == ["go back", "open mail app"]
        assert not {"ranked", "scores", "score"} & set(out["together"][c.id])
        assert out["together"][c.id]["text"] == "both crops-" + c.id
        assert out["auto_avsr"][c.id]["text"] == "auto crops-" + c.id
        assert "order" not in out["auto_avsr"][c.id]
    assert out["chaplin"][clips[0].id]["text"] == "chap " + clips[0].id


def test_systems_constant():
    assert pair_cv.SYSTEMS == ("chaplin", "auto_avsr", "together")
    assert pair_cv.systems_of(pair_cv.SYSTEMS, ["p1", "p2"])[:2] == ["chaplin-p1", "chaplin-p2"]
    assert ALLOWED  # imported name stays valid


def test_calls_match_the_apps_pair_api():
    """pair_cv uses the app's pair.py. These calls must keep matching its real signatures, which the fakes above do not check."""
    import inspect

    from silent_dive import pair

    assert list(inspect.signature(pair.read_together).parameters) == ["ranker", "helper", "crops"]
    assert list(inspect.signature(pair.rank_together).parameters) == ["ranker", "helper", "crops", "texts"]
