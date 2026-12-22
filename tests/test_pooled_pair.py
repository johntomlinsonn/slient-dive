"""Step 3 pooled pair: limits, checks, sanity check, split use, pooled readings, resume. Stand-in clips and fakes only:
no video, no weights, no models, no GPU."""
import inspect
import random
from collections import defaultdict
from concurrent.futures import Future

import pytest
import torch

from silent_dive import pair_cv, pooled, pooled_pair
from silent_dive.phrases import COMMANDS


class Fake:
    """Just what pooled_pair reads from a Clip: .meta, .id and .mouth()."""

    def __init__(self, phrase, kind="command", mode="mouthed", who="p1", take=1):
        self.meta = dict(phrase=phrase, kind=kind, mode=mode, participant=who, take=take)
        self.id = f"{who}-{phrase}-{kind}-{mode}-{take}"

    def mouth(self):
        return "crops-" + self.id


def everyone(who, takes=2):
    return [Fake(p, mode=m, who=who, take=t) for p in COMMANDS for m in ("aloud", "mouthed") for t in range(takes)]


class Done:
    def __init__(self, value):
        self.value = value

    def done(self):
        return True

    def result(self):
        return self.value


# (1) limits agreed in the loop file

def test_limits_match_the_loop_file():
    assert pooled_pair.MAX_LOSS == 3.0
    assert pooled_pair.REPRODUCE == {"p1": 66.0, "p2": 78.5}
    assert pooled_pair.REPRODUCE_WITHIN == 1.0 and pooled_pair.REPRODUCE_SEED == 0
    text = open("plan/loops/step-3-pooled-pair.md").read()
    assert "no more than 3.0 points below" in text and "p1 66.0%, p2 78.5%" in text and "within 1.0 point" in text


def test_reference_matches_the_passing_run_file():
    text = open("plan/loops/step-3-pair-cv.md").read()
    assert "**66.0%**" in text and "**78.5%**" in text


# (2) checks 1 and 2

def acc(own, pooled_):
    return {**{f"together-p{i + 1}": a for i, a in enumerate(own)},
            **{f"pooled_together-p{i + 1}": a for i, a in enumerate(pooled_)}}


def tops(own=(47, 49), pooled_=(47, 49)):
    return {**{f"together-p{i + 1}": n for i, n in enumerate(own)},
            **{f"pooled_together-p{i + 1}": n for i, n in enumerate(pooled_)}}


def v(l1, l2, t=None):
    return pooled_pair.verdict(acc([0.6, 0.7], [0.6 + l1 / 100, 0.7 + l2 / 100]), t or tops(), ["p1", "p2"])


@pytest.mark.parametrize("loss,word", [(-3.1, "FAIL"), (-3.0, "PASS"), (-2.9, "PASS"), (0.0, "PASS"), (5.0, "PASS")])
def test_check1_boundary(loss, word):
    assert v(loss, loss).startswith(f"Check 1: {word}.")


def test_check1_fails_if_one_person_loses_too_much_even_if_the_other_gains():
    assert v(10.0, -3.5).startswith("Check 1: FAIL.")


def test_check1_is_pooled_minus_own_not_the_other_way():
    out = pooled_pair.verdict(acc([0.6, 0.6], [0.9, 0.9]), tops(), ["p1", "p2"])
    assert out.startswith("Check 1: PASS.") and "+30.0" in out


def test_check2_fails_on_any_top3_drop():
    assert "Check 2: FAIL." in v(0, 0, tops(own=(47, 49), pooled_=(48, 48)))
    assert "Check 2: PASS." in v(0, 0, tops(own=(47, 49), pooled_=(47, 49)))
    assert "Check 2: PASS." in v(0, 0, tops(own=(47, 49), pooled_=(50, 50)))


@pytest.mark.parametrize("missing", ["together-p1", "pooled_together-p2"])
def test_missing_systems_give_not_run(missing):
    a = acc([0.6, 0.7], [0.6, 0.7])
    del a[missing]
    out = pooled_pair.verdict(a, tops(), ["p1", "p2"])
    assert "Check 1: NOT RUN" in out and "PASS" not in out


def test_verdict_property_matches_rule():
    rng = random.Random(7)
    for _ in range(300):
        own, pool = [rng.random() for _ in range(2)], [rng.random() for _ in range(2)]
        t_own, t_pool = [rng.randint(40, 50) for _ in range(2)], [rng.randint(40, 50) for _ in range(2)]
        out = pooled_pair.verdict(acc(own, pool), tops(t_own, t_pool), ["p1", "p2"])
        words_ok = all(round(100 * (p - o), 6) >= -3.0 for o, p in zip(own, pool))
        assert out.startswith(f"Check 1: {'PASS' if words_ok else 'FAIL'}.")
        assert f"Check 2: {'PASS' if all(p >= o for o, p in zip(t_own, t_pool)) else 'FAIL'}." in out


# (3) sanity check: the own pair must be the model that passed

def own(p1, p2):
    return {"together-p1": p1 / 100, "together-p2": p2 / 100}


@pytest.mark.parametrize("p1,p2,ok", [(66.0, 78.5, True), (67.0, 77.5, True), (67.1, 78.5, False), (66.0, 77.4, False)])
def test_sanity_boundary(p1, p2, ok):
    got, line = pooled_pair.sanity(own(p1, p2), ["p1", "p2"], seed=0, smoke=False)
    assert got is ok and line.startswith(f"Sanity check: {'PASS' if ok else 'FAIL'}.")


def test_sanity_skipped_for_smoke_and_not_applicable_for_other_seeds():
    assert pooled_pair.sanity(own(10, 10), ["p1", "p2"], 0, smoke=True) == (True, "Sanity check: SKIPPED (smoke run).")
    ok, line = pooled_pair.sanity(own(10, 10), ["p1", "p2"], 1, smoke=False)
    assert ok and "NOT APPLICABLE" in line


def records_for(clips, folds, own_right=True, pooled_right=True):
    """Readings for every system and test clip. Right = the phrase itself, else an empty reading."""
    recs = defaultdict(dict)
    for who, cs in clips.items():
        for f in folds:
            for c in pooled.target(pooled.split(cs, f)[1]):
                for name in pooled_pair.ALL:
                    right = pooled_right if name.startswith("pooled_") else own_right
                    rec = {"text": c.meta["phrase"] if right else "", "seconds": 1.0}
                    if not name.endswith("auto_avsr"):
                        rec["order"] = [c.meta["phrase"]] if right else []
                    recs[f"{name}-{who}"][c.id] = rec
    counts = defaultdict(lambda: {0: "9"})
    return recs, counts


def test_results_do_not_read_checks_when_sanity_fails():
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    recs, counts = records_for(clips, range(5))  # own pair 100%, far from 66.0 / 78.5
    text = pooled_pair.results(clips, recs, counts, [], 30, 30, seed=0)
    assert "Sanity check: FAIL." in text and "Check 1: NOT READ." in text and "Check 1: PASS" not in text


def test_results_read_checks_when_sanity_not_applicable():
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    recs, counts = records_for(clips, range(5), pooled_right=False)
    text = pooled_pair.results(clips, recs, counts, [], 30, 30, seed=3)
    assert "Check 1: FAIL." in text and "Check 2: FAIL." in text and "Check 3: PASS, 30" in text


def test_check3_fails_when_a_training_set_was_not_checked():
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    recs, counts = records_for(clips, range(5))
    assert "Check 3: FAIL, 29 training sets checked, 30 expected." in pooled_pair.results(clips, recs, counts, [], 29, 30, 3)


def test_expected_checks():
    assert pooled_pair.expected_checks(2, 5) == 30 and pooled_pair.expected_checks(2, 1) == 6


# (4) run_fold: what each model trains on and what it reads

def bare_trainer(clips, seed, tmp, folder):
    """A Trainer without Chaplin: __init__ would load the model."""
    t = object.__new__(pooled_pair.Trainer)
    t.clips, t.seed, t.tmp, t.folder = clips, seed, tmp, folder
    t.settings = pooled.settings_of(clips, seed)
    t.records, t.counts, t.checked, t.waiting, t.gpu_gb = defaultdict(dict), defaultdict(dict), defaultdict(int), [], 0.0
    return t


@pytest.mark.parametrize("fold", range(5))
def test_run_fold_trains_pooled_on_both_and_never_on_a_test_phrase(monkeypatch, tmp_path, fold):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    trained, submitted = [], []
    t = bare_trainer(clips, 0, tmp_path, tmp_path)

    class Tuner:
        def submit(self, fn, fit, seed, path):
            trained.append(("auto_avsr", fit))
            return Done((1.0, 0.0))

    class Readers:
        def submit(self, fn, *a):
            submitted.append((fn, a))
            return Done({})

    def train(self, label, fold_, fit, first=None):
        pooled.check_split(fit, [c for cs in self.clips.values() for c in pooled.split(cs, fold_)[1]])
        trained.append(("chaplin", fit))
        self.checked[fold_] += 1
        return {}

    t.tuner, t.readers = Tuner(), Readers()
    monkeypatch.setattr(pooled_pair.Trainer, "train", train)
    monkeypatch.setattr(torch, "save", lambda obj, path: None)
    monkeypatch.setattr(pair_cv, "_free_gpu", lambda: 0.0)
    t.collect = lambda wait: None
    t.run_fold(fold)

    assert t.checked[fold] == pooled_pair.expected_checks(2, 1)
    assert [m for m, _ in trained] == ["chaplin", "auto_avsr"] * 3
    fits = {who: pooled.split(cs, fold)[0] for who, cs in clips.items()}
    for _, fit in trained[4:]:  # the pooled pair: both people's training clips, nobody's test clips
        assert {c.id for c in fit} == {c.id for f in fits.values() for c in f}
    test_phrases = {c.meta["phrase"] for cs in clips.values() for c in pooled.split(cs, fold)[1]}
    for _, fit in trained:
        assert test_phrases.isdisjoint(c.meta["phrase"] for c in fit)
    fn, args = submitted[-1]
    assert fn is pooled_pair._read_people
    jobs = args[2]
    assert [who for who, _, _ in jobs] == ["p1", "p2"]
    for who, test, _ in jobs:
        assert {c.id for c in test} == {c.id for c in pooled.target(pooled.split(clips[who], fold)[1])}
        assert all(c.meta["mode"] == "mouthed" for c in test)
    assert t.counts["pooled_together-p1"][fold] == str(sum(len(f) for f in fits.values()))


def test_collect_names_pooled_readings_and_deletes_weights_once(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    t = bare_trainer(clips, 0, tmp_path, tmp_path)
    paths = [tmp_path / "a.pth", tmp_path / "b.pth"]
    for p in paths:
        p.write_text("w")
    found = {who: {s: {f"{who}-clip": {"text": s}} for s in pair_cv.SYSTEMS} for who in clips}
    own_paths = [tmp_path / "c.pth", tmp_path / "d.pth"]
    for p in own_paths:
        p.write_text("w")
    t.waiting = [(paths, None, Done(found)), (own_paths, "p1", Done(found["p1"]))]
    t.collect(wait=True)
    assert not any(p.exists() for p in paths + own_paths)
    assert t.records["pooled_together-p2"] == {"p2-clip": {"text": "together"}}
    assert t.records["together-p1"] == {"p1-clip": {"text": "together"}}
    assert "together-p2" not in t.records
    assert (tmp_path / "pooled_auto_avsr-p1.json").exists()


def test_collect_keeps_unfinished_jobs(tmp_path):
    t = bare_trainer({"p1": everyone("p1")}, 0, tmp_path, tmp_path)
    job = type("J", (), {"done": lambda self: False})()
    t.waiting = [([tmp_path / "x.pth"], None, job)]
    t.collect(wait=False)
    assert len(t.waiting) == 1


# (5) resume

def fake_saved(trainer, folds):
    for who, cs in trainer.clips.items():
        for fold in folds:
            for c in pooled.target(pooled.split(cs, fold)[1]):
                for s in pooled_pair.ALL:
                    trainer.records[f"{s}-{who}"][c.id] = {"text": c.meta["phrase"], "seconds": 1.0}
            for s in pooled_pair.ALL:
                trainer.counts[f"{s}-{who}"][fold] = "7"
        for fold in folds:
            trainer.checked[fold] = 6
    for s in pooled.systems_of(pooled_pair.ALL, list(trainer.clips)):
        trainer.save(s)


def test_resume_returns_folds_finished_for_every_system(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    fake_saved(bare_trainer(clips, 0, tmp_path, tmp_path), [0, 1])
    second = bare_trainer(clips, 0, tmp_path, tmp_path)
    assert second.resume(range(5)) == [0, 1]
    assert second.checked[0] == 6 and second.counts["pooled_together-p2"][1] == "7"


def test_resume_redoes_folds_when_pooled_readings_are_missing(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    fake_saved(bare_trainer(clips, 0, tmp_path, tmp_path), [0])
    (tmp_path / "pooled_together-p1.json").unlink()
    assert bare_trainer(clips, 0, tmp_path, tmp_path).resume(range(5)) == []


def test_resume_refuses_a_different_seed(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    fake_saved(bare_trainer(clips, 0, tmp_path, tmp_path), [0])
    with pytest.raises(SystemExit, match="Cannot resume"):
        bare_trainer(clips, 1, tmp_path, tmp_path).resume(range(5))


# (6) reuse: the own half is the code that passed

def test_reuses_pair_cv_and_pooled():
    assert issubclass(pooled_pair.Trainer, pair_cv.Trainer)
    assert pooled_pair.split is pooled.split and pooled_pair.check_split is pooled.check_split
    assert pooled_pair.OWN == pair_cv.SYSTEMS
    assert list(inspect.signature(pair_cv._read_three_ways).parameters) == ["weights", "helper_weights", "clips", "commands"]
    assert list(inspect.signature(pair_cv._tune_helper).parameters) == ["fit", "seed", "path"]
