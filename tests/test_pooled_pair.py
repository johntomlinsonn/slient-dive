"""Step 3 pooled pair: limits, checks, sanity check, split use, pooled readings, resume. Stand-in clips and fakes only:
no video, no weights, no models, no GPU."""
import inspect
import json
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


# (7) --reuse-own: own readings reused, own pair retrained only in the spot-check fold

def test_expected_checks_with_reuse():
    assert pooled_pair.expected_checks(2, 5, own_folds=1) == 4 + 10


def test_needed_systems():
    t = object.__new__(pooled_pair.Trainer)
    assert t.needed(0) == list(pooled_pair.ALL)  # full run
    t.spot_fold = 0
    assert t.needed(0) == list(pooled_pair.POOLED + pooled_pair.SPOT)
    assert t.needed(3) == list(pooled_pair.POOLED)


@pytest.mark.parametrize("fold", [0, 3])
def test_reuse_run_fold_trains_own_only_in_spot_fold(monkeypatch, tmp_path, fold):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    trained = []
    t = bare_trainer(clips, 0, tmp_path, tmp_path)
    t.spot_fold = 0
    t.tuner = type("T", (), {"submit": lambda self, fn, fit, seed, path: (trained.append("auto_avsr"), Done((1.0, 0.0)))[1]})()
    t.readers = type("R", (), {"submit": lambda self, fn, *a: Done({})})()
    monkeypatch.setattr(pooled_pair.Trainer, "train",
                        lambda self, label, f, fit, first=None: (trained.append(label), self.checked.__setitem__(f, self.checked[f] + 1), {})[-1])
    monkeypatch.setattr(torch, "save", lambda obj, path: None)
    monkeypatch.setattr(pair_cv, "_free_gpu", lambda: 0.0)
    t.collect = lambda wait: None
    t.run_fold(fold)
    if fold == 0:
        assert t.checked[fold] == pooled_pair.expected_checks(2, 1) and len(trained) == 6
        assert t.counts["spot_together-p1"][fold] == t.counts["together-p1"][fold]
    else:
        assert t.checked[fold] == 2 and trained == ["chaplin pooled", "auto_avsr"]


def test_collect_puts_retrained_own_readings_under_spot_names(tmp_path):
    t = bare_trainer({"p1": everyone("p1")}, 0, tmp_path, tmp_path)
    t.spot_fold = 0
    t.records["together-p1"] = {"x": {"text": "saved"}}
    path = tmp_path / "w.pth"
    path.write_text("w")
    t.waiting = [([path], "p1", Done({s: {"x": {"text": "again"}} for s in pair_cv.SYSTEMS}))]
    t.collect(wait=True)
    assert t.records["together-p1"] == {"x": {"text": "saved"}}  # the reused readings are never overwritten
    assert t.records["spot_together-p1"] == {"x": {"text": "again"}}


def saved_own(trainer, folder, settings=None):
    folder.mkdir(exist_ok=True)
    for who, cs in trainer.clips.items():
        ids = {c.id: {"text": c.meta["phrase"], "seconds": 1.0} for f in range(5) for c in pooled.target(pooled.split(cs, f)[1])}
        for s in pooled_pair.OWN:
            (folder / f"{s}-{who}.json").write_text(json.dumps(
                {"settings": settings or trainer.settings, "counts": {str(f): "9" for f in range(5)},
                 "checked": {str(f): 4 for f in range(5)}, "clips": ids}))


def test_reuse_loads_matching_readings_and_does_not_count_their_checks(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    t = bare_trainer(clips, 0, tmp_path, tmp_path)
    saved_own(t, tmp_path / "old")
    t.reuse(tmp_path / "old", range(5))
    assert len(t.records["together-p2"]) == sum(len(pooled.target(pooled.split(clips["p2"], f)[1])) for f in range(5))
    assert t.counts["chaplin-p1"] == {f: "9" for f in range(5)}
    assert sum(t.checked.values()) == 0


def test_reuse_refuses_other_settings(tmp_path):
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    t = bare_trainer(clips, 0, tmp_path, tmp_path)
    saved_own(t, tmp_path / "old", settings={**t.settings, "seed": 1})
    with pytest.raises(SystemExit, match="Cannot reuse"):
        t.reuse(tmp_path / "old", range(5))


def test_reuse_refuses_missing_files(tmp_path):
    t = bare_trainer({"p1": everyone("p1"), "p2": everyone("p2")}, 0, tmp_path, tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        t.reuse(tmp_path / "nothing", range(5))


def spot_records(clips, fold, again_wrong=0):
    recs = defaultdict(dict)
    for who, cs in clips.items():
        for i, c in enumerate(pooled.target(pooled.split(cs, fold)[1])):
            recs[f"together-{who}"][c.id] = {"text": c.meta["phrase"], "seconds": 1.0, "order": [c.meta["phrase"]]}
            recs[f"spot_together-{who}"][c.id] = {"text": "" if i < again_wrong else c.meta["phrase"], "seconds": 1.0}
    return recs


def test_spot_check_passes_on_identical_readings_and_fails_on_a_real_difference():
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    ok, line = pooled_pair.spot_check(clips, spot_records(clips, 0), 0)
    assert ok and line.startswith("Sanity check: PASS.") and "identical" in line
    ok, line = pooled_pair.spot_check(clips, spot_records(clips, 0, again_wrong=1), 0)
    assert not ok and line.startswith("Sanity check: FAIL.")


def test_spot_check_fails_when_readings_are_missing():
    clips = {"p1": everyone("p1")}
    recs = spot_records(clips, 0)
    del recs["spot_together-p1"]
    assert pooled_pair.spot_check(clips, recs, 0) == (False, "Sanity check: FAIL, spot-check readings for p1 are missing.")


def test_results_with_spot_fold_read_checks_only_after_spot_check_passes():
    clips = {"p1": everyone("p1"), "p2": everyone("p2")}
    recs, counts = records_for(clips, range(5))
    for k, v in spot_records(clips, 0).items():
        recs.setdefault(k, {}).update(v)
    text = pooled_pair.results(clips, recs, counts, [], 14, 14, seed=0, spot_fold=0)
    assert "Sanity check: PASS." in text and "Check 1: PASS." in text
    bad = spot_records(clips, 0, again_wrong=3)
    for k in ("spot_together-p1", "spot_together-p2"):
        recs[k] = bad[k]
    text = pooled_pair.results(clips, recs, counts, [], 14, 14, seed=0, spot_fold=0)
    assert "Check 1: NOT READ." in text
