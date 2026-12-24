import importlib
import json
from concurrent.futures import Future
from contextlib import contextmanager

import pytest

from silent_dive import record, requests, tune, tune_requests
from silent_dive.phrases import CLASSIFIER, COMMANDS
from silent_dive.requests import REQUESTS
from silent_dive.train_requests import TRAIN_REQUESTS, check_train_list


class FakeClip:
    def __init__(self, kind, mode, phrase, take=1):
        self.id = f"{kind}-{mode}-{take}-{phrase}"
        self.meta = dict(kind=kind, mode=mode, phrase=phrase, take=take, participant="p2", session="s", silent=True, tracked=1.0)

    def mouth(self):
        assert self.meta["kind"] != "request"


def everything():
    return ([FakeClip("command", mode, p) for p in COMMANDS for mode in ("aloud", "mouthed")]
            + [FakeClip("classifier", "mouthed", p, take) for p in CLASSIFIER for take in (1, 2)]
            + [FakeClip("request", "mouthed", p) for p in REQUESTS]
            + [FakeClip("trainreq", "mouthed", p) for p in TRAIN_REQUESTS])


class Lab:
    """Fake models. `fits` and `reads` hold the clips every training and every reading was given."""

    def __init__(self, tmp_path, monkeypatch):
        self.runs, self.fits, self.reads, self.started = tmp_path / "runs", [], [], []
        self.text = lambda clip, recipe: clip.meta["phrase"]
        self.runs.mkdir()
        (tmp_path / "auto_avsr.pth").touch()
        monkeypatch.setattr(tune_requests, "RUNS", self.runs)
        monkeypatch.setattr(tune_requests, "WEIGHTS", tmp_path)
        monkeypatch.setattr(tune_requests, "list_clips", lambda root, participant: everything())
        monkeypatch.setattr(tune_requests, "load", lambda cls: (cls.__name__, {}))
        monkeypatch.setattr(tune_requests, "start_readers", self.readers)
        monkeypatch.setattr(tune_requests.subprocess, "run", self.start)
        monkeypatch.setattr(tune_requests, "mac", lambda: "Test Mac")
        monkeypatch.setattr(tune_requests, "commit", lambda: "abc1234")
        monkeypatch.setattr(tune, "train", self.train)

    def train(self, model, start, clips, seed=0):
        self.fits.append(clips)
        return {"model": model}

    @contextmanager
    def readers(self):
        yield self

    def submit(self, fn, weights, clips, commands):
        self.reads.append(clips)
        done, fit = Future(), [c.id for c in self.fits[-1] if c.meta["kind"] == "trainreq"]
        recipe = "C" if len(fit) > len(set(fit)) else "B"
        done.set_result({c.id: {"text": self.text(c, recipe), "ranked": [(c.meta["phrase"], -5.0)], "free": -4.0} for c in clips})
        return done

    def start(self, args, check):
        self.started.append(args)
        tune_requests.main(args[3:])

    def run(self, stage, *more):
        tune_requests.main(["--participant", "p2", "--stage", stage, *more])


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return Lab(tmp_path, monkeypatch)


def phrases(clips, kind="trainreq"):
    return [c.meta["phrase"] for c in clips if c.meta["kind"] == kind]


def test_the_list_is_clean():
    assert check_train_list() == [] and len(TRAIN_REQUESTS) == len(set(TRAIN_REQUESTS)) == 150
    assert all(5 <= len(p.split()) <= 12 for p in TRAIN_REQUESTS)


# --- recording ---------------------------------------------------------------------------------------------------------

def test_queue():
    assert "trainreq" not in {q[0] for q in record.build_queue("all")}
    whole, *thirds = (record.build_queue("trainreq", part) for part in (None, 1, 2, 3))
    assert [len(t) for t in thirds] == [50, 50, 50] and sum(thirds, []) == whole
    assert sorted(q[2] for q in whole) == sorted(TRAIN_REQUESTS)
    assert {(k, m, t) for k, m, _, t in whole} == {("trainreq", "mouthed", 1)}


@pytest.mark.parametrize("kind, part, off", [("trainreq", "3", True), ("request", "2", True), ("command", None, False)])
def test_tuning_is_off_in_request_sittings(monkeypatch, tmp_path, kind, part, off):
    made = []

    class Server:
        def serve_forever(self):
            raise KeyboardInterrupt

    @contextmanager
    def tracker():
        yield None

    monkeypatch.setattr("silent_dive.track.Tracker", tracker)
    monkeypatch.setattr(record, "RUNS", tmp_path)
    monkeypatch.setattr(record, "list_clips", lambda **_: [])
    monkeypatch.setattr(record, "make_server", lambda recorder, *_: made.append(recorder) or Server())
    monkeypatch.setattr(record.subprocess, "Popen", lambda *a, **k: pytest.fail("tuning started") if off else None)
    record.main(["--participant", "p2", "--kind", kind, *(["--part", part] if part else [])])
    assert made[0].no_tuning is off and made[0].state()["can_tune"] is not off
    if off:
        assert "Tuning is off" in made[0].act("tune", 0)["message"]


def test_request_has_no_third_part():
    with pytest.raises(SystemExit):
        record.main(["--participant", "p2", "--kind", "request", "--part", "3"])


# --- tuning ------------------------------------------------------------------------------------------------------------

def test_usable_defaults_leave_requests_out_and_repeat_only_what_is_asked():
    clips = everything()
    assert {c.meta["kind"] for c in tune.usable(clips, ("aloud", "mouthed", "live"))} == {"command", "classifier"}
    commands = tune.usable(clips, tune_requests.MODES)
    mine = [c for c in clips if c.meta["kind"] == "trainreq"]
    for recipe, times in (("B", 1), ("C", 2)):
        fit = tune_requests.training_set(commands, mine, recipe)
        assert len(fit) == len(commands) + 150 * times and all(phrases(fit).count(p) == times for p in TRAIN_REQUESTS)


def test_tune_main_leaves_both_kinds_of_requests_out(monkeypatch, tmp_path):
    seen = []

    class Model:
        def __init__(self):
            self.model = self

        def state_dict(self):
            return {}

    def stop(name, model, start, clips, modes, readers):
        seen.extend(clips)
        raise KeyboardInterrupt

    monkeypatch.setattr(tune, "RUNS", tmp_path)
    monkeypatch.setattr(tune, "Chaplin", Model)
    monkeypatch.setattr(tune, "list_clips", lambda root, participant: everything())
    monkeypatch.setattr(tune, "cross_validate", stop)
    monkeypatch.setattr("sys.argv", ["tune", "--participant", "p2"])
    with pytest.raises(KeyboardInterrupt):
        tune.main()
    assert {c.meta["kind"] for c in seen} == {"command", "classifier"}


def test_choose_uses_only_training_requests_and_the_same_folds(lab, capsys):
    lab.text = lambda c, recipe: c.meta["phrase"] if recipe == "C" else ""
    lab.run("choose")
    assert len(lab.fits) == 10 and len(lab.reads) == 20
    assert not any(phrases(clips, "request") for clips in lab.fits + lab.reads)
    held = [lab.reads[i] + lab.reads[i + 1] for i in range(0, 20, 2)]
    for fit, test in zip(lab.fits, held):
        assert {c.meta["kind"] for c in test} == {"trainreq"} and len(test) == 30
        assert not set(phrases(test)) & set(phrases(fit))
        assert set(phrases(fit)) | set(phrases(test)) == set(TRAIN_REQUESTS)
        assert len(phrases(fit, "command")) == 100 and len(phrases(fit, "classifier")) == 20
    assert [phrases(t) for t in held[:5]] == [phrases(t) for t in held[5:]]
    assert [len(phrases(f)) for f in lab.fits] == [120] * 5 + [240] * 5
    assert json.loads((lab.runs / "train-requests-choice.json").read_text())["recipe"] == "C"
    out = capsys.readouterr().out
    assert "Chosen: **C**" in out and "Leakage checks: 10 training sets" in out


def test_a_tie_goes_to_b(lab):
    lab.run("choose")
    assert json.loads((lab.runs / "train-requests-choice.json").read_text())["recipe"] == "B"


@pytest.mark.parametrize("right, verdict", [(50, "PASS"), (0, "FAIL")])
def test_floor(lab, capsys, right, verdict):
    lab.run("choose")
    lab.fits.clear(), lab.reads.clear()
    lab.text = lambda c, recipe: c.meta["phrase"] if right else ""
    lab.run("floor")
    assert f"{verdict}: recipe B" in capsys.readouterr().out
    assert sorted(p for clips in lab.reads for p in phrases(clips, "command")) == sorted(COMMANDS)
    assert {(c.meta["kind"], c.meta["mode"]) for clips in lab.reads for c in clips} == {("command", "mouthed")}
    for fold, fit in enumerate(lab.fits):
        assert sorted(phrases(fit)) == sorted(TRAIN_REQUESTS) and not phrases(fit, "request")
        test = {c.meta["phrase"] for clips in lab.reads[2 * fold : 2 * fold + 2] for c in clips}
        assert len(test) == 10 and not test & {c.meta["phrase"] for c in fit}


def test_final_trains_on_everything_and_never_writes_the_baseline_names(lab):
    old = [lab.runs / f"tuned-p2{end}" for end in (".pth", ".json", "-helper.pth")]
    for path in old:
        path.write_text("baseline")
    lab.run("choose"), lab.run("floor")
    lab.fits.clear()
    lab.run("final")
    assert all(path.read_text() == "baseline" for path in old)
    assert {p.name for p in lab.runs.glob("tuned-*")} - {p.name for p in old} == {"tuned-p2-req.pth", "tuned-p2-req.json", "tuned-p2-req-helper.pth"}
    assert len(lab.fits) == 2 and all(len(fit) == 120 + 150 and not phrases(fit, "request") for fit in lab.fits)
    assert len(lab.started) == 1 and "--only-helper" in lab.started[0]
    models = [tune.torch.load(lab.runs / f"tuned-p2-req{end}.pth")["model"] for end in ("", "-helper")]
    assert models == ["Chaplin", "AutoAvsr"]
    assert json.loads((lab.runs / "tuned-p2-req.json").read_text())["threshold"] == -1.0


def test_final_refuses_without_a_passed_floor(lab, capsys):
    with pytest.raises(SystemExit, match="--stage choose first"):
        lab.run("floor")
    lab.run("choose")
    with pytest.raises(SystemExit, match="--stage floor first"):
        lab.run("final", "--even-if-floor-fails")
    lab.text = lambda c, recipe: ""
    lab.run("floor")
    with pytest.raises(SystemExit, match="floor allows"):
        lab.run("final")
    assert not list(lab.runs.glob("tuned-*"))
    lab.run("final", "--even-if-floor-fails")
    assert "THE FLOOR FAILED" in capsys.readouterr().out
    assert json.loads((lab.runs / "tuned-p2-req.json").read_text())["floor_passed"] is False


def test_results_need_force_and_must_be_of_the_same_clips(lab, monkeypatch):
    lab.run("choose")
    with pytest.raises(SystemExit, match="--force"):
        lab.run("choose")
    lab.run("choose", "--force")
    monkeypatch.setattr(tune_requests, "list_clips", lambda root, participant: everything() + [FakeClip("classifier", "mouthed", CLASSIFIER[0], 3)])
    with pytest.raises(SystemExit, match="other clips"):
        lab.run("floor")


def test_refuses_an_incomplete_set(lab, monkeypatch):
    monkeypatch.setattr(tune_requests, "list_clips", lambda root, participant: everything()[:-1])
    with pytest.raises(SystemExit, match="149 takes"):
        lab.run("choose")


def test_guard_catches_leaks():
    guard, a, b = tune_requests.Guard(), FakeClip("trainreq", "mouthed", TRAIN_REQUESTS[0]), FakeClip("trainreq", "mouthed", TRAIN_REQUESTS[1])
    guard([a], [b])
    for fit, test in [([a], [a]), ([FakeClip("request", "mouthed", REQUESTS[0])], []), ([a], [FakeClip("request", "mouthed", REQUESTS[0])]),
                      ([FakeClip("trainreq", "mouthed", REQUESTS[0])], [])]:  # the last: a test request saved under the wrong kind
        with pytest.raises(AssertionError):
            guard(fit, test)
    assert guard.sets == 1


# --- scoring the final models ------------------------------------------------------------------------------------------

def test_tag_reads_and_saves_under_its_own_name(tmp_path, monkeypatch, capsys):
    clips, asked = [FakeClip("request", "mouthed", p) for p in REQUESTS[:5]], []
    for c in clips:
        c.mouth = lambda: None
    monkeypatch.setattr(requests, "RUNS", tmp_path)
    monkeypatch.setattr(requests, "list_clips", lambda root, kind, **_: clips if kind == "request" else [])
    for name in ("tuned-p2.pth", "tuned-p2-helper.pth", "tuned-p2-req.pth", "tuned-p2-req-helper.pth"):
        (tmp_path / name).write_text(name)

    @contextmanager
    def opener(models, reader):
        asked.append((models, reader))
        yield lambda c: c.meta["phrase"]

    with pytest.raises(SystemExit, match="tuned-p2-req.json"):  # the real opener: this file is missing
        requests.main(["--participant", "p2", "--tag", "req"])
    requests.main(["--participant", "p2"], opener)
    requests.main(["--participant", "p2", "--tag", "req"], opener)
    assert asked == [("p2", "pair"), ("p2-req", "pair")]
    folder = tmp_path / "requests-readings"
    assert {p.name for p in folder.iterdir()} == {"p2-pair.json", "p2-pair-req.json"}
    saved = json.loads((folder / "p2-pair-req.json").read_text())
    assert saved["reader"] == "pair-req" and set(saved["weights"]) == {"tuned-p2-req.pth", "tuned-p2-req-helper.pth"}
    with pytest.raises(SystemExit, match="exists"):
        requests.main(["--participant", "p2", "--tag", "req"], opener)
    (folder / "p2-pair.baseline.json").write_text((folder / "p2-pair.json").read_text())
    text = requests.merge()
    assert text.count("| p2 | pair |") == text.count("| p2 | pair-req |") == 1
    assert "Left out p2-pair.baseline.json" in capsys.readouterr().out
    requests.main(["--compare", str(folder / "p2-pair.baseline.json"), str(folder / "p2-pair-req.json")])


@pytest.mark.parametrize("args", [["--tag", "req"], ["--participant", "p2", "--tag", "../x"], ["--participant", "p2", "--tag", ""],
                                  ["--participant", "p2", "--tag", "untuned"], ["--participant", "p2", "--reader", "pair-untuned", "--tag", "req"]])
def test_bad_tags_are_refused(args):
    with pytest.raises(SystemExit):
        requests.main(args)


# =============================================================================================================================
# Adversarial additions (hypothesis is not installed, so the invariants are checked over every combination or a seeded sample)
# =============================================================================================================================

import itertools
import random
from pathlib import Path

from silent_dive import train_requests
from silent_dive.requests import check_list


def use(monkeypatch, clips):
    monkeypatch.setattr(tune_requests, "list_clips", lambda root, participant: clips)


def sets_of(lab):
    return [c for clips in lab.fits + lab.reads for c in clips]


# --- 1. leakage --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stages", [("choose",), ("choose", "floor"), ("choose", "floor", "final")])
def test_no_test_request_phrase_or_near_copy_is_ever_trained_on_or_read_in_any_stage(lab, stages):
    for stage in stages:
        lab.run(stage)
    seen = sets_of(lab)
    assert seen and {c.meta["kind"] for c in seen} <= {"command", "classifier", "trainreq"}
    used = {c.meta["phrase"] for c in seen}
    assert not used & set(REQUESTS)
    assert check_list(sorted(used), REQUESTS) == []


@pytest.mark.parametrize("stage", ["choose", "floor", "final"])
def test_no_request_clip_is_even_loaded_by_a_stage(lab, stage, monkeypatch):
    """main() calls .mouth() on every clip it keeps: FakeClip.mouth fails on a request clip."""
    touched = []
    monkeypatch.setattr(FakeClip, "mouth", lambda self: touched.append(self.meta["kind"]))
    lab.run("choose"), lab.run("floor")
    if stage == "final":
        lab.run("final")
    assert "request" not in touched and touched


def test_a_trainreq_that_copies_a_test_request_is_stopped_by_the_stage_guard_before_any_training(lab, monkeypatch):
    copied = REQUESTS[0] + " please"
    train = [copied, *TRAIN_REQUESTS[1:]]
    monkeypatch.setattr(tune_requests, "TRAIN_REQUESTS", train)
    monkeypatch.setattr(tune_requests, "check_train_list", lambda: [])  # past the list check: only the guard is left
    monkeypatch.setitem(tune_requests._FOLD, copied, tune_requests._FOLD[TRAIN_REQUESTS[0]])
    use(monkeypatch, [c for c in everything() if c.meta["kind"] != "trainreq"] + [FakeClip("trainreq", "mouthed", p) for p in train])
    with pytest.raises(AssertionError, match="near-copies of test requests"):
        lab.run("choose")
    assert lab.fits == [] and lab.reads == []


def test_a_trainreq_list_that_copies_a_test_request_is_refused_by_the_list_check(lab, monkeypatch):
    monkeypatch.setattr(train_requests, "TRAIN_REQUESTS", [REQUESTS[3] + " now", *TRAIN_REQUESTS[1:]])
    with pytest.raises(SystemExit, match="near-copies in the training list"):
        lab.run("choose")
    assert lab.fits == []


@pytest.mark.parametrize("stage", ["choose", "floor", "final"])
def test_a_request_clip_put_into_a_training_set_stops_that_stage_before_training(lab, monkeypatch, stage):
    real = tune_requests.training_set
    for earlier_stage in ("choose", "floor")[: ("choose", "floor", "final").index(stage)]:
        lab.run(earlier_stage)
    lab.fits.clear(), lab.reads.clear()
    sneaked = FakeClip("request", "mouthed", REQUESTS[7])
    monkeypatch.setattr(tune_requests, "training_set", lambda *a: [*real(*a), sneaked])
    with pytest.raises(AssertionError, match="kind that must stay out"):
        lab.run(stage)
    assert lab.fits == []


def test_a_phrase_on_both_sides_of_a_choose_or_floor_split_stops_the_stage(lab, monkeypatch):
    real = tune_requests.training_set
    everyone_c = [c for c in everything() if c.meta["kind"] == "command"]
    everyone_t = [c for c in everything() if c.meta["kind"] == "trainreq"]
    # a trainer that always gets every training request, so the held-out fold is on both sides
    monkeypatch.setattr(tune_requests, "training_set", lambda commands, requests, recipe: real(commands, everyone_t, recipe))
    with pytest.raises(AssertionError, match="both sides"):
        lab.run("choose")
    assert lab.fits == []
    monkeypatch.setattr(tune_requests, "training_set", real)
    lab.run("choose")
    lab.fits.clear()
    monkeypatch.setattr(tune_requests, "training_set", lambda commands, requests, recipe: real(everyone_c, requests, recipe))
    with pytest.raises(AssertionError, match="both sides"):
        lab.run("floor")
    assert lab.fits == []


def test_guard_raises_not_asserts(monkeypatch):
    """python -O drops assert statements: the guard must raise by hand. Read the source for a bare `assert`."""
    import inspect

    body = inspect.getsource(tune_requests.Guard.__call__)
    assert "assert " not in body.replace("AssertionError", "")


# --- 2. recipes --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("recipe, times", [("B", 1), ("C", 2)])
def test_recipe_repeats_trainreq_exactly_and_leaves_command_takes_the_same(recipe, times):
    clips = everything()
    commands = tune.usable(clips, tune_requests.MODES)
    mine = [c for c in clips if c.meta["kind"] == "trainreq"]
    fit = tune_requests.training_set(commands, mine, recipe)
    assert [c for c in fit if c.meta["kind"] != "trainreq"] == commands
    assert all(phrases(fit).count(p) == times for p in TRAIN_REQUESTS)
    assert not phrases(fit, "request")


@pytest.mark.parametrize("modes", [m for n in range(1, 5) for m in itertools.combinations(("aloud", "mouthed", "live", "idle"), n)])
def test_usable_default_kinds_never_include_request_or_trainreq_for_any_modes(modes):
    clips = everything() + [FakeClip(k, mode, "x") for k in ("request", "trainreq") for mode in modes]
    assert {c.meta["kind"] for c in tune.usable(clips, modes)} <= set(tune.TRAINED_KINDS)
    assert {c.meta["kind"] for c in tune.usable(clips, modes, repeat={"trainreq": 5, "request": 5})} <= set(tune.TRAINED_KINDS)


def test_usable_repeat_is_only_for_the_kinds_asked_even_when_a_kind_is_listed_twice():
    rng = random.Random(1)
    for _ in range(20):
        clips = [FakeClip(rng.choice(tune.TRAINED_KINDS + ("trainreq",)), "mouthed", f"p{i}") for i in range(30)]
        n = rng.randint(0, 3)
        got = tune.usable(clips, ("mouthed",), tune.TRAINED_KINDS + ("trainreq",), {"trainreq": n})
        assert len(got) == sum(n if c.meta["kind"] == "trainreq" else 1 for c in clips)


# --- 3. choice honesty -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("wrong_in, expected", [("none", "B"), ("both", "B"), ("B", "C"), ("C", "B")])
def test_c_is_chosen_only_when_strictly_higher_by_even_one_word(lab, wrong_in, expected):
    one = TRAIN_REQUESTS[0]
    lab.text = lambda c, recipe: "" if c.meta["phrase"] == one and wrong_in in ("both", recipe) else c.meta["phrase"]
    lab.run("choose")
    saved = json.loads((lab.runs / "train-requests-choice.json").read_text())
    assert saved["recipe"] == expected
    b, c = saved["words_right"]["B"][0], saved["words_right"]["C"][0]
    assert (c > b) == (expected == "C") and (b == c) == (wrong_in in ("none", "both"))
    assert set(saved["words_right"]) == {"B", "C"}
    md = (lab.runs / "train-requests-choice.md").read_text()
    assert "| B |" in md and "| C |" in md and f"Chosen: **{expected}**" in md


def test_the_choice_file_holds_both_numbers_as_rate_low_high(lab):
    lab.text = lambda c, recipe: c.meta["phrase"] if recipe == "C" else ""
    lab.run("choose")
    words = json.loads((lab.runs / "train-requests-choice.json").read_text())["words_right"]
    assert words["B"][0] == 0.0 and words["C"][0] == 1.0
    assert all(len(v) == 3 and v[1] <= v[0] <= v[2] for v in words.values())


@pytest.mark.parametrize("change", ["epochs", "lr", "participant"])
@pytest.mark.parametrize("stage", ["floor", "final"])
def test_a_later_stage_refuses_when_epochs_learning_rate_or_person_differ(lab, monkeypatch, change, stage):
    lab.run("choose")
    if stage == "final":
        lab.run("floor")
    if change == "epochs":
        monkeypatch.setattr(tune, "EPOCHS", tune.EPOCHS + 1)
    elif change == "lr":
        monkeypatch.setattr(tune, "LR", tune.LR * 2)
    args = ["--participant", "p3"] if change == "participant" else ["--participant", "p2"]
    lab.fits.clear()
    with pytest.raises(SystemExit, match="other clips or other settings"):
        tune_requests.main([*args, "--stage", stage])
    assert lab.fits == [] and not list(lab.runs.glob("tuned-*"))


def test_final_refuses_when_the_floor_file_is_missing_or_choose_is_missing(lab):
    with pytest.raises(SystemExit, match="--stage choose first"):
        lab.run("final")
    lab.run("choose")
    with pytest.raises(SystemExit, match="--stage floor first"):
        lab.run("final")
    lab.run("floor")
    (lab.runs / "train-requests-choice.json").unlink()
    with pytest.raises(SystemExit, match="--stage choose first"):
        lab.run("final")
    assert not list(lab.runs.glob("tuned-*"))


def test_final_refuses_a_floor_measured_for_another_recipe(lab):
    lab.run("choose"), lab.run("floor")
    path = lab.runs / "train-requests-floor.json"
    saved = json.loads(path.read_text())
    path.write_text(json.dumps(saved | {"recipe": "C"}))
    with pytest.raises(SystemExit, match="floor was measured for recipe C"):
        lab.run("final")
    assert not list(lab.runs.glob("tuned-*"))


def test_the_floor_limit_is_60_and_the_loop_file_agrees():
    assert tune_requests.FLOOR == 60.0
    loop = (Path(tune_requests.__file__).parents[2] / "plan/loops/step-3-train-requests.md").read_text()
    assert "at or above 60%" in loop or "at least 60%" in loop


@pytest.mark.parametrize("rate, verdict", [(0.599, "FAIL"), (0.5999999, "FAIL"), (0.6, "PASS"), (0.6000001, "PASS"), (0.61, "PASS"), (0.58, "FAIL")])
def test_floor_passes_at_exactly_60_and_fails_below(lab, monkeypatch, capsys, rate, verdict):
    lab.run("choose")
    monkeypatch.setattr(tune_requests, "word_accuracy", lambda pairs: (rate, 0.0, 1.0))
    lab.run("floor")
    saved = json.loads((lab.runs / "train-requests-floor.json").read_text())
    assert saved["passed"] is (verdict == "PASS")
    assert f"{verdict}: recipe B" in capsys.readouterr().out


@pytest.mark.parametrize("lost, verdict", [(76, True), (77, False)])
def test_floor_boundary_with_real_word_counting(lab, lost, verdict):
    """191 words in the 50 commands: 76 wrong is 60.2% right (PASS), 77 wrong is 59.7% (FAIL). No fake scorer."""
    from silent_dive.score import words

    assert sum(len(words(p)) for p in COMMANDS) == 191
    four = [p for p in COMMANDS if len(words(p)) == 4]
    gone, one_word = set(four[: lost // 4]), (four[lost // 4] if lost % 4 else None)

    def text(c, recipe):
        if c.meta["phrase"] in gone:
            return ""
        return c.meta["phrase"].rsplit(" ", 1)[0] if c.meta["phrase"] == one_word else c.meta["phrase"]

    lab.run("choose")
    lab.text = text
    lab.run("floor")
    saved = json.loads((lab.runs / "train-requests-floor.json").read_text())
    assert saved["passed"] is verdict and saved["words_right"][0] == pytest.approx(1 - lost / 191)


# --- 4. never overwrite the baseline ------------------------------------------------------------------------------------------

def baseline_files(runs):
    names = ["tuned-p2.pth", "tuned-p2.json", "tuned-p2-helper.pth", "p2-pair.json", "p2-chaplin.json"]
    for name in names:
        (runs / name).write_text(f"baseline {name}")
    (runs / "requests-readings").mkdir(exist_ok=True)
    for name in ("p2-pair.baseline.json", "p2-chaplin.baseline.json", "p2-pair.json", "p2-chaplin.json"):
        (runs / "requests-readings" / name).write_text(f"baseline {name}")
    return {p: p.read_bytes() for p in runs.rglob("*") if p.is_file()}


def untouched(runs, before):
    return all(p.exists() and p.read_bytes() == data for p, data in before.items())


def test_final_with_and_without_force_never_touches_the_baseline_and_force_only_replaces_the_req_files(lab):
    before = baseline_files(lab.runs)
    lab.run("choose"), lab.run("floor")
    before |= {p: p.read_bytes() for p in lab.runs.glob("train-requests-*.*") if p.is_file()}
    req = [lab.runs / f"tuned-p2-req{end}" for end in (".json", ".pth", "-helper.pth")]
    lab.run("final")
    assert all(p.exists() for p in req) and untouched(lab.runs, {k: v for k, v in before.items() if "train-requests" not in k.name})
    for p in req:
        p.write_text("stale")
    with pytest.raises(SystemExit, match="--force"):
        lab.run("final")
    assert all(p.read_text() == "stale" for p in req)
    lab.run("final", "--force")
    assert all(p.read_bytes() != b"stale" for p in req) and untouched(lab.runs, {k: v for k, v in before.items() if "train-requests" not in k.name})
    assert {p.name for p in lab.runs.glob("*.pth")} == {"tuned-p2.pth", "tuned-p2-helper.pth", "tuned-p2-req.pth", "tuned-p2-req-helper.pth"}


def test_a_final_that_stops_after_the_chaplin_file_leaves_no_settings_and_scoring_refuses_it(lab, monkeypatch, tmp_path, capsys):
    before = baseline_files(lab.runs)
    lab.run("choose"), lab.run("floor")
    for stale in ("-req.json", "-req.pth", "-req-helper.pth"):
        (lab.runs / f"tuned-p2{stale}").write_text("stale")

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(tune_requests.subprocess, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        lab.run("final", "--force")
    assert (lab.runs / "tuned-p2-req.pth").exists()  # Chaplin was saved
    assert not (lab.runs / "tuned-p2-req.json").exists()  # no settings: nothing can score this
    assert not (lab.runs / "tuned-p2-req-helper.pth").exists()  # the stale helper went too, so no old helper pairs with new Chaplin
    assert all(p.read_bytes() == d for p, d in before.items() if "-req" not in p.name)
    clips = [FakeClip("request", "mouthed", p) for p in REQUESTS[:3]]
    monkeypatch.setattr(requests, "RUNS", lab.runs)
    monkeypatch.setattr(requests, "list_clips", lambda root, kind, **_: clips if kind == "request" else [])
    for reader in ("pair", "chaplin"):
        with pytest.raises(SystemExit, match="tuned-p2-req.json"):
            requests.main(["--participant", "p2", "--tag", "req", "--reader", reader])
    assert not (lab.runs / "requests-readings" / "p2-pair-req.json").exists()


def test_final_never_deletes_or_writes_the_baseline_even_when_the_floor_failed_and_it_is_forced(lab):
    before = baseline_files(lab.runs)
    lab.run("choose")
    lab.text = lambda c, recipe: ""
    lab.run("floor")
    lab.run("final", "--even-if-floor-fails", "--force")
    assert untouched(lab.runs, before)


# --- 5. requests.py --tag ----------------------------------------------------------------------------------------------------

@pytest.fixture
def scoring(tmp_path, monkeypatch):
    clips = [FakeClip("request", "mouthed", p) for p in REQUESTS]
    for c in clips:
        c.mouth = lambda: None
    monkeypatch.setattr(requests, "RUNS", tmp_path)
    monkeypatch.setattr(requests, "list_clips", lambda root, kind, **_: clips if kind == "request" else [])
    asked = []

    @contextmanager
    def opener(models, reader):
        asked.append((models, reader))
        yield lambda c: c.meta["phrase"]

    for name in ("tuned-p2.pth", "tuned-p2-helper.pth", "tuned-p2-req.pth", "tuned-p2-req-helper.pth"):
        (tmp_path / name).write_text(name)
    (tmp_path / "tuned-p2-req.json").write_text("{}")
    (tmp_path / "tuned-p2.json").write_text("{}")
    return tmp_path, opener, asked


def test_tag_saves_each_reader_under_its_own_name_and_never_touches_the_baseline_file(scoring):
    tmp, opener, asked = scoring
    requests.main(["--participant", "p2", "--reader", "pair"], opener)
    folder = tmp / "requests-readings"
    base = folder / "p2-pair.json"
    keep = folder / "p2-pair.baseline.json"
    keep.write_text(base.read_text())
    snapshot = {p: p.read_bytes() for p in folder.iterdir()}
    requests.main(["--participant", "p2", "--reader", "pair", "--tag", "req"], opener)
    requests.main(["--participant", "p2", "--reader", "chaplin", "--tag", "req"], opener)
    assert all(p.read_bytes() == d for p, d in snapshot.items())
    assert {p.name for p in folder.iterdir()} == {"p2-pair.json", "p2-pair.baseline.json", "p2-pair-req.json", "p2-chaplin-req.json"}
    assert json.loads((folder / "p2-chaplin-req.json").read_text())["reader"] == "chaplin-req"
    assert json.loads((folder / "p2-chaplin-req.json").read_text())["weights"].keys() == {"tuned-p2-req.pth"}
    assert asked[1:] == [("p2-req", "pair"), ("p2-req", "chaplin")]


def test_merge_lists_a_tagged_row_apart_and_leaves_out_the_baseline_copy(scoring, capsys):
    tmp, opener, _ = scoring
    requests.main(["--participant", "p2", "--reader", "pair"], opener)
    requests.main(["--participant", "p2", "--reader", "pair", "--tag", "req"], opener)
    folder = tmp / "requests-readings"
    (folder / "p2-pair.baseline.json").write_text((folder / "p2-pair.json").read_text())
    text = requests.merge()
    rows = [line for line in text.splitlines() if line.startswith("| p2 |")]
    assert sorted(r.split("|")[2].strip() for r in rows) == ["pair", "pair-req"]
    assert "Left out p2-pair.baseline.json" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["tuned-p2-req.pth", "tuned-p2-req-helper.pth", "tuned-p2-req.json"])
def test_tag_with_a_missing_tuned_file_is_refused_before_reading(scoring, missing):
    tmp, _, _ = scoring
    (tmp / missing).unlink()
    with pytest.raises(SystemExit, match=missing.replace(".", r"\.")):
        requests.main(["--participant", "p2", "--tag", "req"])
    assert not (tmp / "requests-readings").exists() or not list((tmp / "requests-readings").iterdir())


@pytest.mark.parametrize("args", [["--tag", "untuned"], ["--tag", "req", "--reader", "chaplin-untuned"], ["--tag", "req", "--merge"],
                                  ["--tag", "REQ"], ["--tag", "a b"], ["--tag", "x" * 21]])
def test_more_tags_that_are_refused(scoring, args):
    with pytest.raises(SystemExit):
        requests.main(["--participant", "p2", *args])
    assert not (scoring[0] / "requests-readings").exists()


def test_compare_baseline_with_tagged_works_and_refuses_when_clips_differ(scoring, capsys):
    tmp, opener, _ = scoring
    requests.main(["--participant", "p2", "--reader", "pair"], opener)
    requests.main(["--participant", "p2", "--reader", "pair", "--tag", "req"], opener)
    folder = tmp / "requests-readings"
    (folder / "p2-pair.baseline.json").write_text((folder / "p2-pair.json").read_text())
    requests.main(["--compare", str(folder / "p2-pair.baseline.json"), str(folder / "p2-pair-req.json")])
    assert "FAIL: gain +0.0" in capsys.readouterr().out  # identical readings: no gain, and the check says so
    cut = json.loads((folder / "p2-pair-req.json").read_text())
    cut["clips"].pop(next(iter(cut["clips"])))
    (folder / "cut.json").write_text(json.dumps(cut))
    with pytest.raises(SystemExit, match="do not hold the same clips"):
        requests.main(["--compare", str(folder / "p2-pair.baseline.json"), str(folder / "cut.json")])


# --- 6. data completeness ----------------------------------------------------------------------------------------------------

def mutated(how):
    clips = everything()
    mine = [c for c in clips if c.meta["kind"] == "trainreq"]
    if how == "missing":
        clips.remove(mine[10])
    elif how == "doubled":
        clips.append(FakeClip("trainreq", "mouthed", mine[10].meta["phrase"], take=2))
    elif how == "aloud":
        mine[10].meta["mode"] = "aloud"
    elif how == "not silent":
        mine[10].meta["silent"] = False
    elif how == "tracked 89%":
        mine[10].meta["tracked"] = 0.89
    elif how == "untracked":
        del mine[10].meta["tracked"]
    elif how == "unknown phrase":
        mine[10].meta["phrase"] = "turn the oven off and set a timer"
    elif how == "command missing":
        clips.remove(next(c for c in clips if c.meta["kind"] == "command" and c.meta["mode"] == "mouthed"))
    elif how == "command only aloud":
        for c in clips:
            if c.meta["kind"] == "command" and c.meta["phrase"] == COMMANDS[3] and c.meta["mode"] == "mouthed":
                c.meta["mode"] = "aloud"
    return clips


WHY = {"missing": "149 takes", "doubled": "151 takes", "aloud": "not mouthed", "not silent": "not silent", "tracked 89%": "not silent or face not tracked",
       "untracked": "not silent or face not tracked", "unknown phrase": "needs one take of each", "command missing": "floor needs one mouthed take",
       "command only aloud": "floor needs one mouthed take"}


@pytest.mark.parametrize("stage", ["choose", "floor", "final"])
@pytest.mark.parametrize("how", list(WHY))
def test_every_stage_refuses_incomplete_or_bad_data_with_a_clear_message(lab, monkeypatch, stage, how):
    use(monkeypatch, mutated(how))
    with pytest.raises(SystemExit, match=WHY[how]):
        lab.run(stage)
    assert lab.fits == [] and lab.reads == [] and not list(lab.runs.iterdir())


def test_a_take_at_exactly_90_percent_tracked_is_kept(lab, monkeypatch):
    clips = everything()
    next(c for c in clips if c.meta["kind"] == "trainreq").meta["tracked"] = 0.9
    use(monkeypatch, clips)
    lab.run("choose")
    assert (lab.runs / "train-requests-choice.json").exists()


# --- 7. recorder -------------------------------------------------------------------------------------------------------------

def test_trainreq_queue_is_150_mouthed_takes_in_the_same_order_every_time():
    a, b = record.build_queue("trainreq"), record.build_queue("trainreq")
    assert a == b and len(a) == 150 and len({q[2] for q in a}) == 150
    assert all(q[:2] == ("trainreq", "mouthed") and q[3] == 1 for q in a)
    assert [q[2] for q in a] != TRAIN_REQUESTS  # shuffled by the fixed seed, not left in file order (a long run of one topic)


def test_thirds_are_whole_list_without_overlap_and_are_contiguous():
    whole = record.build_queue("trainreq")
    thirds = [record.build_queue("trainreq", n) for n in (1, 2, 3)]
    flat = [q for t in thirds for q in t]
    assert flat == whole and len({q[2] for q in flat}) == 150
    assert all(len(t) == 50 for t in thirds)


@pytest.mark.parametrize("kind, part", [("trainreq", "4"), ("trainreq", "0x"), ("request", "3"), ("command", "1"), ("all", "1"), ("classifier", "2")])
def test_an_out_of_range_part_is_refused(kind, part):
    with pytest.raises(SystemExit):
        record.main(["--participant", "p2", "--kind", kind, "--part", part])


def test_kind_all_never_queues_either_longer_request_kind():
    assert {q[0] for q in record.build_queue("all")} == {"command", "offlist", "idle", "classifier"}


def test_a_whole_trainreq_sitting_has_tuning_off(monkeypatch, tmp_path):
    made = []

    class Server:
        def serve_forever(self):
            raise KeyboardInterrupt

    @contextmanager
    def tracker():
        yield None

    monkeypatch.setattr("silent_dive.track.Tracker", tracker)
    monkeypatch.setattr(record, "RUNS", tmp_path)
    monkeypatch.setattr(record, "list_clips", lambda **_: [])
    monkeypatch.setattr(record, "make_server", lambda recorder, *_: made.append(recorder) or Server())
    monkeypatch.setattr(record.subprocess, "Popen", lambda *a, **k: pytest.fail("tuning started"))
    record.main(["--participant", "p2", "--kind", "trainreq"])
    assert len(made[0].queue) == 150 and made[0].state()["can_tune"] is False
    assert "Tuning is off" in made[0].act("tune", 0)["message"]


# --- 8. rule 1: what the stages write ----------------------------------------------------------------------------------------

def test_stage_files_hold_only_phrases_numbers_hashes_ids_mac_date_and_commit(lab, tmp_path):
    lab.run("choose", "--lighting", "desk lamp"), lab.run("floor"), lab.run("final")
    banned = [str(tmp_path), "/Users", "recordings", ".mp4", ".npy", ".npz", "landmark", "mouth.npy", "meta.json"]
    files = [p for p in lab.runs.glob("train-requests-*") if p.is_file()] + list((lab.runs / "train-requests-readings").glob("*.json"))
    assert len(files) >= 6
    for path in files:
        text = path.read_text()
        assert not [b for b in banned if b in text], path.name
    allowed = {"recipe", "words_right", "experiment", "mac", "date", "commit", "lighting", "passed", "threshold", "c_minus_b"}
    for name in ("choice", "floor"):
        saved = json.loads((lab.runs / f"train-requests-{name}.json").read_text())
        assert set(saved) <= allowed
        assert set(saved["experiment"]) == {"participant", "clips", "epochs", "lr", "recipe"}
        assert len(saved["experiment"]["clips"]) == 16 and len(saved["experiment"]["recipe"]) == 16
    for path in (lab.runs / "train-requests-readings").glob("*.json"):
        for rec in json.loads(path.read_text())["clips"].values():
            assert set(rec) == {"text", "ranked", "free"}


# --- fixes from the review ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["pooled", "pair_cv", "live_cv", "score"])
def test_older_experiments_never_see_either_kind_of_request(monkeypatch, tmp_path, name):
    module, seen = importlib.import_module(f"silent_dive.{name}"), []

    def stop(*args):  # split(clips, fold), or score.read_all(model, clips)
        seen.extend(args[1] if name == "score" else args[0])
        raise KeyboardInterrupt

    for weights in ("auto_avsr.pth", "chaplin.pth"):
        (tmp_path / weights).touch()
    monkeypatch.setattr(module, "WEIGHTS", tmp_path, raising=False)
    monkeypatch.setattr(module, "RUNS", tmp_path, raising=False)
    monkeypatch.setattr(module, "list_clips", lambda root, **_: everything())
    monkeypatch.setattr(module, "read_all" if name == "score" else "split", stop)
    monkeypatch.setattr("sys.argv", [name, *(["--participant", "p2"] if name == "score" else ["--participants", "p2", "--arms", "A"]
                                            if name == "pooled" else ["--participants", "p2"])])
    with pytest.raises(KeyboardInterrupt):
        module.main()
    assert {c.meta["kind"] for c in seen} == {"command", "classifier"}


@pytest.mark.parametrize("passed", [True, False])
def test_a_failed_floor_stays_visible_in_every_result(scoring, capsys, passed):
    tmp, opener, _ = scoring
    (tmp / "tuned-p2-req.json").write_text(json.dumps({"floor_passed": passed}))
    requests.main(["--participant", "p2"], opener)
    capsys.readouterr()
    requests.main(["--participant", "p2", "--tag", "req"], opener)
    assert ("--even-if-floor-fails" in capsys.readouterr().out) is not passed
    folder = tmp / "requests-readings"
    assert json.loads((folder / "p2-pair-req.json").read_text())["floor_passed"] is passed
    assert ("p2-pair-req: FLOOR FAILED" in requests.merge()) is not passed
    capsys.readouterr()
    requests.main(["--compare", str(folder / "p2-pair.json"), str(folder / "p2-pair-req.json")])
    out = capsys.readouterr().out
    assert ("FLOOR FAILED" in out) is not passed and "also needs the floor" in out


def test_only_helper_is_refused_outside_final(lab):
    for stage in ("choose", "floor"):
        with pytest.raises(SystemExit):
            lab.run(stage, "--only-helper")
    assert not lab.fits and not list(lab.runs.iterdir())


def test_paired_gap_is_c_minus_b_and_is_reported(lab, capsys):
    lab.text = lambda c, recipe: c.meta["phrase"] if recipe == "C" else ""
    lab.run("choose")
    assert json.loads((lab.runs / "train-requests-choice.json").read_text())["c_minus_b"] == [100, 100, 100]
    assert "C minus B, paired over the same held-out requests: +100.0 points" in capsys.readouterr().out


def test_side_figure_leaves_out_only_the_look_alikes(tmp_path, capsys):
    alike = requests.look_alikes()
    assert len(alike) == 10 and alike < set(REQUESTS)

    def save(name, right):
        path = tmp_path / name
        path.write_text(json.dumps({"clips": {f"c{i}": {"phrase": p, "text": p if right(p) else ""} for i, p in enumerate(REQUESTS)}}))
        return path

    before, after = save("a.json", lambda p: False), save("b.json", lambda p: p in alike)
    assert requests.compare(before, after)[0] > 0 and requests.compare(before, after, without=alike) == (0, 0, 0)
    requests.main(["--compare", str(before), str(after)])
    assert "without the 10 test requests most like a training request, gain +0.0 points" in capsys.readouterr().out
