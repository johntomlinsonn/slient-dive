"""Step 4 not-sure rules: verdict limits, logistic fit, the three rules, the split, the results text. Stand-in clips and
hand-made readings only: no video, no weights, no models, no GPU, no real readings file. Runs in seconds."""
import math
import random
import re

import numpy as np
import pytest

from silent_dive import not_sure, pooled
from silent_dive.phrases import COMMANDS
from silent_dive.rank import LOSE
from silent_dive.score import phrase_fold

INF = math.inf


class Fake:
    """Just what not_sure reads from a Clip: .meta and .id."""

    def __init__(self, phrase, kind="command", mode="mouthed", who="p1", take=1):
        self.meta = dict(phrase=phrase, kind=kind, mode=mode, participant=who, take=take)
        self.id = f"{who}-{phrase}-{kind}-{mode}-{take}"


def record(phrase, scores=(5.0, 3.0, 2.0, 1.0), free=0.0, text=None, right_first=True):
    """A saved reading: ranked best-first with `phrase` first (or second if not right_first), the free score, the text."""
    others = [c for c in COMMANDS if c != phrase][:3]
    names = [phrase, *others] if right_first else [others[0], phrase, *others[1:]]
    return {"ranked": [[n, s] for n, s in zip(names, scores)], "free": free, "text": phrase if text is None else text}


def world(who="p1", n_off=10, n_idle=10, wiggle=0.0):
    """Clips and readings: every command mouthed (right, clear margin), off-list phrases and idle takes (all wrong).
    Wrong answers have a small margin and a free reading that scores close to the best command."""
    clips, records = [], {}
    for k, p in enumerate(COMMANDS):
        c = Fake(p, who=who)
        clips.append(c)
        records[c.id] = record(p, (8.0 + wiggle * (k % 3), 3.0, 2.0, 1.0), free=1.0)
    for k in range(n_off):
        c = Fake(f"never on the list {k}", kind="offlist", who=who)
        clips.append(c)
        records[c.id] = record(COMMANDS[k % len(COMMANDS)], (3.0 + 0.1 * k, 2.9, 2.8, 1.0), free=2.5, text="something else")
    for k in range(n_idle):
        c = Fake(f"idle {k}", kind="idle", mode="silent", who=who)
        clips.append(c)
        records[c.id] = record(COMMANDS[k % len(COMMANDS)], (2.0, 1.9, 1.8, 1.0), free=1.5, text="")
    return clips, records


def items(who="p1", **kw):
    clips, records = world(who, **kw)
    return not_sure.items_of(clips, records)


# (1) verdict: the loop file's limits

def v(extra, drop, who=("p1", "p2")):
    """extra: right-refused points above today per person; drop: false-accept points below today per person."""
    today_r = {w: 10.0 for w in who}
    today_a = {w: 50.0 for w in who}
    return not_sure.verdict(today_r, {w: 10.0 + e for w, e in zip(who, extra)}, today_a,
                            {w: 50.0 - d for w, d in zip(who, drop)})


def test_limits_stay_as_agreed():
    assert not_sure.MAX_EXTRA_REFUSED == 2.0
    assert not_sure.MIN_DROP == 10.0


@pytest.mark.parametrize("extra,word", [(2.0, "PASS"), (2.1, "FAIL"), (0.0, "PASS"), (-5.0, "PASS")])
def test_extra_refused_boundary(extra, word):
    assert v((extra, extra), (20, 20)).startswith(f"Check 1: {word}.")


def test_one_person_over_the_limit_fails_check_1():
    out = v((0.0, 2.1), (20, 20))
    assert out.startswith("Check 1: FAIL.") and "Overall: FAIL." in out and "No better rule" in out


@pytest.mark.parametrize("drop,word", [(9.9, "FAIL"), (10.0, "PASS"), (10.1, "PASS")])
def test_mean_drop_boundary(drop, word):
    assert f"Check 2: {word}." in v((0, 0), (drop, drop))


def test_mean_reaches_limit_with_one_person_flat():
    assert "Check 2: PASS." in v((0, 0), (20.0, 0.0))


def test_one_person_rising_by_a_tenth_fails_despite_big_mean():
    out = v((0, 0), (40.0, -0.1))
    assert "Check 2: FAIL." in out and "Overall: FAIL." in out


def test_overall_pass_needs_both_checks():
    assert "Overall: PASS." in v((2.0, 2.0), (10.0, 10.0))
    assert "Overall: FAIL." in v((2.1, 0.0), (30.0, 30.0))
    assert "Overall: FAIL." in v((0.0, 0.0), (5.0, 5.0))


def test_verdict_signs_the_right_way_round():
    # judged refuses fewer (negative extra) and accepts more falsely (negative drop): both wrong-way numbers show
    out = not_sure.verdict({"p1": 10, "p2": 10}, {"p1": 5, "p2": 5}, {"p1": 20, "p2": 20}, {"p1": 30, "p2": 30})
    assert "-5.0" in out and "-10.0" in out and "Check 2: FAIL." in out


@pytest.mark.parametrize("which", range(4))
@pytest.mark.parametrize("bad", ["missing", "none"])
def test_missing_values_give_not_run(which, bad):
    args = [{"p1": 10.0, "p2": 10.0} for _ in range(4)]
    if bad == "missing":
        del args[which]["p2"]
    else:
        args[which]["p2"] = None
    assert "NOT RUN" in not_sure.verdict(*args)


def test_fewer_than_two_people_give_not_run():
    one = {"p1": 10.0}
    assert "NOT RUN" in not_sure.verdict(one, one, one, one)
    assert "NOT RUN" in not_sure.verdict({}, {}, {}, {})


def test_verdict_matches_the_rule_on_random_numbers():  # a seeded loop: hypothesis is not a dependency of the repo
    rng = random.Random(7)
    for _ in range(500):
        r1, r2, j1, j2, a1, a2, b1, b2 = (100 * rng.random() for _ in range(8))
        extra, drop = [j1 - r1, j2 - r2], [a1 - b1, a2 - b2]
        mean = sum(drop) / 2
        if any(abs(e - 2.0) < 1e-3 for e in extra) or abs(mean - 10.0) < 1e-3 or any(abs(d) < 1e-3 for d in drop):
            continue
        want = max(extra) <= 2.0 and mean >= 10.0 and min(drop) >= 0
        out = not_sure.verdict({"p1": r1, "p2": r2}, {"p1": j1, "p2": j2}, {"p1": a1, "p2": a2}, {"p1": b1, "p2": b2})
        assert ("Overall: PASS." in out) == want


# (2) the logistic regression

def separable(n=40, seed=0):
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 1, n)])
    y = (x[:, 0] > 0).astype(float)
    x[:, 0] += np.where(y == 1, 1.5, -1.5)  # push the classes apart on column 0; column 1 is noise
    return x, y


def logit(x, fit):
    mean, sd, w = fit
    return ((x - mean) / sd) @ w[:-1] + w[-1]


def test_fit_logistic_converges_with_sensible_signs():
    x, y = separable()
    fit = not_sure.fit_logistic(x, y)
    z = logit(x, fit)
    assert (z[y == 1] > 0).mean() >= 0.95 and (z[y == 0] < 0).mean() >= 0.95
    assert fit[2][0] > 0 and abs(fit[2][0]) > abs(fit[2][1])  # the informative column gets the big positive weight


def test_fit_logistic_flipped_labels_flip_the_sign():
    x, y = separable()
    assert not_sure.fit_logistic(x, 1 - y)[2][0] < 0


def test_fit_logistic_is_deterministic():
    x, y = separable()
    a, b = not_sure.fit_logistic(x, y), not_sure.fit_logistic(x.copy(), y.copy())
    for p, q in zip(a, b):
        assert np.array_equal(p, q)


def test_fit_logistic_constant_column_does_not_break():
    x, y = separable()
    x = np.column_stack([x, np.full(len(x), 3.0)])
    fit = not_sure.fit_logistic(x, y)
    assert np.isfinite(fit[2]).all() and fit[2].shape == (4,)


def test_fit_logistic_raises_when_it_cannot_converge(monkeypatch):
    x, y = separable()
    monkeypatch.setattr(not_sure, "STEPS", 0)  # zero Newton steps leave the start point, whose slope is not near zero
    with pytest.raises(RuntimeError, match="did not converge"):
        not_sure.fit_logistic(x, y)


def test_fit_logistic_raises_on_nan_input():
    x, y = separable()
    x[0, 0] = np.nan
    with pytest.raises((RuntimeError, np.linalg.LinAlgError)):
        not_sure.fit_logistic(x, y)


# (3) items

def test_items_of_counts_per_kind():
    its = items()
    count = lambda k: sum(i.kind == k for i in its)
    assert count("command") == len(COMMANDS) and count(not_sure.NEGATIVES[0]) == len(COMMANDS)
    assert count("off-list phrase") == 10 and count("idle") == 10


def test_items_of_skips_aloud_clips():
    clips = [Fake("open mail app", mode="aloud")]
    assert not_sure.items_of(clips, {clips[0].id: record("open mail app")}) == []


def test_right_command_off_the_list_removes_it_before_best_and_second():
    phrase = COMMANDS[0]
    c = Fake(phrase)
    rec = record(phrase, (9.0, 4.0, 3.0, 1.0), free=1.0)
    names = [r[0] for r in rec["ranked"]]
    plain = not_sure.item(c, rec, "command")
    off = not_sure.item(c, rec, not_sure.NEGATIVES[0])
    assert plain.right and plain.confidence == 8.0 and plain.inputs[0] == 5.0  # 9-1, 9-4
    assert not off.right  # the true command is gone, so the best cannot be it
    assert off.confidence == 4.0 - 1.0  # best is now 4.0 (was second)
    assert off.inputs[0] == 4.0 - 3.0 and off.inputs[2] == 4.0 - 1.0  # best-second and best-third, after removal
    assert names[0] == phrase


def test_off_list_item_errors_if_command_not_exactly_once():
    c = Fake(COMMANDS[0])
    rec = record("a phrase not in the ranked list")
    rec["ranked"][0][0] = COMMANDS[1]  # now COMMANDS[0] may be absent or doubled
    rec["ranked"] = [[n, s] for n, s in rec["ranked"] if n != COMMANDS[0]]
    with pytest.raises(ValueError, match="exactly once"):
        not_sure.item(c, rec, not_sure.NEGATIVES[0])


def test_wrong_first_is_not_right():
    c = Fake(COMMANDS[0])
    assert not not_sure.item(c, record(COMMANDS[0], right_first=False), "command").right


def test_still_lips_flag_and_infinite_confidence():
    c = Fake(COMMANDS[0])
    got = not_sure.item(c, record(COMMANDS[0], free=INF, text=""), "command")
    assert got.still and got.confidence == -INF
    assert np.isfinite(got.inputs).all()  # clipped, so the logistic fit never sees an infinity
    assert abs(got.inputs[1]) <= not_sure.CLIP


def test_word_distance_zero_for_matching_text_and_positive_otherwise():
    c = Fake(COMMANDS[0])
    assert not_sure.item(c, record(COMMANDS[0]), "command").inputs[3] == 0.0
    assert not_sure.item(c, record(COMMANDS[0], text="zzz"), "command").inputs[3] > 0.0


# (4) rules

def fitted(fit_items=None):
    return not_sure.Rules(fit_items if fit_items is not None else items())


@pytest.mark.parametrize("rule", not_sure.RULES)
def test_still_lips_refused_by_every_rule_whatever_else(rule):
    rules = fitted()
    for kind in ("command", *not_sure.NEGATIVES):
        for inputs in [(100.0, 40.0, 100.0, 0.0), (0.0, -40.0, 0.0, 9.0)]:
            still = not_sure.Item(Fake("x"), kind, True, True, INF, inputs)  # best is the right one, huge margin
            assert not rules.accepts(rule, still)
    still = not_sure.Item(Fake("x"), "idle", False, True, -INF, (100.0, 40.0, 100.0, 0.0))
    assert not rules.accepts("judged", still)
    assert rules.score(rule, still) == -INF


def test_rules_still_lips_with_judged_whichever_candidate_chosen():
    rules = fitted()
    for chosen in not_sure.CANDIDATES:
        rules.chosen = chosen
        still = not_sure.Item(Fake("x"), "command", True, True, 99.0, (99.0, 40.0, 99.0, 0.0))
        assert not rules.accepts("judged", still)


def test_still_clips_are_in_the_fit_without_breaking_it():
    its = items()
    clip = Fake(COMMANDS[0], who="p9")
    its.append(not_sure.item(clip, record(COMMANDS[0], free=INF, text=""), "command"))
    rules = fitted(its)
    assert all(np.isfinite(rules.thresholds[r]) for r in not_sure.RULES)


@pytest.mark.parametrize("rule", not_sure.RULES)
def test_threshold_refuses_at_most_about_five_percent_of_right_fitting_answers(rule):
    its = items(wiggle=0.37)
    rules = fitted(its)
    right = [i for i in its if i.right]
    refused = sum(not rules.accepts(rule, i) for i in right) / len(right)
    assert refused <= LOSE + 1e-9


def test_threshold_property_on_random_right_scores():
    rng = random.Random(11)
    for _ in range(60):
        vals = [rng.uniform(-20, 20) for _ in range(rng.randint(20, 60))]
        right = [not_sure.Item(Fake(COMMANDS[k % len(COMMANDS)]), "command", True, False, v, (v, v, v, 0.0))
                 for k, v in enumerate(vals)]
        wrong = [not_sure.Item(Fake("n"), "idle", False, False, -30.0, (-30.0, -30.0, -30.0, 3.0))] * 3
        rules = not_sure.Rules(right + wrong)
        for rule in ("today", "margin"):
            refused = sum(not rules.accepts(rule, i) for i in right) / len(right)
            assert refused <= LOSE + 1e-9


def test_today_is_best_minus_free_and_margin_is_best_minus_second():
    c = Fake(COMMANDS[0])
    rec = record(COMMANDS[0], (9.0, 4.0, 3.0, 1.0), free=2.5)
    got = not_sure.item(c, rec, "command")
    rules = fitted()
    assert rules.score("today", got) == 9.0 - 2.5
    assert rules.score("margin", got) == 9.0 - 4.0


def test_today_ignores_second_best_and_margin_ignores_free():
    rules = fitted()
    c = Fake(COMMANDS[0])
    a = not_sure.item(c, record(COMMANDS[0], (9.0, 4.0, 3.0, 1.0), free=2.5), "command")
    b = not_sure.item(c, record(COMMANDS[0], (9.0, 8.5, 3.0, 1.0), free=2.5), "command")
    d = not_sure.item(c, record(COMMANDS[0], (9.0, 4.0, 3.0, 1.0), free=-6.0), "command")
    assert rules.score("today", a) == rules.score("today", b)
    assert rules.score("margin", a) == rules.score("margin", d)
    assert rules.score("margin", a) != rules.score("margin", b)


def test_combined_score_is_the_logistic_of_the_inputs():
    rules = fitted()
    got = items()[0]
    mean, sd, w = rules.logistic
    assert rules.score("combined", got) == pytest.approx(float(((np.array(got.inputs) - mean) / sd) @ w[:-1] + w[-1]))


def test_chosen_is_the_candidate_with_fewer_fitting_false_accepts_and_ties_go_to_margin():
    rules = fitted()
    assert rules.chosen in not_sure.CANDIDATES
    best = min(rules.fit_accepts[r] for r in not_sure.CANDIDATES)
    assert rules.fit_accepts[rules.chosen] == best
    if rules.fit_accepts["margin"] == rules.fit_accepts["combined"]:
        assert rules.chosen == "margin"


def test_judged_follows_the_chosen_rule():
    rules = fitted()
    for chosen in not_sure.CANDIDATES:
        rules.chosen = chosen
        for i in items():
            assert rules.accepts("judged", i) == rules.accepts(chosen, i)


def test_rules_need_right_answers():
    with pytest.raises(ValueError, match="no right answers"):
        not_sure.Rules([i for i in items() if not i.right])


def test_clear_right_answers_are_accepted_and_wrong_ones_refused_on_the_easy_world():
    its = items()
    rules = fitted(its)
    for rule in ("today", "margin", "combined"):
        right = [i for i in its if i.right]
        wrong = [i for i in its if i.kind in not_sure.NEGATIVES]
        assert sum(rules.accepts(rule, i) for i in right) >= 0.9 * len(right)
        assert sum(rules.accepts(rule, i) for i in wrong) <= 0.1 * len(wrong)


# (5) evaluate: the folds

def test_evaluate_fits_never_include_a_heldout_fold_and_returns_splits_checked(monkeypatch):
    its = items()
    seen = []
    real = not_sure.Rules

    class Spy(real):
        def __init__(self, fit):
            seen.append(fit)
            super().__init__(fit)

    monkeypatch.setattr(not_sure, "Rules", Spy)
    answers, fitted_rules, checked = not_sure.evaluate(its, its)
    assert checked == 5 == len(fitted_rules) == len(seen)
    assert len(answers) == len(its)
    for k, fit in enumerate(seen):
        assert fit and all(phrase_fold(i.clip.meta["phrase"]) != k for i in fit)
        held = {i.clip.meta["phrase"] for i in its if phrase_fold(i.clip.meta["phrase"]) == k}
        assert held.isdisjoint(i.clip.meta["phrase"] for i in fit)
    for i, a in answers:  # each answer came from the rules fitted without its own fold
        assert set(a) == {*not_sure.RULES, "judged"}


def test_evaluate_calls_check_split_per_fold(monkeypatch):
    its = items()
    calls = []
    monkeypatch.setattr(not_sure, "check_split", lambda fit, test: (calls.append((len(fit), len(test))), pooled.check_split(fit, test))[1])
    not_sure.evaluate(its, its)
    assert len(calls) == 5 and all(f and t for f, t in calls)


def test_evaluate_raises_real_exception_when_a_phrase_is_on_both_sides():
    its = items()
    clip = Fake(COMMANDS[0])
    # a fitting item carrying a held-out phrase under a lying fold cannot happen through evaluate alone, so make the
    # split see it: pretend phrase_fold puts everything in fold 0 for fitting but the test phrase is also in fit.
    fit = [i for i in its]
    test = [i for i in its]
    with pytest.MonkeyPatch.context() as m:
        folds = iter(lambda: 0, 1)
        calls = {"n": 0}

        def fold(phrase):
            calls["n"] += 1
            return 0 if calls["n"] % 2 else 1  # inconsistent: the same phrase lands on both sides

        m.setattr(not_sure, "phrase_fold", fold)
        with pytest.raises(AssertionError, match="both sides"):
            not_sure.evaluate(fit, test)
    assert clip and folds


def test_check_split_is_pooleds_and_is_a_real_exception():
    assert not_sure.check_split is pooled.check_split
    with pytest.raises(AssertionError, match="both sides"):
        not_sure.check_split([Fake("go back")], [Fake("go back", take=2)])


def test_evaluate_cross_person_fits_on_others_only():
    own, other = items("p1"), items("p2")
    answers, _, checked = not_sure.evaluate(other, own)
    assert checked == 5 and len(answers) == len(own)
    assert all(i.clip.meta["participant"] == "p1" for i, _ in answers)


def test_evaluate_rejects_clips_in_no_fold(monkeypatch):
    its = items()
    # phrase_fold only gives 0..4, so drop a fold from the loop by a test item that lies about its fold
    monkeypatch.setattr(not_sure, "phrase_fold", lambda p: 7 if p == COMMANDS[0] else phrase_fold(p))
    with pytest.raises(RuntimeError, match="in no fold"):
        not_sure.evaluate(its, its)


# (6) measure

def test_measure_counts_hand_worked():
    mk = lambda kind, right: not_sure.Item(Fake("p" + kind), kind, right, False, 0.0, (0.0,) * 4)
    answers = [(mk("command", True), {"r": True}), (mk("command", True), {"r": False}), (mk("command", False), {"r": True}),
               (mk("command", False), {"r": False}), (mk("idle", False), {"r": True}), (mk("idle", False), {"r": False}),
               (mk("off-list phrase", False), {"r": True})]
    m = not_sure.measure(answers, "r")
    assert (m["right refused"]["n"], m["right refused"]["N"]) == (1, 2)
    assert (m["false accepts"]["n"], m["false accepts"]["N"]) == (2, 3)
    assert (m["idle"]["n"], m["idle"]["N"]) == (1, 2)
    assert (m["off-list phrase"]["n"], m["off-list phrase"]["N"]) == (1, 1)
    assert (m["wrong accepted"]["n"], m["wrong accepted"]["N"]) == (1, 4)  # wrong first AND accepted, of all commands
    assert m[not_sure.NEGATIVES[0]]["N"] == 0 and m[not_sure.NEGATIVES[0]]["rate"] is None


# (7) results

def test_results_text_has_checks_ranges_splits_and_no_home_path():
    its = {"p1": items("p1"), "p2": items("p2")}
    text = not_sure.results(its, ["Mac: M5 Pro, 48 GB, on the CPU. Seed: 3", "- runs/readings/A-p1.json: seed 0"], 3)
    assert "Check 1:" in text and "Check 2:" in text and "Overall:" in text
    assert "Check 3: PASS, 20 splits checked" in text  # 2 people x (own + cross) x 5 folds
    assert "Mac: M5 Pro" in text and "Seed: 3" in text and "runs/readings/A-p1.json" in text
    assert "95% ranges of the drop" in text and "Paired bootstrap" in text
    assert "to " in text and "%" in text
    for who in ("p1", "p2"):
        for rule in (*not_sure.RULES, "judged"):
            assert f"| {who} | {rule} |" in text
    assert "decides nothing" in text
    assert not re.search(r"/Users/|/home/|C:\\\\", text)
    assert str(not_sure.ROOT if hasattr(not_sure, "ROOT") else "/Users") not in text


def test_results_with_one_person_has_no_cross_section_and_check_not_run():
    text = not_sure.results({"p1": items("p1")}, [], 0)
    assert "NOT RUN" in text and "Fitted on the other person" not in text
    assert "Check 3: PASS, 5 splits checked" in text


def test_results_is_deterministic_for_one_seed_apart_from_the_clock():
    its = {"p1": items("p1"), "p2": items("p2")}
    strip = lambda t: "\n".join(t.splitlines()[1:])  # first line holds the time
    assert strip(not_sure.results(its, [], 0)) == strip(not_sure.results(its, [], 0))


def test_drop_ranges_zero_when_rules_agree():
    its = items()
    answers, _, _ = not_sure.evaluate(its, its)
    forced = [(i, {**a, "judged": a["today"]}) for i, a in answers]
    assert "mean +0.0 (+0.0 to +0.0)" in not_sure.drop_ranges({"p1": forced, "p2": forced}, 0)


def test_main_refuses_a_folder_in_out(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["not_sure", "--out", "sub/x.md"])
    with pytest.raises(SystemExit, match="without a folder"):
        not_sure.main()
