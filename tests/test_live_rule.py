"""Step 5 live rule: what each rule accepts, the thresholds, the verdict limits, the split check, the results text.
Hand-made readings only: no video, no weights, no models, no GPU."""
import math

import pytest

from silent_dive import live_cv, live_rule
from silent_dive.live_rule import LIVE, LIVE_OLD, PLAIN, PLAIN_OLD, SPLITS
from silent_dive.not_sure import NEGATIVES
from silent_dive.phrases import COMMANDS
from silent_dive.score import phrase_fold


def record(phrase, kind="command", best=None, score=8.0, free=0.0, rough=None, first=None):
    """A saved reading: `best` leads by the main model's score, `first` by both models (the same one unless given)."""
    best = best or phrase
    others = [c for c in COMMANDS if c not in (phrase, best)][:2]
    together = [[best, score], [others[0], 1.0], [others[1], 0.5]]
    if first:
        together.insert(0, [first, score - 1])
    return {"kind": kind, "phrase": phrase, "together": together, "free": free, "rough": best if rough is None else rough}


def saved():
    """One person: every command read right, off-list phrases whose rough reading fits nothing, idle takes."""
    clips = {f"c{n}": record(p, score=8.0 + n % 3) for n, p in enumerate(COMMANDS)}
    clips |= {f"o{n}": record(f"never listed {n}", "offlist", COMMANDS[n], 9.5, rough="zzzz") for n in range(10)}
    clips |= {f"i{n}": record(f"idle {n}", "idle", COMMANDS[n], free=-math.inf, rough="") for n in range(10)}
    folds = {str(k): {"training_phrases": [r["phrase"] for r in clips.values() if phrase_fold(r["phrase"]) != k],
                      "splits_checked": 2} for k in range(5)}
    return {"folds": folds, "clips": clips}


@pytest.mark.parametrize("change, plain, live", [
    ({}, True, True),
    ({"score": 1.5}, False, False),  # below the threshold
    ({"free": -math.inf}, False, False),  # still lips
    ({"rough": "zzzz"}, True, False),  # the best command is nothing like the rough reading
    ({"first": COMMANDS[-1]}, True, False),  # both models together prefer another command
], ids=["clear", "low confidence", "still lips", "unlike the rough reading", "models disagree"])
def test_what_each_rule_accepts(change, plain, live):
    i = live_rule.item(record(COMMANDS[0], **change), "command")
    assert (live_rule.accepts(i, 5.0, live=False), live_rule.accepts(i, 5.0, live=True)) == (plain, live)


def test_taking_the_right_command_off_the_list_leaves_a_wrong_answer():
    i = live_rule.item(record(COMMANDS[0]), NEGATIVES[0])
    assert not i.right and i.confidence == 1.0  # the runner-up's score


@pytest.mark.parametrize("extra, drop, word", [
    ((5.0, 5.0), (10.0, 10.0), "PASS"),  # exactly on the limits
    ((5.1, 0.0), (10.0, 10.0), "FAIL"),
    ((0.0, 0.0), (10.0, 9.0), "FAIL"),  # the average is short
    ((0.0, 0.0), (20.0, 9.9), "FAIL"),  # p2 alone is short
    ((0.0, 0.0), (30.0, -0.1), "FAIL"),  # somebody got worse
])
def test_verdict_limits(extra, drop, word):
    people = ("p1", "p2")
    said = live_rule.verdict(dict.fromkeys(people, 10.0), {w: 10 + e for w, e in zip(people, extra)},
                             dict.fromkeys(people, 50.0), {w: 50 - d for w, d in zip(people, drop)})
    assert f"Overall: {word}." in said


def test_verdict_needs_both_people_and_a_clean_split():
    one, two = {"p1": 0.0}, {"p1": 0.0, "p2": 0.0}
    assert "NOT RUN" in live_rule.verdict(one, one, one, one)
    good = {"p1": 50.0, "p2": 50.0}
    assert "Overall: PASS" in live_rule.verdict(two, two, good, two)
    assert "Overall: FAIL" in live_rule.verdict(two, two, good, two, splits_ok=False)


def test_a_phrase_trained_on_is_never_scored():
    s = saved()
    assert live_rule.count_splits(s["folds"], s["clips"]) == SPLITS / 2
    s["folds"][str(phrase_fold(COMMANDS[0]))]["training_phrases"].append(COMMANDS[0])
    with pytest.raises(AssertionError, match="trained on a phrase"):
        live_rule.count_splits(s["folds"], s["clips"])


def test_carried_over_rules_are_left_out_without_a_threshold():
    items = live_rule.items_of(saved()["clips"])
    answers, thresholds = live_rule.evaluate(items, None)
    assert len(answers) == len(items) and None not in thresholds.values()
    assert set(answers[0][1]) == {PLAIN, LIVE}
    assert set(live_rule.evaluate(items, 5.0)[0][0][1]) == {PLAIN, LIVE, PLAIN_OLD, LIVE_OLD}


def test_results_text():
    text = live_rule.results({"p1": saved(), "p2": saved()}, {"p1": 5.0, "p2": None}, [], seed=0)
    assert "Overall: PASS. The live rule becomes the baseline." in text
    assert f"Check 4: PASS, {SPLITS} training sets checked" in text
    assert "NOT MEASURED: runs/tuned-p2.json" in text


def test_every_recorded_command_can_be_picked():
    commands = live_cv.candidates()
    assert set(COMMANDS) <= set(commands) and len(commands) == len(set(commands))
