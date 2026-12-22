"""Step 3 pooled tuning: the split, the shares, the target and the verdict. Stand-in clips only: no video, no weights."""
import pytest
import random

from silent_dive import pooled
from silent_dive.phrases import COMMANDS, FOLDS
from silent_dive.score import phrase_fold


class Fake:
    """Just what pooled.py reads from a Clip: .meta and .id."""

    def __init__(self, phrase, kind="command", mode="mouthed", who="p1", take=1):
        self.meta = dict(phrase=phrase, kind=kind, mode=mode, participant=who, take=take)
        self.id = f"{who}-{phrase}-{kind}-{mode}-{take}"


def everyone(who, takes=2):
    return [Fake(p, mode=m, who=who, take=t) for p in COMMANDS for m in ("aloud", "mouthed") for t in range(takes)]


# (1) the split

@pytest.mark.parametrize("fold", range(5))
def test_split_never_shares_a_phrase_for_either_person_or_both(fold):
    for clips in (everyone("p1"), everyone("p2"), everyone("p1") + everyone("p2")):
        fit, test = pooled.split(clips, fold)
        assert fit and test
        assert {c.meta["phrase"] for c in fit}.isdisjoint(c.meta["phrase"] for c in test)
        assert {c.meta["phrase"] for c in test} == set(FOLDS[fold])
        pooled.check_split(fit, test)


def test_folds_cover_every_clip_once_on_the_test_side():
    clips = everyone("p1") + everyone("p2")
    tested = [c.id for f in range(5) for c in pooled.split(clips, f)[1]]
    assert sorted(tested) == sorted(c.id for c in clips)


def test_split_trains_only_on_aloud_and_mouthed_training_kinds():
    clips = [Fake("open mail app", kind="demo"), Fake("open mail app", kind="offlist"),
             Fake("open mail app", mode="idle"), Fake("close this tab")]
    fit, _ = pooled.split(clips, phrase_fold("open mail app") + 2)  # fold 2 held out: "close this tab" (fold 1) trains
    assert [c.meta["phrase"] for c in fit] == ["close this tab"]
    assert all(c.meta["kind"] in ("command", "sample", "classifier") and c.meta["mode"] in pooled.MODES for c in fit)


def test_check_split_raises_when_a_test_phrase_is_in_training():
    fit, test = [Fake("open mail app"), Fake("close this tab")], [Fake("open mail app", who="p2")]
    with pytest.raises(AssertionError, match="open mail app"):
        pooled.check_split(fit, test)
    pooled.check_split(fit[1:], test)


def words(rng, n):
    return list({"".join(rng.choices("abcdefg ", k=rng.randint(1, 12))) for _ in range(n)})


def test_split_property_random_phrases():
    rng = random.Random(1)
    for _ in range(200):
        phrases, kind, fold = words(rng, rng.randint(1, 40)), rng.choice(["command", "sample", "classifier", "offlist"]), rng.randrange(5)
        clips = [Fake(p, kind=kind, who=w, take=t) for p in phrases for w in ("p1", "p2") for t in (1, 2)]
        fit, test = pooled.split(clips, fold)
        pooled.check_split(fit, test)
        assert {c.meta["phrase"] for c in test} == {p for p in phrases if phrase_fold(p) == fold}


# (2) share_of

def test_share_picks_whole_phrases_and_keeps_every_take():
    fit = [Fake(p, take=t, mode=m) for p in COMMANDS[:40] for t in (1, 2) for m in ("aloud", "mouthed")]
    part = pooled.share_of(fit, 50)
    chosen = {c.meta["phrase"] for c in part}
    assert len(chosen) == 20
    assert [c for c in fit if c.meta["phrase"] in chosen] == part  # every take, original order
    assert pooled.share_of(fit, 50) == part


def test_shares_are_nested_25_in_50_in_75():
    fit = [Fake(p, take=t) for p in COMMANDS for t in (1, 2)]
    ids = {s: {c.id for c in pooled.share_of(fit, s)} for s in pooled.SHARES}
    assert ids[25] < ids[50] < ids[75] < {c.id for c in fit}


def test_share_property():
    rng = random.Random(2)
    for _ in range(100):
        phrases, takes = words(rng, rng.randint(1, 60)), rng.randint(1, 3)
        fit = [Fake(p, take=t) for p in phrases for t in range(takes)]
        seen = {}
        for pct in (25, 50, 75):
            part = pooled.share_of(fit, pct)
            chosen = {c.meta["phrase"] for c in part}
            assert 1 <= len(chosen) <= len(phrases)
            assert len(part) == len(chosen) * takes
            seen[pct] = chosen
        assert seen[25] <= seen[50] <= seen[75]


# (3) target

def test_target_keeps_only_mouthed_commands_and_samples():
    clips = [Fake("a", "command", "mouthed"), Fake("b", "sample", "mouthed"), Fake("c", "command", "aloud"),
             Fake("d", "classifier", "mouthed"), Fake("e", "offlist", "mouthed"), Fake("f", "demo", "mouthed"),
             Fake("g", "command", "idle")]
    assert [c.meta["phrase"] for c in pooled.target(clips)] == ["a", "b"]


# (4) verdict

def acc(a1, a2, b1, b2):
    return {"A-p1": a1, "A-p2": a2, "B-p1": b1, "B-p2": b2}


def v(gain1, gain2):
    return pooled.verdict(acc(0.5, 0.5, 0.5 + gain1 / 100, 0.5 + gain2 / 100), ["p1", "p2"])


def test_limit_is_three_points():
    assert pooled.MIN_GAIN == 3.0


@pytest.mark.parametrize("gain,word", [(2.9, "FAIL"), (3.0, "PASS"), (3.1, "PASS")])
def test_mean_gain_boundary(gain, word):
    assert v(gain, gain).startswith(f"Check 1: {word}.")


def test_one_person_dropping_fails_even_with_big_mean():
    assert v(10.0, -0.1).startswith("Check 1: FAIL.")


def test_mean_not_each_person_must_reach_the_limit():
    assert v(6.0, 0.0).startswith("Check 1: PASS.")  # mean 3.0, nobody below 0


def test_equal_scores_fail_and_losses_fail():
    assert v(0, 0).startswith("Check 1: FAIL.")
    assert v(-5, -5).startswith("Check 1: FAIL.")


@pytest.mark.parametrize("missing", ["A-p1", "A-p2", "B-p1", "B-p2"])
def test_missing_arm_is_not_run(missing):
    a = acc(0.5, 0.5, 0.9, 0.9)
    del a[missing]
    assert "NOT RUN" in pooled.verdict(a, ["p1", "p2"])
    assert "NOT RUN" in pooled.verdict({}, ["p1", "p2"])
    assert "NOT RUN" in pooled.verdict({"C-p1": 0.9, "D25-p1": 0.9}, ["p1", "p2"])


def test_verdict_property_matches_rule():
    rng = random.Random(3)
    for _ in range(300):
        a1, a2, b1, b2 = (rng.random() for _ in range(4))
        g1, g2 = 100 * (b1 - a1), 100 * (b2 - a2)
        if abs((g1 + g2) / 2 - 3.0) < 1e-4 or abs(min(g1, g2)) < 1e-4:
            continue  # on the line itself: covered exactly above
        want = "PASS" if (g1 + g2) / 2 >= 3.0 and min(g1, g2) >= 0 else "FAIL"
        assert pooled.verdict(acc(a1, a2, b1, b2), ["p1", "p2"]).startswith("Check 1: " + want)
