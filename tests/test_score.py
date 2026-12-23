import numpy as np
import pytest
import torch

from silent_dive import score
from silent_dive.clip import list_clips, save_clip
from silent_dive.phrases import FOLDS, OFF_LIST
from silent_dive.rank import NOT_SURE, LipRanker, pick_threshold


def test_edits_counts_wrong_missing_and_extra():
    assert score.edits("open the calendar".split(), "open calendar".split()) == 1
    assert score.edits("open mail".split(), "open the male".split()) == 2
    assert score.edits([], ["hi"]) == 1


def test_word_accuracy_is_one_minus_wer():
    acc, low, high = score.word_accuracy([("open mail app", "Open mail app."), ("next tab", "text")])
    assert acc == pytest.approx(1 - 2 / 5) and low <= acc <= high


def test_threshold_refuses_at_most_five_percent():
    right = list(range(100))
    t = pick_threshold(right)
    assert sum(r < t for r in right) == 5


def clip(root, phrase, kind, mode="mouthed"):
    meta = dict(phrase=phrase, mode=mode, kind=kind, participant="p1", session="s", take=1)
    return save_clip(np.zeros((2, 16, 16, 3), np.uint8), [0, 0.04], np.zeros((2, 478, 2)), meta, root=root)


def test_ranking_numbers(tmp_path):
    records = {}
    for i, phrase in enumerate(p for f in FOLDS for p in f):
        best = "open safari" if i == 0 else phrase  # one mistake
        ranked = [(best, -5.0), (phrase if i == 0 else "open maps", -30.0), ("open notes", -40.0)]
        records[clip(tmp_path, phrase, "command").id] = {"text": phrase, "seconds": 1, "ranked": ranked, "free": -4.0}
    for p, s in zip(OFF_LIST, [-5.0] + [-60.0] * 9):  # one off-list phrase looks like a command
        records[clip(tmp_path, p, "offlist").id] = {"text": "", "seconds": 1, "ranked": [("open maps", s)], "free": -4.0}
    c = clip(tmp_path, "open the calendar", "classifier")  # wrong on the full list, right among the 10
    records[c.id] = {"text": "", "seconds": 1, "ranked": [("open maps", -5.0), ("open the calendar", -6.0)], "free": -4.0}
    clips = list_clips(tmp_path)
    r = score.ranking(clips, records)
    assert (r["right first"]["n"], r["right first"]["N"]) == (49, 50)
    assert r["right in top 3"]["n"] == 50
    assert r["false accept, command off the list"]["n"] == 1  # only the clip already misread
    table = "\n".join(score.rank_report("m", {"clips": records}, clips))
    assert "false accept, off-list phrase | 10% (1/10" in table
    assert "10 baseline commands | 100% (1/1" in table


def test_ranker_says_not_sure(monkeypatch):
    class C:
        def mouth(self):
            return None

    monkeypatch.setattr("silent_dive.rank.score_commands", lambda *_: ([("a", -9.0), ("b", -10.0), ("c", -11.0), ("d", -12.0)], -5.0))
    assert LipRanker(None, threshold=-3.0).rank(C()) == NOT_SURE
    assert [p for p, _ in LipRanker(None, threshold=-4.0).rank(C())] == ["a", "b", "c"]


def test_tuning_never_trains_on_a_test_phrase(tmp_path, monkeypatch):
    from concurrent.futures import Future

    from silent_dive import tune

    for f in FOLDS:
        for p in f[:2]:
            clip(tmp_path, p, "command", "aloud"), clip(tmp_path, p, "command"), clip(tmp_path, p, "classifier")
    clip(tmp_path, OFF_LIST[0], "offlist")
    for p in (FOLDS[0][0], "make me a website", "make me a website"):  # live takes, one of them a trained command
        clip(tmp_path, p, "live", "live")

    class Readers:
        def submit(self, fn, weights, clips, commands):
            trained = tune.torch.load(weights)["phrases"]
            assert OFF_LIST[0] not in trained and not {c.meta["phrase"] for c in clips} & set(trained)
            done = Future()
            done.set_result({c.id: {} for c in clips})
            return done

    monkeypatch.setattr(tune, "train", lambda model, start, clips: {"phrases": [c.meta["phrase"] for c in clips]})
    monkeypatch.setattr(tune, "READINGS", tmp_path / "out")
    clips = list_clips(tmp_path)
    for modes in (("aloud", "mouthed"), ("aloud", "mouthed", "live")):
        assert len(tune.cross_validate("t", None, {}, clips, modes, Readers())) == len(clips) == 34


@pytest.mark.parametrize("reading, sure", [("open map", True), ("", False)])
def test_still_lips_are_never_a_command(reading, sure):
    class Model:
        def encoded(self, crops):
            return self.encode(crops)

        def encode(self, crops):
            return crops

        def greedy(self, enc):
            return reading

        def log_probs(self, enc, texts):
            scores = torch.tensor([{"open maps": -16.0, "go back": -20.0}.get(t, -13.0) for t in texts])
            return scores, scores

    class C:
        def mouth(self):
            return None

    ranker = LipRanker(Model(), threshold=-8.0, commands=["go back", "open maps"])
    assert ranker.rank(C()) == ([("open maps", -16.0), ("go back", -20.0)] if sure else NOT_SURE)
