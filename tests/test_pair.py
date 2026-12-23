from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from silent_dive import pair


class Model:
    """Reads fixed texts, and scores each text as given (others -50)."""

    def __init__(self, reads, scores):
        self.reads, self.scores = reads, scores
        self.beam = lambda enc: [SimpleNamespace(yseq=torch.tensor([i])) for i in range(len(reads))]

    def encoded(self, crops):
        return self.encode(crops)

    def encode(self, crops):
        return crops

    def greedy(self, enc):
        return "something"

    def text(self, ids):
        return self.reads[ids[0]]

    def ctc_log_probs(self, enc, texts):
        return self.log_probs(enc, texts)[1]

    def log_probs(self, enc, texts):
        s = torch.tensor([float(self.scores.get(t, -50)) for t in texts])
        return s, s


def test_the_highest_sum_wins(monkeypatch):
    main = Model(["open naps", "open maps"], {"open naps": -4, "open maps": -5})  # alone it reads "open naps"
    monkeypatch.setattr(pair, "_helper", Model(["go back", ""], {"open naps": -30, "open maps": -6, "go back": -9}))
    ranker = SimpleNamespace(model=main, commands=["open maps", "go back"])
    with ThreadPoolExecutor(1) as pool:  # a thread stands in for the helper's process
        assert pair.read_together(ranker, pool, None) == ["open maps", "open naps", "go back"]
        assert pair.rank_together(ranker, pool, None, ["go back", "open maps"]) == ([("open maps", -5.0), ("go back", -50.0)], -50.0)


def test_a_long_list_that_the_models_shorten_differently(monkeypatch):
    monkeypatch.setattr("silent_dive.rank.SHORTLIST", 2)
    monkeypatch.setattr(pair, "_helper", Model([], {"a": -9, "b": -1, "c": -2}))
    ranker = SimpleNamespace(model=Model([], {"a": -1, "b": -2, "c": -9}))
    with ThreadPoolExecutor(1) as pool:
        assert [c for c, _ in pair.rank_together(ranker, pool, None, ["a", "b", "c", "d"])[0]] == ["b", "a"]


def test_a_clip_is_encoded_once_only_while_someone_waits():
    import numpy as np

    from silent_dive.models import Chaplin

    model, runs = Chaplin.__new__(Chaplin), []
    model.device, model.beam = "cpu", SimpleNamespace()
    model.encode = lambda crops: runs.append(1) or crops.sum()
    a, b = np.zeros((2, 3), np.uint8), np.ones((2, 3), np.uint8)
    model.encoded(a), model.encoded(a)
    assert len(runs) == 2  # an experiment may have changed the weights
    runs.clear()
    model.quick(5)
    assert (model.beam.beam_size, model.beam.pre_beam_size) == (5, 7)
    assert model.encoded(a) == model.encoded(a.copy()) == 0 and len(runs) == 1
    assert model.encoded(b) == 6 and len(runs) == 2
