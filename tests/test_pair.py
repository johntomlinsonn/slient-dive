from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from silent_dive import pair


class Model:
    """Reads fixed texts, and scores each text as given (others -50)."""

    def __init__(self, reads, scores):
        self.reads, self.scores = reads, scores
        self.beam = lambda enc: [SimpleNamespace(yseq=torch.tensor([i])) for i in range(len(reads))]

    def encode(self, crops):
        return crops

    def greedy(self, enc):
        return "something"

    def text(self, ids):
        return self.reads[ids[0]]

    def log_probs(self, enc, texts):
        s = torch.tensor([float(self.scores.get(t, -50)) for t in texts])
        return s, s


def test_the_highest_sum_wins(monkeypatch):
    main = Model(["open naps", "open maps"], {"open naps": -4, "open maps": -5})  # alone it reads "open naps"
    monkeypatch.setattr(pair, "_helper", Model(["go back", ""], {"open naps": -30, "open maps": -6, "go back": -9}))
    ranker = SimpleNamespace(model=main, commands=["open maps", "go back"])
    with ThreadPoolExecutor(1) as pool:  # a thread stands in for the helper's process
        assert pair.read_together(ranker, pool, None, [("go back", -1.0), ("open maps", -5.0)]) == ("open maps", ["go back", "open maps"])
        assert pair.read_together(ranker, pool, None, [("go back", -3.0), ("open maps", -5.0)])[1] == ["open maps", "go back"]
