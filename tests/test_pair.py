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
        ranked, _ = pair.rank_together(ranker, pool, None, ["a", "b", "c", "d"])
        # Union of top-2 shortlists is {a, b, c}; with 0.4*main + 0.6*helper:
        # b=-1.4, c=-4.8, a=-5.8 (neither a nor c is dropped or penalized with -1e4).
        assert [c for c, _ in ranked] == ["b", "c", "a"]


def test_map_autoavsr_state_dict_is_exact_and_idempotent():
    from silent_dive.models import map_autoavsr_state_dict

    raw = {
        "frontend.frontend3D.0.weight": torch.ones(1),
        "proj_encoder.weight": torch.ones(2),
        "proj_encoder.bias": torch.ones(3),
        "encoder.encoders.0.self_attn.linear_q.weight": torch.ones(4),
        "decoder.output_layer.weight": torch.ones(5),
    }
    mapped = map_autoavsr_state_dict(raw)
    assert set(mapped) == {
        "encoder.frontend.frontend3D.0.weight",
        "encoder.embed.0.weight",
        "encoder.embed.0.bias",
        "encoder.encoders.0.self_attn.linear_q.weight",
        "decoder.output_layer.weight",
    }
    assert map_autoavsr_state_dict(mapped).keys() == mapped.keys()


def test_in_process_helper_executor_contract_and_quick(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.quick_beam = None

        def quick(self, beam):
            self.quick_beam = beam

    fake = FakeModel()
    monkeypatch.setattr(pair, "load_autoavsr_in_chaplin", lambda weights=None, device="cpu": fake)

    with pair.start_helper(None) as helper:
        assert isinstance(helper, pair.InProcessHelper)
        assert helper.model is fake
        assert pair._helper is fake
        assert helper._processes == {}
        assert helper.submit(lambda x, y=1: x + y, 2, y=3).result() == 5
        main = FakeModel()
        pair.quick(SimpleNamespace(model=main), helper, 6)
        assert main.quick_beam == 6 and fake.quick_beam == 6
    assert pair._helper is None


def test_read_together_in_process_quick_and_tta(monkeypatch):
    import numpy as np

    captured = []

    def fake_dual(models_and_encs, **kwargs):
        captured.append(([(m.name, e.shape, w) for m, e, w in models_and_encs], kwargs))
        return [SimpleNamespace(yseq=torch.tensor([3, 1, 2, 3])), SimpleNamespace(yseq=torch.tensor([3, 1, 3]))]

    monkeypatch.setattr(pair, "fast_dual_beam_search", fake_dual)

    class FakeReal:
        def __init__(self, name, quick=False, beam_size=40):
            self.name = name
            self._quick = quick
            self.beam = SimpleNamespace(beam_size=beam_size)
            self.model = SimpleNamespace(decoder=object(), ctc=object())
            self.tokens = ["<blank>", "hello", "world", "<eos>"]
            self.eos = 3
            self.encode_calls = []

        def encode(self, crops):
            self.encode_calls.append(crops.copy())
            return torch.zeros(len(crops), 4)

        def encoded(self, crops):
            return self.encode(crops)

        def text(self, ids):
            return " ".join(self.tokens[i] for i in ids if 0 < i < self.eos)

    crops = np.arange(2 * 4 * 4, dtype=np.uint8).reshape(2, 4, 4)

    # Full mode (_quick=False, beam_size=40) -> 4-view horizontal-flip TTA
    main_full, helper_full = FakeReal("chaplin", quick=False, beam_size=40), FakeReal("auto_avsr")
    out_full = pair.read_together(SimpleNamespace(model=main_full), SimpleNamespace(model=helper_full), crops)
    assert out_full == ["hello world", "hello"]
    views, kw = captured[-1]
    assert len(views) == 4
    assert [v[0] for v in views] == ["chaplin", "chaplin", "auto_avsr", "auto_avsr"]
    assert [v[2] for v in views] == [
        pair.CHAPLIN_WEIGHT / 2,
        pair.CHAPLIN_WEIGHT / 2,
        pair.HELPER_WEIGHT / 2,
        pair.HELPER_WEIGHT / 2,
    ]
    assert kw["beam_size"] == 40 and kw["lm_weight"] == 0.2 and kw["prob_space"] is False
    assert np.array_equal(main_full.encode_calls[1], crops[:, :, ::-1])

    # Quick mode (_quick=True, beam_size=5) -> 2-view fast beam search with beam=max(5, 8)=8
    main_q, helper_q = FakeReal("chaplin", quick=True, beam_size=5), FakeReal("auto_avsr", quick=True, beam_size=5)
    out_q = pair.read_together(SimpleNamespace(model=main_q), SimpleNamespace(model=helper_q), crops)
    assert out_q == ["hello world", "hello"]
    views, kw = captured[-1]
    assert len(views) == 2
    assert [v[0] for v in views] == ["chaplin", "auto_avsr"]
    assert [v[2] for v in views] == [pair.CHAPLIN_WEIGHT, pair.HELPER_WEIGHT]
    assert kw["beam_size"] == 8 and kw["lm_weight"] == 0.2 and kw["prob_space"] is False


def test_encoded_caches_with_module_and_invalidates_on_weight_reload():
    import numpy as np

    from silent_dive.models import Chaplin

    model, runs = Chaplin.__new__(Chaplin), []
    model.device = "cpu"
    model.model = torch.nn.Linear(2, 2).eval()
    model.encode = lambda crops: runs.append(1) or float(model.model.weight.sum())
    a = np.zeros((2, 3), np.uint8)

    first = model.encoded(a)
    assert model.encoded(a.copy()) == first and len(runs) == 1

    # Weight reload via load_state_dict invalidates the cache safely
    with torch.no_grad():
        new_sd = {"weight": model.model.weight + 1.0, "bias": model.model.bias.clone()}
    model.model.load_state_dict(new_sd, strict=False)
    second = model.encoded(a)
    assert second != first and len(runs) == 2

    # Training mode never caches
    model.model.train()
    model.encoded(a)
    model.encoded(a)
    assert len(runs) == 4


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



def test_audit_inprocess_helper_lifecycle_and_rank_nan_and_assign_reload(monkeypatch):
    import numpy as np
    import pytest

    from silent_dive import rank
    from silent_dive.models import Chaplin

    # 1) InProcessHelper shutdown releases model and refuses new submits; two helpers don't alias
    m1, m2 = SimpleNamespace(tag="m1"), SimpleNamespace(tag="m2")
    seq = iter([m1, m2])
    monkeypatch.setattr(pair, "load_autoavsr_in_chaplin", lambda *a, **k: next(seq))
    h1, h2 = pair.InProcessHelper(), pair.InProcessHelper()
    assert h1.submit(lambda: pair._helper.tag).result() == "m1"
    assert h2.submit(lambda: pair._helper.tag).result() == "m2"
    h2.shutdown()
    assert h2.model is None
    with pytest.raises(RuntimeError, match="shutdown"):
        h2.submit(lambda: 1)
    assert h1.submit(lambda: pair._helper.tag).result() == "m1"
    h1.shutdown()

    # 2) rank._score_list never promotes NaN to 0.0
    fake_m = SimpleNamespace(
        encoded=lambda c: c,
        greedy=lambda e: "hi",
        log_probs=lambda e, texts: (
            torch.tensor([-5.0, float("nan"), -1.0]),
            torch.tensor([-5.0, float("nan"), -1.0]),
        ),
    )
    ranked, _ = rank._score_list(fake_m, np.zeros((2, 2), np.uint8), ["a", "b"])
    assert ranked[0][0] == "a" and dict(ranked)["b"] == -1e4

    # 3) Chaplin.encoded invalidates cache on assign=True state_dict reload
    model, runs = Chaplin.__new__(Chaplin), []
    model.device = "cpu"
    model.model = torch.nn.Linear(2, 2).eval()
    model.encode = lambda crops: runs.append(1) or float(model.model.weight.sum())
    a = np.zeros((2, 3), np.uint8)
    first = model.encoded(a)
    model.model.load_state_dict({"weight": torch.ones(2, 2), "bias": torch.zeros(2)}, assign=True)
    second = model.encoded(a)
    model.model.load_state_dict({"weight": torch.full((2, 2), 2.0), "bias": torch.zeros(2)}, assign=True)
    third = model.encoded(a)
    assert len(runs) == 3 and first != second != third
