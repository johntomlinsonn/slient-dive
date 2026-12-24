"""Unit tests for optimized training pipeline integration in `silent_dive.tune`."""

from __future__ import annotations

import copy
import inspect
import math
from concurrent.futures import Future

import numpy as np
import pytest
import torch
import torch.nn as nn

from silent_dive import kernels, train_opt, tune
from silent_dive.phrases import FOLDS
from test_kernels import MockAutoAvsrE2E, MockChaplinE2E


class SyntheticModel:
    """Lightweight Chaplin/AutoAvsr wrapper backed by ESPnet-faithful mock E2E modules."""

    def __init__(self, family: str = "chaplin", vocab: int = 32, d_model: int = 24, seed: int = 0):
        torch.manual_seed(seed)
        self.name = family
        self.device = "cpu"
        self.eos = vocab - 1
        self.vocab = vocab
        if family == "auto_avsr":
            self.model = MockAutoAvsrE2E(vocab=vocab, d_model=d_model, num_blocks=2)
        else:
            self.model = MockChaplinE2E(vocab=vocab, d_model=d_model, num_blocks=2)

    def to(self, device: str):
        self.device = device
        self.model.to(device)
        return self

    def tokenize(self, phrase: str) -> list[int]:
        words = phrase.strip().lower().split()
        return [1 + (sum(ord(ch) for ch in w) % (self.vocab - 2)) for w in words] or [1]

    def encode(self, crops: np.ndarray) -> torch.Tensor:
        enc, _, _ = kernels.encode_batch(self, [crops])
        return enc[0]


class CountingClip:
    """Clip stub that counts `.mouth()` calls and returns deterministic [T, 96, 96] uint8 arrays."""

    def __init__(self, clip_id: str, phrase: str, mode: str = "mouthed", kind: str = "command", frames: int = 16, seed: int = 0):
        self.id = clip_id
        self.meta = {"phrase": phrase, "mode": mode, "kind": kind}
        self._frames = frames
        self._seed = seed
        self.mouth_calls = 0

    def mouth(self) -> np.ndarray:
        self.mouth_calls += 1
        rng = np.random.default_rng(self._seed)
        return rng.integers(40, 210, size=(self._frames, 96, 96), dtype=np.uint8)


def _make_clips() -> list[CountingClip]:
    phrases = ["open mail app", "close this tab", "scroll down", "go back"]
    clips = []
    for i, phrase in enumerate(phrases):
        clips.append(CountingClip(f"aloud-{i}", phrase, mode="aloud", frames=12 + i * 3, seed=10 + i))
        clips.append(CountingClip(f"mouthed-{i}", phrase, mode="mouthed", frames=10 + i * 3, seed=20 + i))
    return clips


def test_public_constants_and_signatures_preserved():
    for attr in (
        "EPOCHS",
        "LR",
        "BATCH",
        "CTC_WEIGHT",
        "SMOOTHING",
        "FROZEN",
        "TRAINED_KINDS",
        "READINGS",
        "RUNS",
        "WEIGHTS",
        "torch",
        "CHAPLIN_OPT",
        "AUTO_AVSR_OPT",
    ):
        assert hasattr(tune, attr), f"missing public attribute tune.{attr}"

    assert list(inspect.signature(tune.augment).parameters) == ["crops", "rng"]
    assert list(inspect.signature(tune.loss_of).parameters) == ["model", "crops", "phrase"]
    assert list(inspect.signature(tune.train).parameters) == ["model", "start", "clips", "seed"]
    assert list(inspect.signature(tune.usable).parameters) == ["clips", "modes", "kinds", "repeat"]
    assert list(inspect.signature(tune.read_clips).parameters) == ["weights", "clips", "commands"]
    assert list(inspect.signature(tune.cross_validate).parameters) == [
        "name",
        "model",
        "start",
        "clips",
        "modes",
        "readers",
        "split",
        "folder",
    ]
    assert list(inspect.signature(tune.tune_helper).parameters) == ["participant", "root"]
    assert list(inspect.signature(tune.main).parameters) == []


def test_chaplin_train_batched_cosine_no_decay_1d_and_two_stage(monkeypatch):
    monkeypatch.setattr(tune, "DEVICE", "cpu")
    monkeypatch.setattr(tune, "EPOCHS", 4)
    monkeypatch.setattr(tune, "LR", 2e-4)
    monkeypatch.setattr(tune, "BATCH", 4)

    model = SyntheticModel("chaplin", seed=1)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    bn_before = {
        n: m.running_mean.clone()
        for n, m in model.model.named_modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm)
    }

    clips = _make_clips()
    # Add duplicate clip (as in Recipe C) to confirm c.mouth() deduplication
    clips_with_dup = [*clips, clips[0], clips[1]]

    opt_records: list[dict] = []
    real_build_opt = tune.build_optimizer
    real_build_sched = tune.build_scheduler

    def spy_build_opt(m, cfg, *, total_steps=0, apply_freeze=True):
        opt = real_build_opt(m, cfg, total_steps=total_steps, apply_freeze=apply_freeze)
        opt_records.append(
            {
                "lr": cfg.lr,
                "epochs": cfg.epochs,
                "schedule": cfg.schedule,
                "no_decay_1d": cfg.no_decay_1d,
                "length_norm": cfg.length_norm,
                "safe_speed": cfg.safe_speed,
                "bucket_by_length": cfg.bucket_by_length,
                "total_steps": total_steps,
                "weight_decays": sorted({g["weight_decay"] for g in opt.param_groups}),
                "opt": opt,
            }
        )
        return opt

    sched_types: list[type] = []

    def spy_build_sched(opt, cfg, total_steps):
        s = real_build_sched(opt, cfg, total_steps)
        sched_types.append(type(s))
        return s

    monkeypatch.setattr(tune, "build_optimizer", spy_build_opt)
    monkeypatch.setattr(tune, "build_scheduler", spy_build_sched)

    tuned = tune.train(model, start, clips_with_dup, seed=7)

    # Kernels were patched and model left in eval mode
    assert getattr(model.model, "_sd_kernel_patched", False) is True
    assert not model.model.training

    # Every unique clip had .mouth() called exactly once despite duplicates
    assert all(c.mouth_calls == 1 for c in clips)

    # 2-stage voiced -> mouthed curriculum: stage1 epochs all clips @ LR, then stage2 mouthed @ stage2_lr_mult * LR
    assert len(opt_records) == 2
    assert opt_records[0]["epochs"] == 4 + tune.CHAPLIN_OPT["stage1_offset"]
    assert opt_records[0]["lr"] == pytest.approx(2e-4)
    assert opt_records[1]["epochs"] == tune.CHAPLIN_OPT["two_stage_mouthed_epochs"]
    assert opt_records[1]["lr"] == pytest.approx(2e-4 * tune.CHAPLIN_OPT["stage2_lr_mult"])

    # Cosine LambdaLR scheduler (betas[0] stays 0.9, never mutated by OneCycleLR)
    assert all(t is torch.optim.lr_scheduler.LambdaLR for t in sched_types)
    for rec in opt_records:
        assert rec["schedule"] == "cosine"
        assert rec["no_decay_1d"] is True
        assert rec["length_norm"] is True
        assert rec["safe_speed"] is True
        assert rec["bucket_by_length"] is False
        assert rec["weight_decays"] == [0.0, 0.03]
        for group in rec["opt"].param_groups:
            assert group["betas"] == (0.9, 0.98)

    # Frozen params excluded from returned state dict and unchanged; trainable params updated
    for name, p0 in start.items():
        if name.startswith(tune.FROZEN):
            assert name not in tuned
            assert torch.equal(model.model.state_dict()[name], p0)
    assert tuned and any(not torch.allclose(tuned[k], start[k]) for k in tuned)

    # BatchNorm running stats stayed frozen
    for n, m in model.model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            assert torch.equal(m.running_mean, bn_before[n])


def test_chaplin_smoke_epochs_runs_single_stage(monkeypatch):
    monkeypatch.setattr(tune, "DEVICE", "cpu")
    monkeypatch.setattr(tune, "EPOCHS", 2)
    monkeypatch.setattr(tune, "LR", 1e-4)
    monkeypatch.setattr(tune, "BATCH", 4)

    model = SyntheticModel("chaplin", seed=2)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    clips = _make_clips()

    seen_stages: list[tuple[int, float]] = []
    real_build_opt = tune.build_optimizer

    def spy_build_opt(m, cfg, *, total_steps=0, apply_freeze=True):
        seen_stages.append((cfg.epochs, cfg.lr))
        return real_build_opt(m, cfg, total_steps=total_steps, apply_freeze=apply_freeze)

    monkeypatch.setattr(tune, "build_optimizer", spy_build_opt)
    tuned = tune.train(model, start, clips, seed=0)
    assert seen_stages == [(2, pytest.approx(1e-4))]
    assert tuned


def test_safe_speed_handles_very_short_clips(monkeypatch):
    """Short clips with more target tokens than frames must not produce NaN/zero-grad crashes."""
    monkeypatch.setattr(tune, "DEVICE", "cpu")
    monkeypatch.setattr(tune, "EPOCHS", 1)
    monkeypatch.setattr(tune, "BATCH", 2)

    model = SyntheticModel("chaplin", seed=3)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    # 5-frame clip with a 6-word phrase -> safe_speed stretches to >= min_ctc_frames
    short_clips = [
        CountingClip("s1", "open mail app go back now", mode="mouthed", frames=5, seed=1),
        CountingClip("s2", "close this tab scroll down fast", mode="mouthed", frames=6, seed=2),
    ]
    tuned = tune.train(model, start, short_clips, seed=0)
    assert all(torch.isfinite(t).all() for t in tuned.values())


def test_auto_avsr_lwf_distillation_and_wise_ft(monkeypatch):
    monkeypatch.setattr(tune, "DEVICE", "cpu")
    monkeypatch.setattr(tune, "EPOCHS", 2)
    monkeypatch.setattr(tune, "LR", 5e-4)
    monkeypatch.setattr(tune, "BATCH", 4)

    model = SyntheticModel("auto_avsr", seed=4)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    clips = _make_clips()

    # Spy on LR, LwF teacher precomputation, and WiSE-FT
    lrs: list[float] = []
    precompute_calls: list[int] = []
    real_build_opt = tune.build_optimizer
    real_precompute = tune._precompute_teacher_logits

    def spy_build_opt(m, cfg, *, total_steps=0, apply_freeze=True):
        lrs.append(cfg.lr)
        return real_build_opt(m, cfg, total_steps=total_steps, apply_freeze=apply_freeze)

    def spy_precompute(m, items, token_cache, batch_size):
        cache = real_precompute(m, items, token_cache, batch_size)
        precompute_calls.append(len(cache))
        return cache

    monkeypatch.setattr(tune, "build_optimizer", spy_build_opt)
    monkeypatch.setattr(tune, "_precompute_teacher_logits", spy_precompute)

    # 1) Full Auto-AVSR recipe (LwF alpha=0.25 + WiSE-FT alpha=0.90)
    tuned_wise = tune.train(model, start, [*clips, clips[0]], seed=5)
    assert lrs == [pytest.approx(5e-4 * tune.AUTO_AVSR_OPT["lr_mult"])]
    assert precompute_calls == [len(clips)]  # deduplicated unique clips
    assert all(c.mouth_calls == 1 for c in clips)

    # 2) Same recipe with wise_ft_alpha=1.0 -> verify exact linear interpolation with start!
    alpha = tune.AUTO_AVSR_OPT["wise_ft_alpha"]
    no_wise_opt = dict(tune.AUTO_AVSR_OPT, wise_ft_alpha=1.0)
    monkeypatch.setattr(tune, "AUTO_AVSR_OPT", no_wise_opt)
    tuned_raw = tune.train(model, start, [*clips, clips[0]], seed=5)
    for k in tuned_raw:
        expected = alpha * tuned_raw[k].float() + (1.0 - alpha) * start[k].float()
        assert torch.allclose(tuned_wise[k], expected.to(tuned_raw[k].dtype), atol=1e-5)

    # 3) Verify LwF distillation actually changes the update vs distill_alpha=0.0
    no_lwf_opt = dict(tune.AUTO_AVSR_OPT, distill_alpha=0.0, wise_ft_alpha=1.0)
    monkeypatch.setattr(tune, "AUTO_AVSR_OPT", no_lwf_opt)
    tuned_no_lwf = tune.train(model, start, [*clips, clips[0]], seed=5)
    max_diff = max((tuned_raw[k] - tuned_no_lwf[k]).abs().max().item() for k in tuned_raw)
    assert max_diff > 1e-6


def test_loss_batch_with_distill_matches_loss_batch_when_alpha_zero():
    model = SyntheticModel("auto_avsr", seed=6)
    model.model.eval()
    clips = _make_clips()[:3]
    crops_list = [c.mouth() for c in clips]
    phrases = [c.meta["phrase"] for c in clips]
    token_cache = {p: model.tokenize(p) for p in phrases}
    dummy_teachers = [torch.zeros((len(token_cache[p]) + 1, model.vocab)) for p in phrases]

    l_base = kernels.loss_batch(model, crops_list, phrases, ctc_weight=0.1, smoothing=0.1, length_norm=True)
    l_dist = tune._loss_batch_with_distill(
        model,
        crops_list,
        phrases,
        dummy_teachers,
        token_cache=token_cache,
        ctc_weight=0.1,
        smoothing=0.1,
        length_norm=True,
        distill_alpha=0.0,
        distill_temp=2.0,
    )
    assert math.isclose(l_base.item(), l_dist.item(), rel_tol=1e-5, abs_tol=1e-5)


def test_minimal_fake_model_fallback_and_empty_clips(monkeypatch):
    monkeypatch.setattr(tune, "DEVICE", "cpu")
    monkeypatch.setattr(tune, "EPOCHS", 1)

    class TinyE2E(nn.Module):
        def __init__(self, vocab: int = 16, d: int = 8):
            super().__init__()
            self.proj = nn.Linear(88 * 88, d)
            self.ctc = nn.Module()
            self.ctc.dropout = nn.Identity()
            self.ctc.ctc_lo = nn.Linear(d, vocab)
            self.decoder_proj = nn.Linear(d, vocab)

        def decoder(self, inp, mask, enc, enc_mask):
            # Broadcast mean-pooled encoder to target length
            pooled = enc.mean(dim=1, keepdim=True).expand(-1, inp.size(1), -1)
            return self.decoder_proj(pooled), mask

    class TinyWrapper:
        name = "chaplin"

        def __init__(self):
            self.device = "cpu"
            self.eos = 15
            self.model = TinyE2E()

        def to(self, device: str):
            self.device = device
            self.model.to(device)
            return self

        def tokenize(self, phrase: str) -> list[int]:
            return [1, 2]

        def encode(self, crops: np.ndarray) -> torch.Tensor:
            x = torch.from_numpy(crops.astype(np.float32) / 255.0).reshape(len(crops), -1).to(self.device)
            return self.model.proj(x)

    tiny = TinyWrapper()
    start = {k: v.clone() for k, v in tiny.model.state_dict().items()}
    # Empty clips returns start copy without crashing
    out_empty = tune.train(tiny, start, [], seed=0)
    assert all(torch.equal(out_empty[k], start[k]) for k in out_empty)

    # Non-empty clips uses safe fallback to per-clip loss_of
    clips = [CountingClip("t1", "go back", mode="mouthed", frames=10, seed=1)]
    out = tune.train(tiny, start, clips, seed=0)
    assert any(not torch.allclose(out[k], start[k]) for k in out)


def test_cross_validate_leakage_check_raises_without_bare_assert_and_unlinks_weights(tmp_path, monkeypatch):
    # Verify no bare `assert ` in cross_validate (so `python -O` never drops the leakage check)
    body = inspect.getsource(tune.cross_validate)
    assert "assert " not in body.replace("AssertionError", "")

    clips = [CountingClip(f"c-{f}-{i}", p, mode="mouthed", kind="command") for f, fold in enumerate(FOLDS) for i, p in enumerate(fold[:2])]

    saved_paths: list = []

    class Readers:
        def submit(self, fn, weights, test_clips, commands):
            saved_paths.append(weights)
            assert weights.exists()
            done = Future()
            done.set_result({c.id: {} for c in test_clips})
            return done

    # 3-positional-arg monkeypatch (same shape as test_score.py)
    monkeypatch.setattr(tune, "train", lambda model, start, fit: {"n": len(fit)})
    monkeypatch.setattr(tune, "READINGS", tmp_path / "readings")

    # Leaky split must raise AssertionError before training
    with pytest.raises(AssertionError, match="both sides"):
        tune.cross_validate(
            "leaky",
            None,
            {},
            clips,
            ("mouthed",),
            Readers(),
            split=lambda fold: (clips, clips[:2]),
        )

    # Clean run completes and unlinks every fold weight file
    records = tune.cross_validate("clean", None, {}, clips, ("mouthed",), Readers())
    assert records.keys() == {c.id for c in clips}
    assert saved_paths and all(not p.exists() for p in saved_paths)


def test_tune_main_prewarms_mouth_cache_before_spawning_readers(tmp_path, monkeypatch):
    clips = [
        CountingClip(f"cmd-{f}-{m}", fold[0], mode=m, kind="command")
        for f, fold in enumerate(FOLDS)
        for m in ("aloud", "mouthed")
    ]
    req_clip = CountingClip("req-0", "do not touch me", mode="mouthed", kind="request")

    class FakeChaplin:
        def __init__(self):
            self.model = self

        def state_dict(self):
            return {}

    warmed_before_executor = []

    class StopExecutor:
        def __init__(self, *args, **kwargs):
            warmed_before_executor.extend(c.mouth_calls for c in clips)
            raise KeyboardInterrupt

    monkeypatch.setattr(tune, "RUNS", tmp_path)
    monkeypatch.setattr(tune, "Chaplin", FakeChaplin)
    monkeypatch.setattr(tune, "list_clips", lambda root, participant: [*clips, req_clip])
    monkeypatch.setattr(tune, "ProcessPoolExecutor", StopExecutor)
    monkeypatch.setattr("sys.argv", ["tune", "--participant", "p1"])

    with pytest.raises(KeyboardInterrupt):
        tune.main()

    assert warmed_before_executor == [1] * len(clips)
    assert req_clip.mouth_calls == 0


def test_two_seed_model_soup_averages_two_runs(monkeypatch):
    monkeypatch.setattr(tune, "DEVICE", "cpu")
    monkeypatch.setattr(tune, "EPOCHS", 6)
    monkeypatch.setattr(tune, "LR", 2e-4)
    monkeypatch.setattr(tune, "BATCH", 4)

    model = SyntheticModel("chaplin", seed=2)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    clips = _make_clips()[:2]

    monkeypatch.setattr(
        tune,
        "CHAPLIN_OPT",
        dict(tune.CHAPLIN_OPT, two_stage_mouthed_epochs=0, soup_seeds=1),
    )
    w0 = tune.train(model, start, clips, seed=10)
    w1 = tune.train(model, start, clips, seed=11)

    monkeypatch.setattr(
        tune,
        "CHAPLIN_OPT",
        dict(tune.CHAPLIN_OPT, two_stage_mouthed_epochs=0, soup_seeds=2),
    )
    ws = tune.train(model, start, clips, seed=10)
    for k in w0:
        expected = 0.5 * (w0[k].float() + w1[k].float())
        assert torch.allclose(ws[k], expected.to(w0[k].dtype), atol=1e-5)



def test_audit_tune_defaults_live_stage2_recipe_hash_and_train_opt_fixes(monkeypatch):
    from silent_dive.train_opt import (
        ScheduleFreeAdamW,
        TrainConfig,
        build_optimizer,
        build_scheduler,
        inject_lora,
        merge_lora,
    )

    # 1) Shipped defaults use soup_seeds=1 for >=2x MPS speed, and recipe_hash changes on mutation
    assert tune.CHAPLIN_OPT["soup_seeds"] == 1
    assert tune.AUTO_AVSR_OPT["soup_seeds"] == 1
    h1 = tune.recipe_hash()
    monkeypatch.setitem(tune.CHAPLIN_OPT, "soup_seeds", 2)
    assert tune.recipe_hash() != h1
    monkeypatch.setitem(tune.CHAPLIN_OPT, "soup_seeds", 1)

    # 2) Stage 2 includes reviewed "live" clips alongside "mouthed" clips, and skips when >=75% silent
    monkeypatch.setattr(tune, "DEVICE", "cpu")
    monkeypatch.setattr(tune, "EPOCHS", 4)
    monkeypatch.setattr(tune, "LR", 2e-4)
    monkeypatch.setattr(tune, "BATCH", 4)
    model = SyntheticModel("chaplin", seed=3)
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    stage_sizes = []
    real_build_opt = tune.build_optimizer

    def spy_opt(m, cfg, *, total_steps=0, apply_freeze=True):
        stage_sizes.append(total_steps)
        return real_build_opt(m, cfg, total_steps=total_steps, apply_freeze=apply_freeze)

    monkeypatch.setattr(tune, "build_optimizer", spy_opt)
    clips = [
        CountingClip("c1", "open notes", mode="aloud", seed=1),
        CountingClip("c2", "close tab", mode="aloud", seed=2),
        CountingClip("c3", "open notes", mode="live", kind="live", seed=3),
    ]
    tune.train(model, start, clips, seed=0)
    assert len(stage_sizes) == 2  # Stage 2 ran on the "live" clip!

    # 3) merge_lora restores requires_grad=True and inject_lora is idempotent
    tiny = nn.Sequential(nn.Linear(8, 8))
    cfg = TrainConfig(lora_rank=2, lora_targets=("0",), lora_scope="all")
    a1 = inject_lora(tiny, cfg)
    a2 = inject_lora(tiny, cfg)
    assert a1 == a2 == ["0"]
    assert any(p.requires_grad for p in tiny.parameters())
    merge_lora(tiny)
    assert tiny[0].weight.requires_grad is True

    # 4) build_scheduler returns constant 1.0 LR and preserves betas[0] for ScheduleFreeAdamW
    sf_mod = nn.Linear(4, 4)
    sf_cfg = TrainConfig(optimizer="schedule_free", schedule="onecycle", lr=1e-3)
    sf_opt = build_optimizer(sf_mod, sf_cfg, total_steps=20, apply_freeze=False)
    assert isinstance(sf_opt, ScheduleFreeAdamW)
    sf_sched = build_scheduler(sf_opt, sf_cfg, total_steps=20)
    for _ in range(10):
        assert sf_opt.param_groups[0]["lr"] == pytest.approx(1e-3)
        assert sf_opt.param_groups[0]["betas"][0] == pytest.approx(0.9)
        sf_opt.step()
        sf_sched.step()

    # 5) _cosine_mult hits peak once (no duplicate peak)
    cos_mod = nn.Linear(4, 4)
    cos_cfg = TrainConfig(schedule="cosine", lr=1.0, warmup_frac=0.2, min_lr_ratio=0.1)
    cos_opt = torch.optim.AdamW(cos_mod.parameters(), lr=1.0)
    cos_sched = build_scheduler(cos_opt, cos_cfg, total_steps=10)
    lrs = []
    for _ in range(10):
        lrs.append(cos_opt.param_groups[0]["lr"])
        cos_opt.step()
        cos_sched.step()
    assert sum(abs(v - 1.0) < 1e-6 for v in lrs) == 1
    assert lrs[-1] == pytest.approx(0.1, abs=1e-5)
