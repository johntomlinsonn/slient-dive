"""Unit tests for src/silent_dive/train_opt.py."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from silent_dive.train_opt import (
    LoRALinear,
    MuonHybridOptimizer,
    ScheduleFreeAdamW,
    TrainConfig,
    WeightEMA,
    WeightSWA,
    amp_context,
    apply_l2_sp,
    augment_vsr,
    bucket_batches,
    build_optimizer,
    build_param_groups,
    build_scheduler,
    compute_sample_weights,
    cr_ctc_kl_loss,
    distill_kl_loss,
    freeze_batchnorm,
    inject_lora,
    merge_lora,
    override_dropout,
    rdrop_kl_loss,
    sam_first_step,
    sam_second_step,
    wise_ft_merge,
    zeropower_via_newtonschulz5,
)


# ---------------------------------------------------------------------------
# Mock Chaplin & Auto-AVSR architectures matching real state_dict naming
# ---------------------------------------------------------------------------


class _MockAttn(nn.Module):
    def __init__(self, d: int = 16, has_pos: bool = True):
        super().__init__()
        self.linear_q = nn.Linear(d, d)
        self.linear_k = nn.Linear(d, d)
        self.linear_v = nn.Linear(d, d)
        self.linear_out = nn.Linear(d, d)
        if has_pos:
            self.linear_pos = nn.Linear(d, d, bias=False)
            self.pos_bias_u = nn.Parameter(torch.zeros(2, d // 2))
            self.pos_bias_v = nn.Parameter(torch.zeros(2, d // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_out(self.linear_q(x) + self.linear_k(x) + self.linear_v(x))


class _MockFFN(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.w_1 = nn.Linear(d, d * 2)
        self.w_2 = nn.Linear(d * 2, d)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(torch.relu(self.w_1(x))))


class _MockEncBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.self_attn = _MockAttn(d, has_pos=True)
        self.feed_forward = _MockFFN(d)
        self.norm_mha = nn.LayerNorm(d)
        self.norm_ff = nn.LayerNorm(d)
        self.conv_bn = nn.BatchNorm1d(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm_mha(x))
        x = x + self.feed_forward(self.norm_ff(x))
        return x


class _MockDecBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.self_attn = _MockAttn(d, has_pos=False)
        self.src_attn = _MockAttn(d, has_pos=False)
        self.feed_forward = _MockFFN(d)
        self.norm1 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        x = x + self.src_attn(x)
        x = x + self.feed_forward(x)
        return x


class _MockTrunk(nn.Module):
    def __init__(self, c: int = 4):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))
        self.layer2 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))
        self.layer3 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))
        self.layer4 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))


class _MockFrontend(nn.Module):
    def __init__(self, c: int = 4):
        super().__init__()
        self.frontend3D = nn.Sequential(nn.Conv3d(1, c, 3, padding=1), nn.BatchNorm3d(c))
        self.trunk = _MockTrunk(c)


class _MockChaplinNet(nn.Module):
    def __init__(self, d: int = 16, n_enc: int = 12, n_dec: int = 6, vocab: int = 32):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.frontend = _MockFrontend()
        self.encoder.embed = nn.Sequential(nn.Linear(d, d))
        self.encoder.encoders = nn.ModuleList([_MockEncBlock(d) for _ in range(n_enc)])
        self.encoder.after_norm = nn.LayerNorm(d)

        self.decoder = nn.Module()
        self.decoder.embed = nn.Sequential(nn.Embedding(vocab, d))
        self.decoder.decoders = nn.ModuleList([_MockDecBlock(d) for _ in range(n_dec)])
        self.decoder.after_norm = nn.LayerNorm(d)
        self.decoder.output_layer = nn.Linear(d, vocab)

        self.ctc = nn.Module()
        self.ctc.ctc_lo = nn.Linear(d, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder.embed(x)
        for blk in self.encoder.encoders:
            h = blk(h)
        h = self.encoder.after_norm(h)
        for blk in self.decoder.decoders:
            h = blk(h)
        h = self.decoder.after_norm(h)
        return self.decoder.output_layer(h) + self.ctc.ctc_lo(h)


class _MockAutoAvsrNet(nn.Module):
    def __init__(self, d: int = 16, n_enc: int = 12, n_dec: int = 6, vocab: int = 32):
        super().__init__()
        self.frontend = _MockFrontend()
        self.proj_encoder = nn.Linear(d, d)

        self.encoder = nn.Module()
        self.encoder.encoders = nn.ModuleList([_MockEncBlock(d) for _ in range(n_enc)])
        self.encoder.after_norm = nn.LayerNorm(d)

        self.decoder = nn.Module()
        self.decoder.embed = nn.Sequential(nn.Embedding(vocab, d))
        self.decoder.decoders = nn.ModuleList([_MockDecBlock(d) for _ in range(n_dec)])
        self.decoder.after_norm = nn.LayerNorm(d)
        self.decoder.output_layer = nn.Linear(d, vocab)

        self.ctc = nn.Module()
        self.ctc.ctc_lo = nn.Linear(d, vocab)


# ---------------------------------------------------------------------------
# 1. TrainConfig serialization & validation
# ---------------------------------------------------------------------------


def test_train_config_defaults_and_json_roundtrip():
    cfg = TrainConfig()
    assert cfg.epochs == 8
    assert cfg.lr == 5e-5
    assert cfg.batch_size == 8
    assert cfg.ctc_weight == 0.1
    assert cfg.smoothing == 0.1
    assert cfg.weight_decay == 0.03
    assert cfg.betas == (0.9, 0.98)
    assert cfg.lora_scope == "all"
    assert cfg.feat_specaug is False
    assert cfg.cr_ctc_alpha == 0.0
    assert cfg.vert_scale == 0.0
    assert cfg.frame_drop == 0.0

    custom = TrainConfig(
        optimizer="muon_hybrid",
        schedule="wsd",
        llrd=0.9,
        lora_rank=8,
        lora_scope="enc_xattn",
        feat_specaug=True,
        cr_ctc_alpha=0.2,
        vert_scale=0.15,
        frame_drop=0.1,
        inter_layers=(4, 8),
        speed_range=(0.85, 1.15),
        no_decay_1d=True,
        l2_sp=0.05,
        unfreeze_frontend="layer34",
        amp_dtype="bfloat16",
    )
    restored = TrainConfig.from_json(custom.to_json())
    assert restored == custom
    assert isinstance(restored.betas, tuple)
    assert isinstance(restored.lora_targets, tuple)
    assert isinstance(restored.inter_layers, tuple)
    assert isinstance(restored.speed_range, tuple)


def test_train_config_validation():
    with pytest.raises(ValueError):
        TrainConfig(optimizer="sgd")
    with pytest.raises(ValueError):
        TrainConfig(schedule="linear")
    with pytest.raises(ValueError):
        TrainConfig(unfreeze_frontend="layer2")
    with pytest.raises(ValueError):
        TrainConfig(lora_scope="decoder")
    with pytest.raises(ValueError):
        TrainConfig(cr_ctc_alpha=-0.1)
    with pytest.raises(ValueError):
        TrainConfig(vert_scale=-0.1)
    with pytest.raises(ValueError):
        TrainConfig(vert_scale=1.0)
    with pytest.raises(ValueError):
        TrainConfig(frame_drop=-0.05)
    with pytest.raises(ValueError):
        TrainConfig(frame_drop=1.0)
    with pytest.raises(ValueError):
        TrainConfig(wise_ft_alpha=1.5)
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"nonexistent_field": 1})


# ---------------------------------------------------------------------------
# 2. augment_vsr
# ---------------------------------------------------------------------------


def _baseline_augment(crops: np.ndarray, rng: random.Random) -> np.ndarray:
    """Exact copy of tune.py's baseline augment() for bit-exact equivalence check."""
    n = len(crops)
    x = crops[np.linspace(0, n - 1, max(8, round(n * rng.uniform(0.8, 1.2)))).round().astype(int)]
    dy, dx = rng.randint(0, 8), rng.randint(0, 8)
    x = x[:, dy : dy + 88, dx : dx + 88].copy()
    if rng.random() < 0.5:
        x = x[:, :, ::-1].copy()
    for _ in range(len(x) // 25 + 1):
        start = rng.randrange(len(x))
        x[start : start + rng.randint(0, 10)] = 107
    return x


def test_augment_vsr_bit_exact_with_baseline():
    crops = np.random.default_rng(42).integers(0, 256, size=(35, 96, 96), dtype=np.uint8)
    orig = crops.copy()
    cfg = TrainConfig()

    for seed in (0, 1, 7, 99):
        ref = _baseline_augment(crops, random.Random(seed))
        got = augment_vsr(crops, random.Random(seed), cfg)
        assert np.array_equal(got, ref)
        assert got.dtype == np.uint8
        assert got.shape[1:] == (88, 88)
    assert np.array_equal(crops, orig)  # caller buffer untouched


def test_augment_vsr_new_transforms_and_bounds():
    crops = np.random.default_rng(123).integers(20, 230, size=(30, 96, 96), dtype=np.uint8)

    # Photometric + affine + cutout + temporal jitter + adaptive timemask
    cfg = TrainConfig(
        photometric=0.8,
        spatial_cutout=2,
        affine_deg=7.0,
        affine_scale=0.08,
        adaptive_timemask=True,
        temporal_jitter=4,
    )
    out = augment_vsr(crops, random.Random(11), cfg, min_frames=10)
    assert out.dtype == np.uint8
    assert out.shape[1:] == (88, 88)
    assert out.shape[0] >= 10
    assert int(out.min()) >= 0 and int(out.max()) <= 255


def test_augment_vsr_adaptive_timemask_uses_clip_mean_and_nonzero_len():
    # Bright uniform clip (220): baseline masks with 107, adaptive masks with ~220
    crops = np.full((30, 96, 96), 220, dtype=np.uint8)
    cfg = TrainConfig(speed_range=(1.0, 1.0), adaptive_timemask=True)
    out = augment_vsr(crops, random.Random(5), cfg)
    assert (out == 220).all()
    assert not (out == 107).any()


def test_augment_vsr_spatial_cutout_creates_constant_patch():
    rng_np = np.random.default_rng(7)
    crops = rng_np.integers(0, 256, size=(12, 96, 96), dtype=np.uint8)
    cfg = TrainConfig(speed_range=(1.0, 1.0), spatial_cutout=2, adaptive_timemask=True)
    out = augment_vsr(crops, random.Random(3), cfg)
    # Cutout is clip-consistent, so temporal std across all unmasked frames is 0 in cutout pixels
    # Check at least an 8x8 block has identical pixel value across all frames
    zero_std_pixels = (out.std(axis=0) == 0).sum()
    assert zero_std_pixels >= 64


def test_augment_vsr_safe_speed_and_temporal_jitter_guard():
    short = np.full((10, 96, 96), 120, dtype=np.uint8)
    cfg = TrainConfig(speed_range=(0.2, 0.5), safe_speed=True, temporal_jitter=6)
    for seed in range(20):
        out = augment_vsr(short, random.Random(seed), cfg, min_frames=14)
        assert out.shape[0] >= 14
        assert out.shape[1:] == (88, 88)


def test_augment_vsr_vert_scale_anisotropic_and_zero_overhead():
    # Pure vertical stripes: pixel depends only on x, constant along y.
    # Pure vertical scaling must preserve every row identically (modulo crop/flip/timemask).
    x_grad = np.broadcast_to(np.arange(96, dtype=np.uint8)[None, None, :], (16, 96, 96)).copy()
    y_grad = np.broadcast_to(np.arange(96, dtype=np.uint8)[None, :, None], (16, 96, 96)).copy()

    cfg = TrainConfig(speed_range=(1.0, 1.0), vert_scale=0.25)
    out_x = augment_vsr(x_grad, random.Random(4), cfg)
    out_y = augment_vsr(y_grad, random.Random(4), cfg)
    assert out_x.dtype == np.uint8 and out_x.shape == (16, 88, 88)
    assert out_y.dtype == np.uint8 and out_y.shape == (16, 88, 88)

    # On unmasked frames of vertical stripes, all rows in each column stay equal (no x distortion)
    unmasked_x = [t for t in range(len(out_x)) if not (out_x[t] == 107).all()]
    assert len(unmasked_x) > 0
    for t in unmasked_x:
        assert np.array_equal(out_x[t], np.broadcast_to(out_x[t, :1, :], (88, 88)))

    # On horizontal stripes, vertical scaling changes vertical gradient compared to vert_scale=0.0
    # Test directly with several seeds to guarantee sy != 1.0
    changed = False
    for seed in range(10):
        # Compare unmasked frame vertical span against original crop step size (= 1 per row)
        o = augment_vsr(y_grad, random.Random(seed), cfg)
        unmasked = [t for t in range(len(o)) if not (o[t] == 107).all()]
        if unmasked:
            col = o[unmasked[0], :, 0].astype(np.int32)
            if not np.all(np.diff(col) == 1):
                changed = True
                break
    assert changed

    # Combined affine_deg + affine_scale + vert_scale produces valid uint8 crops
    rand_clip = np.random.default_rng(9).integers(0, 256, size=(20, 96, 96), dtype=np.uint8)
    cfg_combo = TrainConfig(affine_deg=5.0, affine_scale=0.05, vert_scale=0.15)
    out_combo = augment_vsr(rand_clip, random.Random(12), cfg_combo)
    assert out_combo.dtype == np.uint8 and out_combo.shape[1:] == (88, 88)


def test_augment_vsr_frame_drop_preserves_order_and_min_frames():
    # Encode frame index (20..79) into each frame's pixels so we can verify chronological order
    frames = np.arange(20, 80, dtype=np.uint8)[:, None, None]
    crops = np.broadcast_to(frames, (60, 96, 96)).copy()

    cfg = TrainConfig(speed_range=(1.0, 1.0), frame_drop=0.35, adaptive_timemask=True)
    lengths: list[int] = []
    for seed in range(25):
        out = augment_vsr(crops, random.Random(seed), cfg, min_frames=12)
        assert out.dtype == np.uint8
        assert out.shape[1:] == (88, 88)
        assert 12 <= len(out) <= 60
        lengths.append(len(out))
    # Average surviving length should reflect ~35% drops (well below 60, above 12)
    assert 25.0 < sum(lengths) / len(lengths) < 50.0

    # Extreme drop probability still guarantees at least min_frames survive in chronological order
    cfg_extreme = TrainConfig(speed_range=(1.0, 1.0), frame_drop=0.99)
    for seed in range(20):
        out = augment_vsr(crops, random.Random(seed), cfg_extreme, min_frames=10)
        assert len(out) >= 10
        # Unmasked frames (value != 107) must remain strictly increasing in time
        vals = [int(out[t, 0, 0]) for t in range(len(out)) if int(out[t, 0, 0]) != 107]
        assert vals == sorted(vals)
        assert len(vals) == len(set(vals))

    # Clip shorter than min_frames does not crash and keeps all its frames
    tiny = crops[:5].copy()
    out_tiny = augment_vsr(tiny, random.Random(0), cfg_extreme, min_frames=8)
    assert len(out_tiny) == 5


# ---------------------------------------------------------------------------
# 3. compute_sample_weights
# ---------------------------------------------------------------------------


def test_compute_sample_weights_balances_repeated_classifier_phrases():
    clips = [
        SimpleNamespace(meta={"phrase": "open terminal", "mode": "aloud", "kind": "classifier"})
        for _ in range(10)
    ] + [
        SimpleNamespace(meta={"phrase": "scroll down", "mode": "aloud", "kind": "command"}),
        SimpleNamespace(meta={"phrase": "copy that", "mode": "aloud", "kind": "command"}),
    ]
    cfg = TrainConfig(balance_phrases=True, mouthed_weight=1.0)
    weights = compute_sample_weights(clips, cfg)
    assert len(weights) == len(clips)
    assert math.isclose(sum(weights) / len(weights), 1.0, rel_tol=1e-6)

    # Total weight of the 10x repeated phrase equals total weight of each 1x command
    total_repeated = sum(weights[:10])
    assert math.isclose(total_repeated, weights[10], rel_tol=1e-6)
    assert math.isclose(weights[10], weights[11], rel_tol=1e-6)


def test_compute_sample_weights_mouthed_weight_and_dicts():
    clips = [
        {"phrase": "p1", "mode": "aloud"},
        {"phrase": "p2", "mode": "mouthed"},
    ]
    cfg = TrainConfig(balance_phrases=False, mouthed_weight=3.0)
    w = compute_sample_weights(clips, cfg)
    assert math.isclose(sum(w) / len(w), 1.0, rel_tol=1e-6)
    assert math.isclose(w[1] / w[0], 3.0, rel_tol=1e-6)
    assert compute_sample_weights([], cfg) == []


# ---------------------------------------------------------------------------
# 4. build_param_groups (LLRD, Chaplin + Auto-AVSR, frontend unfreeze, no_decay_1d)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_cls,fe_prefix,proj_prefix", [
    (_MockChaplinNet, "encoder.frontend.", "encoder.embed."),
    (_MockAutoAvsrNet, "frontend.", "proj_encoder."),
])
def test_build_param_groups_llrd_and_naming_conventions(model_cls, fe_prefix, proj_prefix):
    net = model_cls()
    cfg = TrainConfig(
        lr=1e-4,
        llrd=0.85,
        head_lr_mult=2.0,
        unfreeze_frontend="layer34",
        frontend_lr_mult=0.1,
        no_decay_1d=True,
        weight_decay=0.05,
    )
    groups = build_param_groups(net, cfg)

    param_lr = {}
    param_wd = {}
    for g in groups:
        for p in g["params"]:
            param_lr[id(p)] = g["lr"]
            param_wd[id(p)] = g["weight_decay"]

    named = dict(net.named_parameters())

    # Encoder layers 11 -> 0 strictly monotonically decaying
    enc_lrs = [param_lr[id(named[f"encoder.encoders.{i}.self_attn.linear_q.weight"])] for i in range(12)]
    for i in range(11):
        assert enc_lrs[i] < enc_lrs[i + 1]
    assert math.isclose(enc_lrs[11], cfg.lr, rel_tol=1e-6)
    assert math.isclose(enc_lrs[0], cfg.lr * (0.85**11), rel_tol=1e-6)

    # Decoder layers 5 -> 0 strictly monotonically decaying
    dec_lrs = [param_lr[id(named[f"decoder.decoders.{i}.self_attn.linear_q.weight"])] for i in range(6)]
    for i in range(5):
        assert dec_lrs[i] < dec_lrs[i + 1]
    assert math.isclose(dec_lrs[5], cfg.lr, rel_tol=1e-6)
    assert math.isclose(dec_lrs[0], cfg.lr * (0.85**5), rel_tol=1e-6)

    # Heads get head_lr_mult
    assert math.isclose(param_lr[id(named["ctc.ctc_lo.weight"])], cfg.lr * 2.0, rel_tol=1e-6)
    assert math.isclose(param_lr[id(named["decoder.output_layer.weight"])], cfg.lr * 2.0, rel_tol=1e-6)

    # Projection / encoder embed below encoder.0
    proj_name = next(k for k in named if k.startswith(proj_prefix) and k.endswith(".weight"))
    assert param_lr[id(named[proj_name])] < enc_lrs[0]

    # Frontend freezing: layer3 & layer4 unfrozen; layer1, layer2, frontend3D, decoder.embed frozen
    assert id(named[f"{fe_prefix}trunk.layer4.0.weight"]) in param_lr
    assert id(named[f"{fe_prefix}trunk.layer3.0.weight"]) in param_lr
    assert id(named[f"{fe_prefix}trunk.layer2.0.weight"]) not in param_lr
    assert id(named[f"{fe_prefix}trunk.layer1.0.weight"]) not in param_lr
    assert id(named[f"{fe_prefix}frontend3D.0.weight"]) not in param_lr
    assert id(named["decoder.embed.0.weight"]) not in param_lr
    assert param_lr[id(named[f"{fe_prefix}trunk.layer3.0.weight"])] < param_lr[id(named[f"{fe_prefix}trunk.layer4.0.weight"])]

    # 1D norms/biases + pos_bias get weight_decay=0.0; 2D weights get cfg.weight_decay
    assert param_wd[id(named["encoder.encoders.0.self_attn.linear_q.weight"])] == cfg.weight_decay
    assert param_wd[id(named["encoder.encoders.0.self_attn.linear_q.bias"])] == 0.0
    assert param_wd[id(named["encoder.encoders.0.norm_mha.weight"])] == 0.0
    assert param_wd[id(named["encoder.encoders.0.self_attn.pos_bias_u"])] == 0.0


def test_build_param_groups_unfreeze_modes():
    for mode, expected_unfrozen in [
        ("", set()),
        ("layer4", {"layer4"}),
        ("layer34", {"layer3", "layer4"}),
        ("all", {"frontend3D", "layer1", "layer2", "layer3", "layer4"}),
    ]:
        net = _MockChaplinNet(n_enc=2, n_dec=1)
        build_param_groups(net, TrainConfig(unfreeze_frontend=mode))
        named = dict(net.named_parameters())
        assert named["encoder.frontend.frontend3D.0.weight"].requires_grad == ("frontend3D" in expected_unfrozen)
        for k in ("layer1", "layer2", "layer3", "layer4"):
            assert named[f"encoder.frontend.trunk.{k}.0.weight"].requires_grad == (k in expected_unfrozen)


# ---------------------------------------------------------------------------
# 5. apply_l2_sp
# ---------------------------------------------------------------------------


def test_apply_l2_sp_pulls_toward_start_not_zero():
    model = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        start_w = torch.full((4, 4), 2.0)
        start = {"weight": start_w.clone()}
        # Case A: w < start (1.0 < 2.0) -> must increase toward 2.0, NOT shrink toward 0!
        model.weight.fill_(1.0)

    opt = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.0)
    apply_l2_sp(model, start, opt, l2_sp=0.5)
    # Expected: 1.0 - 0.1 * 0.5 * (1.0 - 2.0) = 1.05
    assert torch.allclose(model.weight, torch.full((4, 4), 1.05), atol=1e-6)

    # Case B: w > start (3.0 > 2.0) -> must decrease toward 2.0
    with torch.no_grad():
        model.weight.fill_(3.0)
    apply_l2_sp(model, start, opt, l2_sp=0.5)
    assert torch.allclose(model.weight, torch.full((4, 4), 2.95), atol=1e-6)

    # Case C: w == start -> unchanged
    with torch.no_grad():
        model.weight.fill_(2.0)
    apply_l2_sp(model, start, opt, l2_sp=0.5)
    assert torch.allclose(model.weight, torch.full((4, 4), 2.0), atol=1e-6)


# ---------------------------------------------------------------------------
# 6. LoRALinear + inject_lora + merge_lora
# ---------------------------------------------------------------------------


def test_lora_inject_step_and_exact_merge():
    torch.manual_seed(0)
    net = _MockChaplinNet(d=16, n_enc=2, n_dec=1, vocab=12)
    orig_keys = set(net.state_dict().keys())

    x = torch.randn(2, 5, 16)
    net.eval()
    with torch.no_grad():
        y_init_ref = net(x)

    cfg = TrainConfig(lora_rank=4, lora_alpha=8.0, lora_dropout=0.05, lora_train_heads=True)
    adapted = inject_lora(net, cfg)
    assert len(adapted) > 0
    assert any(isinstance(m, LoRALinear) for m in net.modules())

    # Before any step, lora_B is zero -> output matches base identically
    net.eval()
    with torch.no_grad():
        y_after_inject = net(x)
    assert torch.allclose(y_after_inject, y_init_ref, atol=1e-6)

    # Verify trainable parameters are strictly LoRA params + heads
    trainable_names = {n for n, p in net.named_parameters() if p.requires_grad}
    assert all(("lora_A" in n or "lora_B" in n or n.startswith(("ctc.ctc_lo.", "decoder.output_layer."))) for n in trainable_names)

    # Perform an optimizer step so LoRA weights are non-zero
    net.train()
    opt = build_optimizer(net, cfg)
    target = torch.randn_like(y_init_ref)
    loss = nn.functional.mse_loss(net(x), target)
    loss.backward()
    opt.step()
    opt.zero_grad()

    # Compare output in eval mode BEFORE merge vs AFTER merge
    net.eval()
    with torch.no_grad():
        y_before_merge = net(x)
    assert not torch.allclose(y_before_merge, y_init_ref, atol=1e-4)

    merged = merge_lora(net)
    assert set(merged) == set(adapted)
    assert not any(isinstance(m, LoRALinear) for m in net.modules())
    assert set(net.state_dict().keys()) == orig_keys

    with torch.no_grad():
        y_after_merge = net(x)
    assert torch.allclose(y_before_merge, y_after_merge, atol=1e-5)


def test_lora_train_heads_false_freezes_heads():
    net = _MockChaplinNet(d=16, n_enc=1, n_dec=1, vocab=12)
    inject_lora(net, TrainConfig(lora_rank=4, lora_train_heads=False))
    named = dict(net.named_parameters())
    assert not named["ctc.ctc_lo.weight"].requires_grad
    assert not named["decoder.output_layer.weight"].requires_grad


def test_lora_scope_encoder_and_enc_xattn():
    # 1. lora_scope="encoder": only encoder.encoders.* adapted, entire decoder frozen,
    #    ctc.ctc_lo trainable when lora_train_heads=True, decoder.output_layer frozen!
    net_enc = _MockChaplinNet(d=16, n_enc=2, n_dec=2, vocab=12)
    orig_keys = set(net_enc.state_dict().keys())
    cfg_enc = TrainConfig(lora_rank=4, lora_scope="encoder", lora_train_heads=True)
    adapted_enc = inject_lora(net_enc, cfg_enc)

    assert len(adapted_enc) > 0
    assert all(p.startswith("encoder.encoders.") for p in adapted_enc)
    assert not any(p.startswith("decoder.") for p in adapted_enc)

    named_enc = dict(net_enc.named_parameters())
    assert named_enc["ctc.ctc_lo.weight"].requires_grad
    assert not named_enc["decoder.output_layer.weight"].requires_grad
    assert not any(p.requires_grad for n, p in named_enc.items() if n.startswith("decoder."))
    assert merge_lora(net_enc) and set(net_enc.state_dict().keys()) == orig_keys

    # Also verify encoder.embed.0 (Chaplin) and proj_encoder (Auto-AVSR) when explicitly targeted
    net_chap = _MockChaplinNet(d=16, n_enc=1, n_dec=1, vocab=12)
    adapted_chap = inject_lora(
        net_chap,
        TrainConfig(lora_rank=4, lora_scope="encoder", lora_targets=("0", "linear_q")),
    )
    assert "encoder.embed.0" in adapted_chap
    assert not any(p.startswith("decoder.") for p in adapted_chap)

    net_avsr = _MockAutoAvsrNet(d=16, n_enc=1, n_dec=1, vocab=12)
    adapted_avsr = inject_lora(
        net_avsr,
        TrainConfig(lora_rank=4, lora_scope="encoder", lora_targets=("proj_encoder", "linear_q")),
    )
    assert "proj_encoder" in adapted_avsr
    assert not any(p.startswith("decoder.") for p in adapted_avsr)

    # 2. lora_scope="enc_xattn" (VoxLRS-SA): encoder.encoders.* + decoder.decoders.*.src_attn.*
    #    decoder self_attn, feed_forward, output_layer stay frozen; ctc.ctc_lo follows lora_train_heads.
    net_xa = _MockChaplinNet(d=16, n_enc=2, n_dec=2, vocab=12)
    cfg_xa = TrainConfig(lora_rank=4, lora_scope="enc_xattn", lora_train_heads=True)
    adapted_xa = inject_lora(net_xa, cfg_xa)

    enc_paths = [p for p in adapted_xa if p.startswith("encoder.encoders.")]
    xattn_paths = [p for p in adapted_xa if p.startswith("decoder.decoders.") and ".src_attn." in p]
    assert len(enc_paths) > 0
    assert len(xattn_paths) == 2 * 4  # 2 decoder layers x (q, k, v, out)
    assert set(adapted_xa) == set(enc_paths) | set(xattn_paths)
    assert not any(".self_attn." in p and p.startswith("decoder.") for p in adapted_xa)
    assert not any(".feed_forward." in p and p.startswith("decoder.") for p in adapted_xa)

    named_xa = dict(net_xa.named_parameters())
    assert named_xa["ctc.ctc_lo.weight"].requires_grad
    assert not named_xa["decoder.output_layer.weight"].requires_grad
    assert not any(
        p.requires_grad
        for n, p in named_xa.items()
        if n.startswith("decoder.") and ".src_attn." not in n
    )

    # With lora_train_heads=False, ctc.ctc_lo is also frozen
    net_xa_nh = _MockChaplinNet(d=16, n_enc=1, n_dec=1, vocab=12)
    inject_lora(net_xa_nh, TrainConfig(lora_rank=4, lora_scope="enc_xattn", lora_train_heads=False))
    named_nh = dict(net_xa_nh.named_parameters())
    assert not named_nh["ctc.ctc_lo.weight"].requires_grad
    assert not named_nh["decoder.output_layer.weight"].requires_grad


# ---------------------------------------------------------------------------
# 7. MuonHybridOptimizer & ScheduleFreeAdamW
# ---------------------------------------------------------------------------


def test_newton_schulz_orthogonality():
    torch.manual_seed(0)
    for shape in [(16, 32), (32, 16), (24, 24)]:
        # Construct an ill-conditioned matrix and verify 5-step NS5 compresses all
        # singular values near 1 (Jordan 2024 quintic polynomial converges to ~[0.65, 1.25]).
        G = torch.randn(*shape)
        s_in = torch.linalg.svdvals(G)
        O = zeropower_via_newtonschulz5(G, steps=5)
        assert O.shape == G.shape
        s_out = torch.linalg.svdvals(O)
        assert s_out.min().item() > 0.5
        assert s_out.max().item() < 1.35
        assert (s_out.max() / s_out.min()).item() < (s_in.max() / s_in.min()).item()


def test_muon_hybrid_decreases_loss_on_toy_task():
    torch.manual_seed(42)
    X = torch.randn(64, 16)
    W_true = torch.randn(16, 8) / 4.0
    Y = X @ W_true

    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
    opt = MuonHybridOptimizer(model.parameters(), lr=2e-2, weight_decay=1e-3)

    init_loss = nn.functional.mse_loss(model(X), Y).item()
    for _ in range(100):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X), Y)
        loss.backward()
        opt.step()
    final_loss = nn.functional.mse_loss(model(X), Y).item()
    assert final_loss < init_loss * 0.05

    # Also verify hybrid split through build_optimizer on mock Chaplin model
    net = _MockChaplinNet(d=16, n_enc=2, n_dec=1, vocab=12)
    cfg = TrainConfig(optimizer="muon_hybrid", lr=1e-3, no_decay_1d=True)
    opt_h = build_optimizer(net, cfg)
    assert isinstance(opt_h, MuonHybridOptimizer)
    assert any(g.get("use_muon") is True for g in opt_h.param_groups)
    assert any(g.get("use_muon") is False for g in opt_h.param_groups)
    x = torch.randn(2, 4, 16)
    loss_h = net(x).pow(2).mean()
    loss_h.backward()
    opt_h.step()
    opt_h.zero_grad()


def test_schedule_free_adamw_decreases_loss_and_eval_weights():
    torch.manual_seed(7)
    X = torch.randn(64, 16)
    W_true = torch.randn(16, 4)
    Y = X @ W_true

    model = nn.Sequential(nn.Linear(16, 24), nn.ReLU(), nn.Linear(24, 4))
    opt = ScheduleFreeAdamW(model.parameters(), lr=2e-2, betas=(0.9, 0.98), weight_decay=1e-3, warmup_steps=5)

    init_loss = nn.functional.mse_loss(model(X), Y).item()
    for _ in range(80):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X), Y)
        loss.backward()
        opt.step()

    y_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with opt.eval_weights():
        x_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
        eval_loss = nn.functional.mse_loss(model(X), Y).item()

    # Averaged x weights differ from y weights and achieve low loss
    assert any(not torch.allclose(y_snap[k], x_snap[k], atol=1e-6) for k in y_snap)
    assert eval_loss < init_loss * 0.05

    # Restored cleanly back to y on context exit
    for k, v in model.state_dict().items():
        assert torch.allclose(v, y_snap[k], atol=1e-5)


# ---------------------------------------------------------------------------
# 8. WeightEMA, WeightSWA, wise_ft_merge
# ---------------------------------------------------------------------------


def test_weight_ema_and_swa_and_wise_ft():
    m = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema = WeightEMA(m, decay=0.8)

    with torch.no_grad():
        m.weight.fill_(2.0)
    ema.update(m)
    # 0.8 * 1.0 + 0.2 * 2.0 = 1.2
    assert torch.allclose(ema.state_dict()["weight"], torch.full((2, 3), 1.2), atol=1e-6)

    with ema.average_parameters(m):
        assert torch.allclose(m.weight, torch.full((2, 3), 1.2), atol=1e-6)
    assert torch.allclose(m.weight, torch.full((2, 3), 2.0), atol=1e-6)

    # SWA arithmetic mean across 3 checkpoints: 1.0, 2.0, 6.0 -> 3.0
    swa = WeightSWA()
    for val in (1.0, 2.0, 6.0):
        with torch.no_grad():
            m.weight.fill_(val)
        swa.update(m)
    assert torch.allclose(swa.state_dict()["weight"], torch.full((2, 3), 3.0), atol=1e-6)

    # WiSE-FT
    start = {"weight": torch.full((2, 3), 1.0), "step": torch.tensor(0)}
    tuned = {"weight": torch.full((2, 3), 5.0), "step": torch.tensor(10)}
    assert torch.allclose(wise_ft_merge(tuned, start, 1.0)["weight"], torch.full((2, 3), 5.0))
    assert torch.allclose(wise_ft_merge(tuned, start, 0.0)["weight"], torch.full((2, 3), 1.0))
    mid = wise_ft_merge(tuned, start, 0.25)
    assert torch.allclose(mid["weight"], torch.full((2, 3), 2.0))
    assert mid["step"].item() == 10


# ---------------------------------------------------------------------------
# 9. build_scheduler (all 4 schedules)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sched_name", ["onecycle", "onecycle_fix", "cosine", "wsd"])
def test_build_scheduler_all_schedules(sched_name):
    p1 = nn.Parameter(torch.randn(4, 4))
    p2 = nn.Parameter(torch.randn(4, 4))
    cfg = TrainConfig(lr=1e-3, schedule=sched_name, warmup_frac=0.2, min_lr_ratio=0.1)
    opt = torch.optim.AdamW(
        [{"params": [p1], "lr": 1e-3}, {"params": [p2], "lr": 2e-3}],
        betas=cfg.betas,
    )
    total_steps = 50
    sched = build_scheduler(opt, cfg, total_steps)

    lrs_g0: list[float] = []
    lrs_g1: list[float] = []
    betas0: list[float] = []
    for _ in range(total_steps):
        lrs_g0.append(opt.param_groups[0]["lr"])
        lrs_g1.append(opt.param_groups[1]["lr"])
        betas0.append(opt.param_groups[0]["betas"][0])
        opt.step()
        sched.step()

    # Peak reached and per-group 2x ratio preserved
    assert math.isclose(max(lrs_g0), 1e-3, rel_tol=1e-2)
    assert math.isclose(max(lrs_g1), 2e-3, rel_tol=1e-2)
    for a, b in zip(lrs_g0, lrs_g1):
        assert math.isclose(b / a, 2.0, rel_tol=1e-4)

    if sched_name == "onecycle":
        assert min(betas0) < 0.9  # momentum cycled by default
    elif sched_name == "onecycle_fix":
        assert all(math.isclose(b, 0.9, rel_tol=1e-9) for b in betas0)
    elif sched_name == "cosine":
        assert lrs_g0[0] < max(lrs_g0)
        assert math.isclose(lrs_g0[-1], 1e-4, rel_tol=1e-2)
    elif sched_name == "wsd":
        # Plateau in middle should have multiple steps at exact peak 1e-3
        plateau_steps = sum(1 for lr in lrs_g0 if math.isclose(lr, 1e-3, rel_tol=1e-6))
        assert plateau_steps >= 15
        assert math.isclose(lrs_g0[-1], 1e-4, rel_tol=1e-2)


# ---------------------------------------------------------------------------
# 10. rdrop_kl_loss & distill_kl_loss
# ---------------------------------------------------------------------------


def test_rdrop_kl_loss_properties_and_masking():
    torch.manual_seed(0)
    a = torch.randn(2, 5, 10, requires_grad=True)
    b = torch.randn(2, 5, 10, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)

    # Zero for identical logits
    assert rdrop_kl_loss(a, a.detach(), mask).item() == pytest.approx(0.0, abs=1e-6)

    # Positive and symmetric
    loss_ab = rdrop_kl_loss(a, b, mask)
    loss_ba = rdrop_kl_loss(b, a, mask)
    assert loss_ab.item() > 0.0
    assert torch.allclose(loss_ab, loss_ba, atol=1e-6)

    # Masked-out positions produce strictly zero gradient
    loss_ab.backward()
    assert a.grad is not None and b.grad is not None
    assert (a.grad[~mask] == 0).all()
    assert (b.grad[~mask] == 0).all()
    assert a.grad[mask].abs().sum().item() > 0.0


def test_cr_ctc_kl_loss_stop_grad_and_length_masking():
    import silent_dive.train_opt as train_opt

    assert "cr_ctc_kl_loss" in train_opt.__all__

    torch.manual_seed(42)
    z1 = torch.randn(3, 6, 10, requires_grad=True)
    z2 = torch.randn(3, 6, 10, requires_grad=True)
    lengths = torch.tensor([6, 4, 2], dtype=torch.long)
    mask = torch.arange(6).unsqueeze(0) < lengths.unsqueeze(1)
    n_valid = int(mask.sum().item())

    lp1 = torch.log_softmax(z1, dim=-1)
    lp2 = torch.log_softmax(z2, dim=-1)

    # Zero when identical
    assert cr_ctc_kl_loss(lp1, lp1.detach(), lengths).item() == pytest.approx(0.0, abs=1e-6)

    # Positive, symmetric, and forward value matches symmetric KL over valid frames
    loss_12 = cr_ctc_kl_loss(lp1, lp2, lengths)
    loss_21 = cr_ctc_kl_loss(lp2, lp1, lengths)
    assert loss_12.item() > 0.0
    assert torch.allclose(loss_12, loss_21, atol=1e-6)
    assert torch.allclose(loss_12, rdrop_kl_loss(z1.detach(), z2.detach(), mask), atol=1e-6)

    # Stop-gradient analytical gradient check on logits:
    # d/dz1 [0.5 * KL(sg(p2) || p1)] = 0.5 * (p1 - p2) / N_valid on valid frames, 0 on padded.
    loss_12.backward()
    p1 = lp1.detach().exp()
    p2 = lp2.detach().exp()
    expected_g1 = torch.where(mask.unsqueeze(-1), 0.5 * (p1 - p2) / n_valid, torch.zeros_like(p1))
    expected_g2 = torch.where(mask.unsqueeze(-1), 0.5 * (p2 - p1) / n_valid, torch.zeros_like(p2))
    assert torch.allclose(z1.grad, expected_g1, atol=1e-6)
    assert torch.allclose(z2.grad, expected_g2, atol=1e-6)
    assert (z1.grad[~mask] == 0).all()
    assert (z2.grad[~mask] == 0).all()

    # Verify stop-grad gradient differs from non-stop-grad rdrop_kl_loss
    z1_rd = z1.detach().clone().requires_grad_(True)
    z2_rd = z2.detach().clone().requires_grad_(True)
    rdrop_kl_loss(z1_rd, z2_rd, mask).backward()
    assert not torch.allclose(z1.grad, z1_rd.grad, atol=1e-4)

    # Corrupted padded frames (including NaN) must not pollute loss or gradients
    lp1_pad = lp1.detach().clone()
    lp2_pad = lp2.detach().clone()
    lp1_pad[~mask] = float("nan")
    lp2_pad[~mask] = float("nan")
    lp1_pad.requires_grad_(True)
    lp2_pad.requires_grad_(True)
    loss_pad = cr_ctc_kl_loss(lp1_pad, lp2_pad, lengths)
    assert torch.isfinite(loss_pad)
    assert torch.allclose(loss_pad, loss_12.detach(), atol=1e-6)
    loss_pad.backward()
    assert torch.isfinite(lp1_pad.grad).all() and torch.isfinite(lp2_pad.grad).all()
    assert (lp1_pad.grad[~mask] == 0).all() and (lp2_pad.grad[~mask] == 0).all()
    assert torch.allclose(lp1_pad.grad[mask], -0.5 * p2[mask] / n_valid, atol=1e-6)
    assert torch.allclose(lp2_pad.grad[mask], -0.5 * p1[mask] / n_valid, atol=1e-6)

    # Zero-length edge case returns 0 without NaN
    zero_loss = cr_ctc_kl_loss(lp1.detach(), lp2.detach(), torch.zeros(3, dtype=torch.long))
    assert zero_loss.item() == 0.0

    # Shape validation
    with pytest.raises(ValueError):
        cr_ctc_kl_loss(lp1, lp2[:, :4, :], lengths)
    with pytest.raises(ValueError):
        cr_ctc_kl_loss(lp1, lp2, lengths[:2])


def test_distill_kl_loss():
    torch.manual_seed(1)
    student = torch.randn(2, 4, 8, requires_grad=True)
    teacher = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)

    assert distill_kl_loss(student, student.detach(), mask, temp=2.0).item() == pytest.approx(0.0, abs=1e-6)
    loss = distill_kl_loss(student, teacher, mask, temp=2.0)
    assert loss.item() > 0.0
    loss.backward()
    assert teacher.grad is None
    assert (student.grad[~mask] == 0).all()
    assert student.grad[mask].abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 11. Auxiliary utilities: SAM, dropout override, BN freeze, bucketing, AMP
# ---------------------------------------------------------------------------


def test_sam_dropout_bn_bucket_amp_helpers():
    # SAM perturb and restore
    w = nn.Parameter(torch.tensor([3.0, 4.0]))
    opt = torch.optim.SGD([w], lr=0.1)
    w.grad = torch.tensor([3.0, 4.0])  # norm = 5
    sam_first_step(opt, rho=0.5)
    assert torch.allclose(w, torch.tensor([3.3, 4.4]), atol=1e-6)
    sam_second_step(opt)
    assert torch.allclose(w, torch.tensor([3.0, 4.0]), atol=1e-6)

    # override_dropout & freeze_batchnorm
    net = _MockChaplinNet(d=16, n_enc=1, n_dec=1)
    net.train()
    orig_p = override_dropout(net, 0.25)
    assert len(orig_p) > 0
    for m in net.modules():
        if isinstance(m, nn.Dropout):
            assert m.p == 0.25
    freeze_batchnorm(net)
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            assert not m.training

    # bucket_batches preserves all indices and reduces within-batch length spread
    lengths = [10, 80, 12, 78, 15, 82, 11, 79]
    batches = bucket_batches(lengths, batch_size=4, rng=random.Random(0), bucket=True)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(lengths)))
    spreads = [max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches]
    assert max(spreads) <= 10

    # amp_context works cleanly on cpu for "" and "bfloat16" and safely degrades "float16"
    for dt in ("", "bfloat16", "float16"):
        with amp_context("cpu", dt):
            _ = torch.ones(2, 2) + 1
