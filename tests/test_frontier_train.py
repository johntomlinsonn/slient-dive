"""Fast CPU-only unit tests for `silent_dive.frontier_train`."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from silent_dive import kernels
from silent_dive.frontier_train import (
    Conv1dLoRA,
    Conv2dLoRA,
    DoRALinear,
    apply_temporal_cutmix,
    build_loraplus_param_groups,
    build_protected_param_groups,
    compute_soft_phrase_weights,
    configure_decoder_protection,
    encode_from_cached_features,
    extract_frontend_cache,
    extract_post_layer3_cache,
    forward_from_layer3,
    gnmt_pool_rescore,
    inject_conv2d_lora,
    inject_conv_peft,
    lines_wise_ft_merge,
    loss_batch_cached,
    merge_conv2d_lora,
    merge_conv_peft,
    speed_perturb_features,
)
from test_kernels import MockChaplinE2E


# ---------------------------------------------------------------------------
# Lightweight CPU-only synthetic modules matching Chaplin / ResNet-18 naming
# ---------------------------------------------------------------------------


class _MiniAttn(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.linear_q = nn.Linear(d, d)
        self.linear_k = nn.Linear(d, d)
        self.linear_v = nn.Linear(d, d)
        self.linear_out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_out(self.linear_q(x) + self.linear_k(x) + self.linear_v(x))


class _MiniFFN(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.w_1 = nn.Linear(d, d * 2)
        self.w_2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.relu(self.w_1(x)))


class _MiniConvModule(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.pointwise_cov1 = nn.Conv1d(d, d * 2, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
        self.norm = nn.BatchNorm1d(d)
        self.pointwise_cov2 = nn.Conv1d(d, d, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = F.glu(self.pointwise_cov1(h), dim=1)
        h = self.pointwise_cov2(F.silu(self.norm(self.depthwise_conv(h))))
        return h.transpose(1, 2)


class _MiniEncBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.self_attn = _MiniAttn(d)
        self.conv_module = _MiniConvModule(d)
        self.feed_forward = _MiniFFN(d)
        self.norm_mha = nn.LayerNorm(d)
        self.norm_conv = nn.LayerNorm(d)
        self.norm_ff = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm_mha(x))
        x = x + self.conv_module(self.norm_conv(x))
        x = x + self.feed_forward(self.norm_ff(x))
        return x


class _MiniDecBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.self_attn = _MiniAttn(d)
        self.src_attn = _MiniAttn(d)
        self.feed_forward = _MiniFFN(d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        x = x + self.src_attn(self.norm2(x))
        x = x + self.feed_forward(self.norm3(x))
        return x


class _MiniResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if stride != 1 or c_in != c_out
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        r = self.downsample(x) if self.downsample is not None else x
        return F.relu(h + r)


class _MiniFrontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 4, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(4),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Module()
        self.trunk.layer1 = nn.Sequential(_MiniResBlock(4, 4))
        self.trunk.layer2 = nn.Sequential(_MiniResBlock(4, 8, stride=2))
        self.trunk.layer3 = nn.Sequential(_MiniResBlock(8, 8, stride=2))
        self.trunk.layer4 = nn.Sequential(_MiniResBlock(8, 16, stride=2), _MiniResBlock(16, 16))
        self.trunk.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.frontend3D(x)
        b, c, t, hh, ww = h.shape
        h2 = h.transpose(1, 2).reshape(b * t, c, hh, ww)
        h2 = self.trunk.layer4(self.trunk.layer3(self.trunk.layer2(self.trunk.layer1(h2))))
        return self.trunk.avgpool(h2).flatten(1).view(b, t, -1)


class _MiniFullNet(nn.Module):
    def __init__(self, d: int = 16, vocab: int = 24):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.frontend = _MiniFrontend()
        self.encoder.embed = nn.Sequential(nn.Linear(d, d))
        self.encoder.encoders = nn.ModuleList([_MiniEncBlock(d), _MiniEncBlock(d)])
        self.encoder.after_norm = nn.LayerNorm(d)

        self.decoder = nn.Module()
        self.decoder.embed = nn.Sequential(nn.Embedding(vocab, d))
        self.decoder.decoders = nn.ModuleList([_MiniDecBlock(d), _MiniDecBlock(d)])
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


class _ChaplinCachedWrapper:
    """CPU-only wrapper around `MockChaplinE2E` with real trunk.layer1..4 for cache/layer3 parity tests."""

    def __init__(self, vocab: int = 32, d_model: int = 16, seed: int = 0):
        torch.manual_seed(seed)
        self.device = "cpu"
        self.eos = vocab - 1
        self.vocab = vocab
        self.model = MockChaplinE2E(vocab=vocab, d_model=d_model, num_blocks=2)
        # Replace simple 1-conv frontend with a tiny ResNet-style frontend exposing trunk.layer1..4
        # Keep encoder.embed[1] (RelPositionalEncoding) intact, only updating input projection embed[0]
        self.model.encoder.frontend = _MiniFrontend()
        self.model.encoder.embed[0] = nn.Linear(16, d_model)

    def tokenize(self, phrase: str) -> list[int]:
        ws = phrase.strip().lower().split()
        return [1 + (sum(ord(ch) for ch in w) % (self.vocab - 2)) for w in ws] or [1]


# ---------------------------------------------------------------------------
# 1. Lossless PEFT Merge Parity: DoRALinear, Conv1dLoRA, Conv2dLoRA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bias", [True, False])
def test_dora_linear_identity_init_and_lossless_merge(bias):
    torch.manual_seed(0)
    base = nn.Linear(16, 24, bias=bias)
    x = torch.randn(3, 5, 16)
    with torch.no_grad():
        y0 = base(x)

    dora = DoRALinear(base, rank=4, alpha=8.0, dropout=0.05)
    dora.eval()
    with torch.no_grad():
        assert torch.allclose(dora(x), y0, atol=1e-6)

    # Simulate trained non-zero LoRA + magnitude weights
    with torch.no_grad():
        dora.lora_A.normal_(0.0, 0.2)
        dora.lora_B.normal_(0.0, 0.2)
        dora.magnitude.mul_(1.15)
        y_pre = dora(x)
    assert not torch.allclose(y_pre, y0, atol=1e-3)

    merged = dora.merge_and_unload()
    assert isinstance(merged, nn.Linear)
    assert merged.weight.requires_grad is True
    with torch.no_grad():
        y_post = merged(x)
    assert torch.allclose(y_pre, y_post, atol=1e-5)


@pytest.mark.parametrize("use_dora", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("bias", [True, False])
def test_conv1d_lora_lossless_merge_and_glu_backward(use_dora, stride, bias):
    torch.manual_seed(1)
    base = nn.Conv1d(12, 24, kernel_size=1, stride=stride, bias=bias)
    x = torch.randn(2, 12, 9)
    with torch.no_grad():
        y0 = base(x)

    wrapped = Conv1dLoRA(base, rank=4, alpha=8.0, dropout=0.0, use_dora=use_dora)
    wrapped.eval()
    with torch.no_grad():
        assert torch.allclose(wrapped(x), y0, atol=1e-6)

    # Backward through F.glu (verifies the non-contiguous gradient path works cleanly)
    wrapped.train()
    loss = F.glu(wrapped(x), dim=1).pow(2).mean()
    loss.backward()
    assert wrapped.lora_B.grad is not None and torch.isfinite(wrapped.lora_B.grad).all()

    with torch.no_grad():
        wrapped.lora_A.normal_(0.0, 0.25)
        wrapped.lora_B.normal_(0.0, 0.25)
        if use_dora and wrapped.magnitude is not None:
            wrapped.magnitude.mul_(0.9)
    wrapped.eval()
    with torch.no_grad():
        y_pre = wrapped(x)

    merged = wrapped.merge_and_unload()
    assert isinstance(merged, nn.Conv1d)
    assert merged.weight.requires_grad is True
    with torch.no_grad():
        y_post = merged(x)
    assert torch.allclose(y_pre, y_post, atol=1e-5)


def test_conv2d_lora_inject_and_lossless_merge():
    torch.manual_seed(2)
    net = _MiniFullNet()
    orig_keys = set(net.state_dict().keys())
    pixels = torch.randn(2, 1, 4, 32, 32)
    net.eval()
    with torch.no_grad():
        y0 = net.encoder.frontend(pixels)

    adapted = inject_conv2d_lora(net, target_prefix="trunk.layer4", rank=4, alpha=8.0)
    # 2 residual blocks in layer4 x 2 3x3 convs = 4 wrapped convs (1x1 downsample skipped!)
    assert len(adapted) == 4
    assert all(p.startswith("trunk.layer4.") and "downsample" not in p for p in adapted)
    # Idempotent second call
    assert inject_conv2d_lora(net, target_prefix="trunk.layer4", rank=4, alpha=8.0) == adapted

    with torch.no_grad():
        assert torch.allclose(net.encoder.frontend(pixels), y0, atol=1e-6)
        for mod in net.modules():
            if isinstance(mod, Conv2dLoRA):
                mod.lora_A.weight.normal_(0.0, 0.15)
                mod.lora_B.weight.normal_(0.0, 0.15)
        y_pre = net.encoder.frontend(pixels)
    assert not torch.allclose(y_pre, y0, atol=1e-4)

    merged = merge_conv2d_lora(net)
    assert len(merged) == 4
    assert not any(isinstance(m, Conv2dLoRA) for m in net.modules())
    assert set(net.state_dict().keys()) == orig_keys
    with torch.no_grad():
        y_post = net.encoder.frontend(pixels)
    assert torch.allclose(y_pre, y_post, atol=1e-5)


def test_inject_and_merge_conv_peft_parity():
    torch.manual_seed(3)
    net = _MiniFullNet(d=16, vocab=24)
    orig_keys = set(net.state_dict().keys())
    x = torch.randn(2, 6, 16)
    net.eval()
    with torch.no_grad():
        y0 = net(x)

    adapted = inject_conv_peft(
        net,
        rank=4,
        alpha=8.0,
        use_dora=True,
        unfreeze_dwconv=True,
        unfreeze_norms=True,
        train_embed=True,
        train_ctc_head=True,
        train_dec_xattn=True,
        train_dec_output=True,
        dropout=0.0,
    )
    assert any(isinstance(m, DoRALinear) for m in net.modules())
    assert any(isinstance(m, Conv1dLoRA) for m in net.modules())
    assert len(adapted) > 0

    named = dict(net.named_parameters())
    assert named["encoder.encoders.0.conv_module.depthwise_conv.weight"].requires_grad
    assert named["encoder.embed.0.weight"].requires_grad
    assert named["ctc.ctc_lo.weight"].requires_grad
    assert named["decoder.output_layer.weight"].requires_grad
    assert not named["decoder.decoders.0.self_attn.linear_q.weight"].requires_grad
    assert not named["decoder.decoders.0.feed_forward.w_1.weight"].requires_grad
    assert not named["encoder.frontend.frontend3D.0.weight"].requires_grad

    # Take one optimizer step
    net.train()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=5e-3)
    net(x).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()

    net.eval()
    with torch.no_grad():
        y_pre = net(x)
    assert not torch.allclose(y_pre, y0, atol=1e-4)

    merged = merge_conv_peft(net)
    assert set(merged) == set(adapted)
    assert set(net.state_dict().keys()) == orig_keys
    with torch.no_grad():
        y_post = net(x)
    assert torch.allclose(y_pre, y_post, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Decoder-LM Protection (H3 fix) & LoRA+ 12x Parameter Groups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("freeze_dec_lm", [True, False])
def test_configure_decoder_protection_keeps_output_layer_trainable(freeze_dec_lm):
    net = _MiniFullNet(d=16, vocab=24)
    lr_mults = configure_decoder_protection(
        net,
        freeze_dec_lm=freeze_dec_lm,
        dec_lm_lr_mult=0.15,
        dec_xattn_lr_mult=0.5,
        dec_out_lr_mult=0.6,
    )
    named = dict(net.named_parameters())

    # Frontend & decoder.embed always frozen
    assert not named["encoder.frontend.frontend3D.0.weight"].requires_grad
    assert not named["decoder.embed.0.weight"].requires_grad

    # H3 fix: decoder.output_layer and decoder.after_norm MUST stay trainable even when freeze_dec_lm=True!
    assert named["decoder.output_layer.weight"].requires_grad is True
    assert named["decoder.after_norm.weight"].requires_grad is True
    assert lr_mults["decoder.output_layer.weight"] == pytest.approx(0.6)
    assert lr_mults["decoder.after_norm.weight"] == pytest.approx(0.6)

    # Decoder cross-attention (src_attn + norm2) always trainable at dec_xattn_lr_mult
    assert named["decoder.decoders.0.src_attn.linear_q.weight"].requires_grad is True
    assert named["decoder.decoders.0.norm2.weight"].requires_grad is True
    assert lr_mults["decoder.decoders.0.src_attn.linear_q.weight"] == pytest.approx(0.5)

    # Decoder LM sublayers follow freeze_dec_lm
    for k in (
        "decoder.decoders.0.self_attn.linear_q.weight",
        "decoder.decoders.0.feed_forward.w_1.weight",
        "decoder.decoders.0.norm1.weight",
        "decoder.decoders.0.norm3.weight",
    ):
        assert named[k].requires_grad is (not freeze_dec_lm)
        if not freeze_dec_lm:
            assert lr_mults[k] == pytest.approx(0.15)

    # Encoder & CTC head stay at 1.0
    assert lr_mults["encoder.encoders.0.self_attn.linear_q.weight"] == pytest.approx(1.0)
    assert lr_mults["ctc.ctc_lo.weight"] == pytest.approx(1.0)

    # build_protected_param_groups translates multipliers + 1D no-decay cleanly
    groups = build_protected_param_groups(net, lr=1e-4, lr_mults=lr_mults, weight_decay=0.03, no_decay_1d=True)
    p_lr = {id(p): g["lr"] for g in groups for p in g["params"]}
    p_wd = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert p_lr[id(named["decoder.output_layer.weight"])] == pytest.approx(6e-5)
    assert p_lr[id(named["decoder.decoders.0.src_attn.linear_q.weight"])] == pytest.approx(5e-5)
    assert p_wd[id(named["decoder.output_layer.weight"])] == pytest.approx(0.03)
    assert p_wd[id(named["decoder.after_norm.weight"])] == 0.0


def test_build_loraplus_param_groups_12x_ratio():
    net = _MiniFullNet(d=16, vocab=24)
    inject_conv_peft(net, rank=4, alpha=8.0, use_dora=True, dropout=0.0)
    inject_conv2d_lora(net, target_prefix="trunk.layer4", rank=2, alpha=4.0)

    groups = build_loraplus_param_groups(net, lr=1e-4, lr_b_mult=12.0, weight_decay=0.03, no_decay_1d=True)
    by_param = {id(p): (g["name"], g["lr"], g["weight_decay"]) for g in groups for p in g["params"]}

    lora_a_seen = lora_b_seen = mag_seen = conv2d_b_seen = 0
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        role, lr_val, wd_val = by_param[id(p)]
        if name.endswith(".lora_B") or name.endswith(".lora_B.weight"):
            assert role == "lora_B"
            assert lr_val == pytest.approx(1.2e-3)
            assert wd_val == pytest.approx(0.03)
            lora_b_seen += 1
            if name.endswith(".lora_B.weight"):
                conv2d_b_seen += 1
        elif name.endswith(".lora_A") or name.endswith(".lora_A.weight"):
            assert role == "lora_A"
            assert lr_val == pytest.approx(1e-4)
            lora_a_seen += 1
        elif name.endswith(".magnitude"):
            assert role == "dora_magnitude"
            assert lr_val == pytest.approx(1e-4)
            assert wd_val == 0.0
            mag_seen += 1

    assert lora_a_seen > 0 and lora_b_seen == lora_a_seen and mag_seen > 0 and conv2d_b_seen == 4


# ---------------------------------------------------------------------------
# 3. Frontend / Post-Layer3 Caching, Temporal CutMix, & Cached Batch Loss
# ---------------------------------------------------------------------------


def test_frontend_cache_and_post_layer3_parity_and_cached_loss():
    model = _ChaplinCachedWrapper(vocab=32, d_model=16, seed=4)
    model.model.eval()

    rng_np = np.random.default_rng(7)
    crops = [
        rng_np.integers(30, 220, size=(12, 96, 96), dtype=np.uint8),
        rng_np.integers(30, 220, size=(16, 96, 96), dtype=np.uint8),
    ]
    phrases = ["open mail app", "scroll down a page"]

    # Baseline encode_batch reference
    with torch.no_grad():
        enc_ref, lens_ref, _ = kernels.encode_batch(model, crops)

    # 1. extract_frontend_cache + encode_from_cached_features parity
    fe_cache = extract_frontend_cache(
        model,
        [("c0", crops[0]), ("c1", crops[1])],
        n_views=2,
        seed=0,
        use_bf16=False,
    )
    assert set(fe_cache) == {"c0", "c1"}
    assert len(fe_cache["c0"]) == 2
    assert fe_cache["c0"][0].dtype == torch.float16
    assert tuple(fe_cache["c0"][0].shape) == (12, 16)

    with torch.no_grad():
        enc_cached, lens_cached, _ = encode_from_cached_features(
            model,
            [fe_cache["c0"][0], fe_cache["c1"][0]],
            speed_range=(1.0, 1.0),
        )
    assert torch.equal(lens_cached, lens_ref)
    assert torch.allclose(enc_cached, enc_ref, atol=2e-2)  # fp16 cache quantization

    # 2. extract_post_layer3_cache + forward_from_layer3 exact fp32 parity
    l3_cache = extract_post_layer3_cache(
        model,
        crops,
        n_views=2,
        seed=0,
        dtype=torch.float32,
    )
    assert len(l3_cache) == 2 and len(l3_cache[0]) == 2
    assert l3_cache[0][0].ndim == 4 and l3_cache[0][0].shape[0] == 12
    with torch.no_grad():
        enc_l3, lens_l3, _ = forward_from_layer3(model, [l3_cache[0][0], l3_cache[1][0]])
    assert torch.equal(lens_l3, lens_ref)
    assert torch.allclose(enc_l3, enc_ref, atol=1e-4)

    # 3. speed_perturb_features respects min_frames_list
    sp = speed_perturb_features(
        [fe_cache["c0"][0], fe_cache["c1"][0]],
        speed_range=(0.5, 0.7),
        min_frames_list=[10, 14],
        rng=random.Random(0),
    )
    assert sp[0].shape[0] >= 10 and sp[1].shape[0] >= 14

    # 4. loss_batch_cached (standard + CR-CTC + sample_weights) runs cleanly on CPU
    model.model.train()
    for cr_alpha in (0.0, 0.2):
        model.model.zero_grad()
        loss = loss_batch_cached(
            model,
            [fe_cache["c0"][0], fe_cache["c1"][0]],
            phrases,
            ctc_weight=0.1,
            cr_ctc_alpha=cr_alpha,
            sample_weights=[0.7, 1.3],
            rng=random.Random(1),
            amp_dtype="",
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert model.model.ctc.ctc_lo.weight.grad is not None
        assert torch.isfinite(model.model.ctc.ctc_lo.weight.grad).all()


def test_apply_temporal_cutmix_shapes_and_transcripts():
    feats = [torch.full((10, 8), 1.0), torch.full((14, 8), 3.0), torch.full((12, 8), 5.0)]
    phrases = ["open mail", "close tab", "go back"]
    mins = [4, 5, 4]

    # prob=0.0 is an exact no-op
    f0, p0, m0 = apply_temporal_cutmix(feats, phrases, mins, random.Random(0), prob=0.0)
    assert p0 == phrases and m0 == mins and all(torch.equal(a, b) for a, b in zip(f0, feats))

    # prob=1.0 concatenates every item with a partner + 2-frame mean gap
    f1, p1, m1 = apply_temporal_cutmix(
        feats, phrases, mins, random.Random(0), prob=1.0, gap_frames=2, max_frames=50
    )
    assert len(f1) == len(p1) == len(m1) == 3
    for i in range(3):
        parts = p1[i].split()
        assert len(parts) == 4  # two 2-word phrases joined
        assert p1[i].startswith(phrases[i] + " ")
        partner_phrase = p1[i][len(phrases[i]) + 1 :]
        j = phrases.index(partner_phrase)
        assert f1[i].shape == (feats[i].shape[0] + 2 + feats[j].shape[0], 8)
        assert m1[i] == mins[i] + mins[j] + 1
        # Middle gap frames equal average of the two clips' means
        expected_gap = 0.5 * (feats[i].mean(0) + feats[j].mean(0))
        assert torch.allclose(f1[i][feats[i].shape[0]], expected_gap, atol=1e-6)

    # max_frames cap prevents oversized concatenations
    f_cap, p_cap, _ = apply_temporal_cutmix(
        feats, phrases, mins, random.Random(0), prob=1.0, gap_frames=2, max_frames=15
    )
    assert p_cap == phrases


# ---------------------------------------------------------------------------
# 4. LiNeS Block-Wise WiSE-FT & Soft Phrase Weights
# ---------------------------------------------------------------------------


def test_lines_wise_ft_merge_5_block_routing():
    keys = [
        "encoder.encoders.0.conv_module.depthwise_conv.weight",
        "ctc.ctc_lo.weight",
        "decoder.output_layer.weight",
        "decoder.after_norm.weight",
        "decoder.decoders.0.src_attn.linear_q.weight",
        "decoder.decoders.0.norm2.weight",
        "decoder.decoders.0.self_attn.linear_q.weight",
        "encoder.encoders.0.self_attn.linear_q.weight",
    ]
    start = {k: torch.zeros(2, 2) for k in keys}
    tuned = {k: torch.ones(2, 2) for k in keys}
    start["encoder.encoders.0.conv_module.norm.num_batches_tracked"] = torch.tensor(0)
    tuned["encoder.encoders.0.conv_module.norm.num_batches_tracked"] = torch.tensor(42)

    merged = lines_wise_ft_merge(
        tuned,
        start,
        alpha_enc=0.95,
        alpha_conv=1.0,
        alpha_dec_xattn=0.80,
        alpha_dec_lm=0.60,
        alpha_head=0.85,
    )
    assert torch.allclose(merged[keys[0]], torch.full((2, 2), 1.00))  # conv
    assert torch.allclose(merged[keys[1]], torch.full((2, 2), 0.85))  # head (ctc)
    assert torch.allclose(merged[keys[2]], torch.full((2, 2), 0.85))  # head (dec out)
    assert torch.allclose(merged[keys[3]], torch.full((2, 2), 0.85))  # head (dec after_norm)
    assert torch.allclose(merged[keys[4]], torch.full((2, 2), 0.80))  # dec xattn
    assert torch.allclose(merged[keys[5]], torch.full((2, 2), 0.80))  # dec norm2
    assert torch.allclose(merged[keys[6]], torch.full((2, 2), 0.60))  # dec LM
    assert torch.allclose(merged[keys[7]], torch.full((2, 2), 0.95))  # encoder
    assert merged["encoder.encoders.0.conv_module.norm.num_batches_tracked"].item() == 42

    with pytest.raises(ValueError):
        lines_wise_ft_merge(tuned, start, alpha_dec_lm=1.5)


def test_compute_soft_phrase_weights():
    clips = [
        SimpleNamespace(meta={"phrase": "scroll down a page", "mode": "mouthed"})
        for _ in range(4)
    ] + [
        SimpleNamespace(meta={"phrase": "open mail app", "mode": "mouthed"}),
        SimpleNamespace(meta={"phrase": "open mail app", "mode": "aloud"}),
        SimpleNamespace(meta={"phrase": "close this tab", "mode": "mouthed"}),
    ]

    # power=0.5: 4x phrase gets 4^-0.5 = 0.5x per clip vs 1x phrase (so 2x total instead of 4x)
    w_half = compute_soft_phrase_weights(clips, power=0.5)
    assert math.isclose(sum(w_half) / len(w_half), 1.0, rel_tol=1e-6)
    assert math.isclose(w_half[0] / w_half[6], 0.5, rel_tol=1e-6)
    assert math.isclose(w_half[4] / w_half[6], 2.0 ** -0.5, rel_tol=1e-6)

    # power=0.0: uniform
    w_zero = compute_soft_phrase_weights(clips, power=0.0)
    assert all(math.isclose(w, 1.0, rel_tol=1e-6) for w in w_zero)

    # power=1.0: exact inverse frequency (sum of 4x phrase == weight of 1x phrase)
    w_one = compute_soft_phrase_weights(clips, power=1.0)
    assert math.isclose(sum(w_one[:4]), w_one[6], rel_tol=1e-6)

    # mouthed_weight scales mouthed clips relative to aloud
    w_mw = compute_soft_phrase_weights(clips, power=0.5, mouthed_weight=2.0)
    assert math.isclose(w_mw[4] / w_mw[5], 2.0, rel_tol=1e-6)
    assert compute_soft_phrase_weights([]) == []


# ---------------------------------------------------------------------------
# 5. GNMT Length-De-Biased Pool-15 N-Best Rescorer
# ---------------------------------------------------------------------------


def test_gnmt_pool_rescore_fixes_shorter_phrase_bias():
    # Realistic TED-talk LM bias scenario:
    # Raw LM strongly prefers shorter hallucination "rename this" (-10.0) over
    # longer true command "what time is it" (-14.0), even though both have similar visual rank!
    system_nbests = {
        "chaplin": ["what time is it", "rename this"],
        "auto_avsr": ["what time is it", "rename this"],
        "together": ["rename this", "what time is it"],
    }
    raw_lm = {
        "rename this": -10.0,
        "what time is it": -14.0,
    }

    # Without GNMT normalization (gnmt_gamma=0.0) and word_bonus=0.0, raw LM prefers "rename this"
    raw_ranked = gnmt_pool_rescore(
        system_nbests,
        raw_lm,
        rank_temp=2.0,
        lm_alpha=0.2,
        word_bonus=0.0,
        gnmt_gamma=0.0,
    )
    assert raw_ranked[0] == "rename this"

    # With GNMT length de-biasing + word_bonus (default proven R3 settings), "what time is it" wins!
    gnmt_ranked = gnmt_pool_rescore(system_nbests, raw_lm)
    assert gnmt_ranked[0] == "what time is it"

    # Also verify callable LM scorer, dict LM scores, return_scores=True, and None LM fallback
    scored = gnmt_pool_rescore(
        [system_nbests["chaplin"], system_nbests["auto_avsr"], system_nbests["together"]],
        lambda texts: [raw_lm[t] for t in texts],
        return_scores=True,
    )
    assert scored[0][0] == "what time is it"
    assert scored[0][1] > scored[1][1]

    dict_lm = {
        "rename this": {"lm_raw": -10.0, "n_tokens": 2, "n_words": 2},
        "what time is it": {"lm_raw": -14.0, "n_tokens": 4, "n_words": 4},
    }
    assert gnmt_pool_rescore(system_nbests, dict_lm)[0] == "what time is it"
    assert gnmt_pool_rescore(system_nbests, None)[0] == "what time is it"
    assert gnmt_pool_rescore([[], [], []], None) == []
