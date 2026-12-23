"""Unit tests for `silent_dive.kernels` using lightweight Chaplin & Auto-AVSR mocks."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from silent_dive.kernels import (
    encode_batch,
    loss_batch,
    make_non_pad_mask,
    patch_model_kernels,
    subsequent_mask,
)
from silent_dive.models import pixels


# ---------------------------------------------------------------------------
# Lightweight ESPnet-faithful mock modules (exact Chaplin & Auto-AVSR bugs)
# ---------------------------------------------------------------------------


class MultiHeadedAttention(nn.Module):
    def __init__(self, n_head: int, n_feat: int, dropout_rate: float = 0.0):
        super().__init__()
        self.d_k = n_feat // n_head
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward_qkv(self, query, key, value):
        b = query.size(0)
        q = self.linear_q(query).view(b, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(key).view(b, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value).view(b, -1, self.h, self.d_k).transpose(1, 2)
        return q, k, v

    def forward_attention(self, value, scores, mask, rtn_attn=False):
        b = value.size(0)
        if mask is not None:
            inv = mask.unsqueeze(1).eq(0)
            # Reproduces Chaplin's numpy.finfo bug (crashes on bfloat16, forces CPU sync).
            min_value = float(np.finfo(torch.tensor(0, dtype=scores.dtype).numpy().dtype).min)
            scores = scores.masked_fill(inv, min_value)
            self.attn = torch.softmax(scores, dim=-1).masked_fill(inv, 0.0)
        else:
            self.attn = torch.softmax(scores, dim=-1)
        x = torch.matmul(self.dropout(self.attn), value)
        x = x.transpose(1, 2).contiguous().view(b, -1, self.h * self.d_k)
        if rtn_attn:
            return self.linear_out(x), self.attn
        return self.linear_out(x)

    def forward(self, query, key, value, mask, rtn_attn=False):
        q, k, v = self.forward_qkv(query, key, value)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return self.forward_attention(v, scores, mask, rtn_attn)


class RelPositionMultiHeadedAttention(MultiHeadedAttention):
    def __init__(self, n_head: int, n_feat: int, dropout_rate: float = 0.0, zero_triu: bool = False):
        super().__init__(n_head, n_feat, dropout_rate)
        self.zero_triu = zero_triu
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.Tensor(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.Tensor(self.h, self.d_k))
        nn.init.xavier_uniform_(self.pos_bias_u)
        nn.init.xavier_uniform_(self.pos_bias_v)

    def rel_shift(self, x):
        zero_pad = torch.zeros((*x.size()[:3], 1), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=-1)
        x_padded = x_padded.view(*x.size()[:2], x.size(3) + 1, x.size(2))
        x = x_padded[:, :, 1:].view_as(x)[:, :, :, : x.size(-1) // 2 + 1]
        if self.zero_triu:
            ones = torch.ones((x.size(2), x.size(3)), device=x.device)
            x = x * torch.tril(ones, x.size(3) - x.size(2))[None, None, :, :]
        return x

    def forward(self, query, key, value, pos_emb, mask):
        q, k, v = self.forward_qkv(query, key, value)
        q = q.transpose(1, 2)
        p = self.linear_pos(pos_emb).view(pos_emb.size(0), -1, self.h, self.d_k).transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        matrix_ac = torch.matmul(q_u, k.transpose(-2, -1))
        matrix_bd = self.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)
        return self.forward_attention(v, scores, mask)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout_rate: float = 0.0, max_len: int = 128, reverse: bool = False):
        super().__init__()
        self.d_model = d_model
        self.reverse = reverse
        self.xscale = math.sqrt(d_model)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.pe = None
        self.extend_pe(torch.tensor(0.0).expand(1, max_len))

    def extend_pe(self, x):
        if self.pe is not None and self.pe.size(1) >= x.size(1):
            if self.pe.dtype != x.dtype or self.pe.device != x.device:
                self.pe = self.pe.to(dtype=x.dtype, device=x.device)
            return
        pe = torch.zeros(x.size(1), self.d_model)
        pos = torch.arange(0, x.size(1), dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.pe = pe.unsqueeze(0).to(device=x.device, dtype=x.dtype)

    def forward(self, x):
        self.extend_pe(x)
        return self.dropout(x * self.xscale + self.pe[:, : x.size(1)])


class RelPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout_rate: float = 0.0, max_len: int = 128):
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.pe = None
        self.extend_pe(torch.tensor(0.0).expand(1, max_len))

    def extend_pe(self, x):
        if self.pe is not None and self.pe.size(1) >= x.size(1) * 2 - 1:
            if self.pe.dtype != x.dtype or self.pe.device != x.device:
                self.pe = self.pe.to(dtype=x.dtype, device=x.device)
            return
        pe_pos = torch.zeros(x.size(1), self.d_model)
        pe_neg = torch.zeros(x.size(1), self.d_model)
        pos = torch.arange(0, x.size(1), dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model))
        pe_pos[:, 0::2] = torch.sin(pos * div)
        pe_pos[:, 1::2] = torch.cos(pos * div)
        pe_neg[:, 0::2] = torch.sin(-pos * div)
        pe_neg[:, 1::2] = torch.cos(-pos * div)
        pe = torch.cat([torch.flip(pe_pos, [0]).unsqueeze(0), pe_neg[1:].unsqueeze(0)], dim=1)
        self.pe = pe.to(device=x.device, dtype=x.dtype)

    def forward(self, x):
        self.extend_pe(x)
        x = x * self.xscale
        pos_emb = self.pe[:, self.pe.size(1) // 2 - x.size(1) + 1 : self.pe.size(1) // 2 + x.size(1)]
        return self.dropout(x), self.dropout(pos_emb)


class ConvolutionModule(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 15, bias: bool = True):
        super().__init__()
        self.pointwise_cov1 = nn.Conv1d(channels, 2 * channels, 1, bias=bias)
        self.depthwise_conv = nn.Conv1d(
            channels, channels, kernel_size, padding=(kernel_size - 1) // 2, groups=channels, bias=bias
        )
        self.norm = nn.BatchNorm1d(channels)
        self.pointwise_cov2 = nn.Conv1d(channels, channels, 1, bias=bias)
        self.activation = nn.SiLU()

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.glu(self.pointwise_cov1(x), dim=1)
        x = self.activation(self.norm(self.depthwise_conv(x)))
        x = self.pointwise_cov2(x)
        return x.transpose(1, 2)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout_rate: float = 0.0):
        super().__init__()
        self.w_1 = nn.Linear(d_model, hidden)
        self.w_2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        return self.w_2(self.dropout(F.silu(self.w_1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, size: int, n_head: int, hidden: int, kernel_size: int = 15, dropout_rate: float = 0.0):
        super().__init__()
        self.self_attn = RelPositionMultiHeadedAttention(n_head, size, dropout_rate)
        self.feed_forward = PositionwiseFeedForward(size, hidden, dropout_rate)
        self.feed_forward_macaron = PositionwiseFeedForward(size, hidden, dropout_rate)
        self.conv_module = ConvolutionModule(size, kernel_size)
        self.norm_ff = nn.LayerNorm(size)
        self.norm_ff_macaron = nn.LayerNorm(size)
        self.norm_mha = nn.LayerNorm(size)
        self.norm_conv = nn.LayerNorm(size)
        self.norm_final = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout_rate)
        self.size = size
        self.ff_scale = 0.5
        self.normalize_before = True
        self.concat_after = False
        self.macaron_style = True

    def forward(self, x_input, mask, cache=None):
        x, pos_emb = x_input if isinstance(x_input, tuple) else (x_input, None)
        x = x + self.ff_scale * self.dropout(self.feed_forward_macaron(self.norm_ff_macaron(x)))
        residual = x
        x_norm = self.norm_mha(x)
        x_att = self.self_attn(x_norm, x_norm, x_norm, pos_emb, mask)
        x = residual + self.dropout(x_att)
        # Unpatched: intentionally leaks padding into ConvolutionModule!
        x = x + self.dropout(self.conv_module(self.norm_conv(x)))
        x = x + self.ff_scale * self.dropout(self.feed_forward(self.norm_ff(x)))
        x = self.norm_final(x)
        return (x, pos_emb), mask


class MultiSequential(nn.Sequential):
    def forward(self, *args):
        for m in self:
            args = m(*args)
        return args


class MockConv3dFrontend(nn.Module):
    def __init__(self, out_dim: int, layout: str):
        super().__init__()
        self.layout = layout  # "chaplin" -> (B,1,T,H,W), "auto_avsr" -> (B,T,1,H,W)
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 4, kernel_size=(5, 7, 7), stride=(1, 4, 4), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(4),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(4, out_dim)

    def forward(self, xs_pad: torch.Tensor) -> torch.Tensor:
        if self.layout == "auto_avsr":
            xs_pad = xs_pad.transpose(2, 1)
        b, _, _, _, _ = xs_pad.shape
        x = self.frontend3D(xs_pad)  # (B, 4, T, H', W')
        t = x.shape[2]
        x = x.transpose(1, 2).reshape(b * t, 4, x.shape[3], x.shape[4])
        x = self.pool(x).flatten(1)
        return self.proj(x).view(b, t, -1)


class MockDecoderLayer(nn.Module):
    def __init__(self, size: int, n_head: int, hidden: int, dropout_rate: float = 0.0):
        super().__init__()
        self.self_attn = MultiHeadedAttention(n_head, size, dropout_rate)
        self.src_attn = MultiHeadedAttention(n_head, size, dropout_rate)
        self.feed_forward = PositionwiseFeedForward(size, hidden, dropout_rate)
        self.norm1 = nn.LayerNorm(size)
        self.norm2 = nn.LayerNorm(size)
        self.norm3 = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, tgt, tgt_mask, memory, memory_mask):
        tgt = tgt + self.dropout(self.self_attn(self.norm1(tgt), self.norm1(tgt), self.norm1(tgt), tgt_mask))
        tgt = tgt + self.dropout(self.src_attn(self.norm2(tgt), memory, memory, memory_mask))
        tgt = tgt + self.dropout(self.feed_forward(self.norm3(tgt)))
        return tgt, tgt_mask, memory, memory_mask


class MockDecoder(nn.Module):
    def __init__(self, vocab: int, size: int, n_head: int, hidden: int, num_blocks: int = 2):
        super().__init__()
        self.embed = nn.Sequential(nn.Embedding(vocab, size), PositionalEncoding(size, 0.0))
        self.decoders = MultiSequential(*[MockDecoderLayer(size, n_head, hidden) for _ in range(num_blocks)])
        self.after_norm = nn.LayerNorm(size)
        self.output_layer = nn.Linear(size, vocab)
        self.normalize_before = True

    def forward(self, tgt, tgt_mask, memory, memory_mask):
        x = self.embed(tgt)
        x, tgt_mask, memory, memory_mask = self.decoders(x, tgt_mask, memory, memory_mask)
        x = self.output_layer(self.after_norm(x))
        return x, tgt_mask


class MockCTC(nn.Module):
    def __init__(self, vocab: int, size: int, dropout_rate: float = 0.0):
        super().__init__()
        self.ctc_lo = nn.Linear(size, vocab)
        self.dropout = nn.Dropout(dropout_rate)


class MockChaplinEncoder(nn.Module):
    def __init__(self, d_model: int = 32, n_head: int = 4, num_blocks: int = 3):
        super().__init__()
        self.frontend = MockConv3dFrontend(16, layout="chaplin")
        self.embed = nn.Sequential(nn.Linear(16, d_model), RelPositionalEncoding(d_model, 0.0))
        self.encoders = MultiSequential(
            *[EncoderLayer(d_model, n_head, d_model * 2, kernel_size=15) for _ in range(num_blocks)]
        )
        self.after_norm = nn.LayerNorm(d_model)
        self.normalize_before = True

    def forward(self, xs, masks):
        xs = self.frontend(xs)
        xs = self.embed(xs)
        xs, masks = self.encoders(xs, masks)
        xs = xs[0] if isinstance(xs, tuple) else xs
        return self.after_norm(xs), masks


class MockAutoAvsrEncoder(nn.Module):
    def __init__(self, d_model: int = 32, n_head: int = 4, num_blocks: int = 3):
        super().__init__()
        self.embed = nn.Sequential(RelPositionalEncoding(d_model, 0.0))
        self.encoders = MultiSequential(
            *[EncoderLayer(d_model, n_head, d_model * 2, kernel_size=15) for _ in range(num_blocks)]
        )
        self.after_norm = nn.LayerNorm(d_model)
        self.normalize_before = True

    def forward(self, xs, masks):
        xs = self.embed(xs)
        xs, masks = self.encoders(xs, masks)
        xs = xs[0] if isinstance(xs, tuple) else xs
        return self.after_norm(xs), masks


class MockChaplinE2E(nn.Module):
    def __init__(self, vocab: int = 40, d_model: int = 32, num_blocks: int = 3):
        super().__init__()
        self.encoder = MockChaplinEncoder(d_model=d_model, num_blocks=num_blocks)
        self.decoder = MockDecoder(vocab, d_model, 4, d_model * 2, num_blocks=2)
        self.ctc = MockCTC(vocab, d_model)


class MockAutoAvsrE2E(nn.Module):
    def __init__(self, vocab: int = 40, d_model: int = 32, num_blocks: int = 3):
        super().__init__()
        self.frontend = MockConv3dFrontend(16, layout="auto_avsr")
        self.proj_encoder = nn.Linear(16, d_model)
        self.encoder = MockAutoAvsrEncoder(d_model=d_model, num_blocks=num_blocks)
        self.decoder = MockDecoder(vocab, d_model, 4, d_model * 2, num_blocks=2)
        self.ctc = MockCTC(vocab, d_model)


class MockModelWrapper:
    def __init__(self, family: str, vocab: int = 40, d_model: int = 32, num_blocks: int = 3, seed: int = 42):
        torch.manual_seed(seed)
        self.family = family
        self.device = "cpu"
        self.eos = vocab - 1
        self.model = (
            MockChaplinE2E(vocab, d_model, num_blocks)
            if family == "chaplin"
            else MockAutoAvsrE2E(vocab, d_model, num_blocks)
        )
        # Initialize non-zero conv biases to strongly test bias-leakage prevention!
        for m in self.model.modules():
            if isinstance(m, ConvolutionModule):
                nn.init.uniform_(m.pointwise_cov1.bias, 0.5, 1.5)
                nn.init.uniform_(m.pointwise_cov2.bias, -1.0, 1.0)
                nn.init.uniform_(m.depthwise_conv.bias, -0.5, 0.5)
        self.model.eval()

    def tokenize(self, phrase: str) -> list[int]:
        if not phrase:
            return []
        return [(ord(ch) % (self.eos - 2)) + 1 for ch in phrase]

    def encode(self, crops: np.ndarray) -> torch.Tensor:
        if self.family == "chaplin":
            x = pixels(crops).to(self.device)[None, None]
            return self.model.encoder(x, None)[0][0]
        x = pixels(crops).to(self.device)[None, :, None]
        return self.model.encoder(self.model.proj_encoder(self.model.frontend(x)), None)[0][0]


def _reference_loss_of(model: MockModelWrapper, crops: np.ndarray, phrase: str, ctc_weight=0.1, smoothing=0.1):
    """Exact replica of `silent_dive.tune.loss_of` without vendor imports."""
    enc = model.encode(crops)
    y = torch.tensor(model.tokenize(phrase), dtype=torch.long)
    log_p = model.model.ctc.ctc_lo(model.model.ctc.dropout(enc)).log_softmax(-1).cpu()
    ctc = F.ctc_loss(
        log_p[:, None],
        y[None],
        torch.tensor([len(log_p)]),
        torch.tensor([len(y)]),
        reduction="sum",
        zero_infinity=True,
    ).to(model.device)
    eos = torch.tensor([model.eos], dtype=torch.long)
    inp = torch.cat([eos, y])[None].to(model.device)
    out = torch.cat([y, eos]).to(model.device)
    logits, _ = model.model.decoder(inp, subsequent_mask(inp.size(1), device=inp.device)[None], enc[None], None)
    return ctc_weight * ctc + (1 - ctc_weight) * F.cross_entropy(
        logits[0], out, label_smoothing=smoothing, reduction="sum"
    )


def _rand_crops(t: int, size: int = 96, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(t, size, size), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["chaplin", "auto_avsr"])
def test_patch_model_kernels_idempotent(family):
    m = MockModelWrapper(family)
    keys_before = list(m.model.state_dict().keys())

    assert patch_model_kernels(m) is m
    assert patch_model_kernels(m) is m  # idempotent second call
    assert list(m.model.state_dict().keys()) == keys_before

    patched_mha = [mod for mod in m.model.modules() if isinstance(mod, MultiHeadedAttention)]
    patched_pe = [mod for mod in m.model.modules() if isinstance(mod, (PositionalEncoding, RelPositionalEncoding))]
    patched_conv = [mod for mod in m.model.modules() if isinstance(mod, ConvolutionModule)]
    patched_enc = [mod for mod in m.model.modules() if isinstance(mod, EncoderLayer)]

    assert patched_mha and all(getattr(mod, "_sd_kernel_patched", False) for mod in patched_mha)
    assert patched_pe and all(getattr(mod, "_sd_kernel_patched", False) for mod in patched_pe)
    assert patched_conv and all(getattr(mod, "_sd_kernel_patched", False) for mod in patched_conv)
    assert patched_enc and all(getattr(mod, "_sd_kernel_patched", False) for mod in patched_enc)


def test_mha_sdpa_fixes_bf16_and_matches_unpatched_and_handles_all_false_row():
    torch.manual_seed(0)
    mha_ref = MultiHeadedAttention(n_head=4, n_feat=32, dropout_rate=0.0).eval()
    mha_patched = copy.deepcopy(mha_ref)
    patch_model_kernels(mha_patched)

    q = torch.randn(2, 7, 32)
    k = torch.randn(2, 11, 32)
    v = torch.randn(2, 11, 32)
    mask = make_non_pad_mask(torch.tensor([5, 11]), max_len=11)

    with torch.no_grad():
        out_ref = mha_ref(q, k, v, mask)
        out_sdpa = mha_patched(q, k, v, mask)
        out_rtn, attn_rtn = mha_patched(q, k, v, mask, rtn_attn=True)

    assert (out_ref - out_sdpa).abs().max().item() < 1e-5
    assert (out_ref - out_rtn).abs().max().item() < 1e-5
    assert attn_rtn.shape == (2, 4, 7, 11)

    # Unpatched crashes on bfloat16 due to numpy.finfo.
    with pytest.raises(TypeError):
        mha_ref.to(torch.bfloat16)(q.bfloat16(), k.bfloat16(), v.bfloat16(), mask)

    # Patched works cleanly in bfloat16 (both SDPA and rtn_attn=True) with finite grads.
    mha_bf16 = copy.deepcopy(mha_patched).to(torch.bfloat16)
    qb = q.bfloat16().requires_grad_(True)
    kb = k.bfloat16().requires_grad_(True)
    vb = v.bfloat16().requires_grad_(True)
    out_bf16 = mha_bf16(qb, kb, vb, mask)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    out_bf16.sum().backward()
    assert torch.isfinite(qb.grad).all() and torch.isfinite(kb.grad).all() and torch.isfinite(vb.grad).all()

    out_bf16_rtn, _ = mha_bf16(q.bfloat16(), k.bfloat16(), v.bfloat16(), mask, rtn_attn=True)
    assert torch.isfinite(out_bf16_rtn).all()

    # All-False row in 3D mask (e.g. padded target query) must produce finite 0-output and finite grads!
    mask_3d = torch.ones(2, 7, 11, dtype=torch.bool)
    mask_3d[0, 5:, :] = False  # entirely masked query rows
    q_req = q.clone().requires_grad_(True)
    out_3d = mha_patched(q_req, k, v, mask_3d)
    assert torch.isfinite(out_3d).all()
    out_3d.sum().backward()
    assert torch.isfinite(q_req.grad).all()
    # Output on all-False rows matches ESPnet's zeroed attention output (`linear_out(0) == linear_out.bias`).
    expected_zero_row = mha_patched.linear_out.bias.detach()
    assert torch.allclose(out_3d[0, 5], expected_zero_row, atol=1e-6)


@pytest.mark.parametrize("rel_attn_sdpa", [True, False])
def test_rel_mha_parity_and_autocast_and_fp16_prescaling(rel_attn_sdpa):
    torch.manual_seed(1)
    rel_ref = RelPositionMultiHeadedAttention(n_head=4, n_feat=32, dropout_rate=0.0).eval()
    rel_patched = copy.deepcopy(rel_ref)
    patch_model_kernels(rel_patched, rel_attn_sdpa=rel_attn_sdpa)

    pe = RelPositionalEncoding(32, 0.0)
    patch_model_kernels(pe)

    x = torch.randn(2, 13, 32)
    x_enc, pos_emb = pe(x)
    mask = make_non_pad_mask(torch.tensor([8, 13]), max_len=13)

    with torch.no_grad():
        out_ref = rel_ref(x_enc, x_enc, x_enc, pos_emb, mask)
        out_patched = rel_patched(x_enc, x_enc, x_enc, pos_emb, mask)
    assert (out_ref - out_patched).abs().max().item() < 1e-5

    # Autocast bf16 forward + backward: no dtype mismatch from pos_bias_u/v, all finite grads!
    x_req = x.clone().requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        xe, pose = pe(x_req)
        out_ac = rel_patched(xe, xe, xe, pose, mask)
    assert torch.isfinite(out_ac).all()
    out_ac.float().sum().backward()
    assert torch.isfinite(x_req.grad).all()
    assert torch.isfinite(rel_patched.pos_bias_u.grad).all()
    assert torch.isfinite(rel_patched.pos_bias_v.grad).all()
    assert torch.isfinite(rel_patched.linear_pos.weight.grad).all()

    # Large-magnitude inputs in float16 must not overflow because scores are pre-scaled by 1/sqrt(d_k).
    rel_fp16 = copy.deepcopy(rel_patched).half()
    q_big = torch.full((1, 5, 32), 20.0, dtype=torch.float16)
    pos_big = torch.full((1, 9, 32), 0.1, dtype=torch.float16)
    with torch.no_grad():
        out_fp16 = rel_fp16(q_big, q_big, q_big, pos_big, None)
    assert torch.isfinite(out_fp16).all()


def test_positional_encoding_keeps_pe_in_float32():
    pe_abs = PositionalEncoding(32, 0.0)
    pe_rel = RelPositionalEncoding(32, 0.0)

    # Confirm unpatched mutates self.pe to bfloat16 permanently.
    pe_abs(torch.randn(1, 10, 32, dtype=torch.bfloat16))
    pe_rel(torch.randn(1, 10, 32, dtype=torch.bfloat16))
    assert pe_abs.pe.dtype == torch.bfloat16
    assert pe_rel.pe.dtype == torch.bfloat16

    # Patching restores self.pe to float32 and keeps it float32 across bf16 calls.
    patch_model_kernels(pe_abs)
    patch_model_kernels(pe_rel)
    assert pe_abs.pe.dtype == torch.float32
    assert pe_rel.pe.dtype == torch.float32

    out_abs = pe_abs(torch.randn(1, 200, 32, dtype=torch.bfloat16))  # forces extend_pe > max_len
    out_rel, pos_rel = pe_rel(torch.randn(1, 200, 32, dtype=torch.bfloat16))
    assert out_abs.dtype == torch.bfloat16
    assert out_rel.dtype == torch.bfloat16 and pos_rel.dtype == torch.bfloat16
    assert pe_abs.pe.dtype == torch.float32
    assert pe_rel.pe.dtype == torch.float32


def test_conv_module_padding_leak_fixed_including_pointwise_bias():
    torch.manual_seed(7)
    layer_unpatched = EncoderLayer(size=32, n_head=4, hidden=64, kernel_size=15, dropout_rate=0.0).eval()
    nn.init.constant_(layer_unpatched.conv_module.pointwise_cov1.bias, 2.0)
    layer_patched = copy.deepcopy(layer_unpatched)
    patch_model_kernels(layer_patched)

    pe = RelPositionalEncoding(32, 0.0)
    patch_model_kernels(pe)

    t_short, t_long = 12, 28
    x_short = torch.randn(1, t_short, 32)
    x_batch = torch.zeros(2, t_long, 32)
    x_batch[0, :t_short] = x_short[0]
    x_batch[1] = torch.randn(t_long, 32)
    mask = make_non_pad_mask(torch.tensor([t_short, t_long]), max_len=t_long)

    with torch.no_grad():
        (out_single_u, _), _ = layer_unpatched(pe(x_short), None)
        (out_batch_u, _), _ = layer_unpatched(pe(x_batch), mask)
        leak_unpatched = (out_single_u[0] - out_batch_u[0, :t_short]).abs().max().item()

        (out_single_p, _), _ = layer_patched(pe(x_short), None)
        (out_batch_p, _), _ = layer_patched(pe(x_batch), mask)
        leak_patched = (out_single_p[0] - out_batch_p[0, :t_short]).abs().max().item()

    assert leak_unpatched > 1e-2, f"Expected unpatched conv leak, got {leak_unpatched}"
    assert leak_patched < 1e-5, f"Expected zero patched leak, got {leak_patched}"


@pytest.mark.parametrize("family", ["chaplin", "auto_avsr"])
def test_encode_batch_matches_single_clip_encode(family):
    m = MockModelWrapper(family)
    patch_model_kernels(m)

    # Mix 96x96, 88x88, and non-contiguous horizontally flipped crops with different lengths!
    c1 = _rand_crops(14, size=96, seed=1)
    c2 = _rand_crops(31, size=88, seed=2)[:, :, ::-1]  # non-contiguous negative stride!
    c3 = _rand_crops(20, size=96, seed=3)

    with torch.no_grad():
        ref = [m.encode(c) for c in (c1, c2, c3)]
        enc, lengths, inter = encode_batch(m, [c1, c2, c3])

    assert enc.shape == (3, 31, 32)
    assert lengths.tolist() == [14, 31, 20]
    assert inter == []

    for i, r in enumerate(ref):
        t_i = r.shape[0]
        diff = (enc[i, :t_i] - r).abs().max().item()
        assert diff < 1e-4, f"{family} clip {i} max diff {diff}"
        if t_i < enc.shape[1]:
            assert enc[i, t_i:].abs().max().item() == 0.0


@pytest.mark.parametrize("family", ["chaplin", "auto_avsr"])
def test_loss_batch_matches_mean_per_clip_loss_and_grads(family):
    m_batch = MockModelWrapper(family, seed=123)
    patch_model_kernels(m_batch)
    m_ref = copy.deepcopy(m_batch)

    crops = [_rand_crops(15, 96, seed=10), _rand_crops(27, 88, seed=11), _rand_crops(19, 96, seed=12)]
    phrases = ["open", "scroll down", "go back"]

    # Reference: average of per-clip loss_of
    m_ref.model.zero_grad()
    ref_losses = []
    for c, p in zip(crops, phrases):
        l_i = _reference_loss_of(m_ref, c, p, ctc_weight=0.1, smoothing=0.1)
        (l_i / len(crops)).backward()
        ref_losses.append(l_i.item())
    ref_mean = sum(ref_losses) / len(ref_losses)

    # Batched: ONE encode_batch, ONE decoder, ONE CTC
    m_batch.model.zero_grad()
    batch_loss = loss_batch(m_batch, crops, phrases, ctc_weight=0.1, smoothing=0.1, length_norm=False)
    batch_loss.backward()

    assert batch_loss.dtype == torch.float32
    assert abs(batch_loss.item() - ref_mean) < 1e-4, f"{family}: {batch_loss.item()} vs {ref_mean}"

    max_grad_diff = 0.0
    for (name, p_b), (_, p_r) in zip(m_batch.model.named_parameters(), m_ref.model.named_parameters()):
        assert (p_b.grad is None) == (p_r.grad is None), f"Grad mismatch presence on {name}"
        if p_b.grad is not None:
            max_grad_diff = max(max_grad_diff, (p_b.grad - p_r.grad).abs().max().item())
    assert max_grad_diff < 1e-4, f"{family}: max grad diff {max_grad_diff}"


def test_loss_batch_length_norm_sample_weights_and_short_ctc_skip():
    m = MockModelWrapper("chaplin", seed=55)
    patch_model_kernels(m)

    crops = [_rand_crops(16, 96, seed=21), _rand_crops(25, 96, seed=22)]
    phrases = ["hi", "hello world"]

    # Equal non-unit weights must match unweighted loss_batch.
    l_unweighted = loss_batch(m, crops, phrases)
    l_equal_w = loss_batch(m, crops, phrases, sample_weights=[3.5, 3.5])
    assert abs(l_unweighted.item() - l_equal_w.item()) < 1e-5

    # Weighted average matches individual losses weighted explicitly.
    l0 = loss_batch(m, [crops[0]], [phrases[0]])
    l1 = loss_batch(m, [crops[1]], [phrases[1]])
    l_w = loss_batch(m, crops, phrases, sample_weights=[1.0, 3.0])
    assert abs(l_w.item() - (0.25 * l0.item() + 0.75 * l1.item())) < 1e-4

    # length_norm=True matches individual length-normalized losses.
    ln0 = loss_batch(m, [crops[0]], [phrases[0]], length_norm=True)
    ln1 = loss_batch(m, [crops[1]], [phrases[1]], length_norm=True)
    ln_both = loss_batch(m, crops, phrases, length_norm=True)
    assert abs(ln_both.item() - 0.5 * (ln0.item() + ln1.item())) < 1e-4
    assert ln_both.item() < l_unweighted.item()  # normalized by token count < sum

    # Safe skipping when T < len(y) (CTC impossible on clip 0, valid on clip 1).
    short_crop = _rand_crops(3, 96, seed=23)
    long_phrase = "abcdefghijklmnop"
    m.model.zero_grad()
    l_skip = loss_batch(m, [short_crop, crops[1]], [long_phrase, phrases[1]], ctc_weight=0.5)
    assert torch.isfinite(l_skip)
    l_skip.backward()
    for p in m.model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # Autocast bf16 safety: loss stays float32 and finite with finite gradients.
    m.model.zero_grad()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_ac = loss_batch(m, crops, phrases, inter_layers=(0, 1), inter_ctc_weight=0.2)
    assert l_ac.dtype == torch.float32
    assert torch.isfinite(l_ac)
    l_ac.backward()
    for p in m.model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("family", ["chaplin", "auto_avsr"])
def test_inter_layers_capture_and_gradient_flow(family):
    m = MockModelWrapper(family, num_blocks=4, seed=99)
    patch_model_kernels(m)

    crops = [_rand_crops(14, 96, seed=31), _rand_crops(22, 96, seed=32)]
    phrases = ["yes", "open browser"]

    # Last layer capture equals final encoder output.
    enc, lengths, inter_outs = encode_batch(m, crops, inter_layers=(1, 3))
    assert len(inter_outs) == 2
    assert inter_outs[0].shape == enc.shape
    assert torch.allclose(inter_outs[1], enc, atol=1e-6)
    assert inter_outs[0][0, 14:].abs().max().item() == 0.0

    # Gradients from inter_outs[0] (layer 1) reach layers 0..1 and do NOT touch layers 2..3!
    m.model.zero_grad()
    inter_outs[0].sum().backward()
    l0_grad = m.model.encoder.encoders[0].feed_forward.w_1.weight.grad
    l1_grad = m.model.encoder.encoders[1].feed_forward.w_1.weight.grad
    l2_grad = m.model.encoder.encoders[2].feed_forward.w_1.weight.grad
    l3_grad = m.model.encoder.encoders[3].feed_forward.w_1.weight.grad
    assert l0_grad is not None and l0_grad.abs().sum().item() > 0
    assert l1_grad is not None and l1_grad.abs().sum().item() > 0
    assert l2_grad is None
    assert l3_grad is None

    # End-to-end InterCTC loss_batch flows gradients into layer 0 & shared ctc_lo (even with ctc_weight=0, att skipped).
    m.model.zero_grad()
    loss_inter_only = loss_batch(
        m, crops, phrases, ctc_weight=1.0, inter_layers=(0, 2), inter_ctc_weight=0.3
    )
    loss_no_inter = loss_batch(m, crops, phrases, ctc_weight=1.0, inter_layers=(), inter_ctc_weight=0.0)
    assert loss_inter_only.item() > loss_no_inter.item()
    loss_inter_only.backward()
    assert m.model.encoder.encoders[0].self_attn.linear_q.weight.grad.abs().sum().item() > 0
    assert m.model.ctc.ctc_lo.weight.grad.abs().sum().item() > 0

    with pytest.raises(IndexError):
        encode_batch(m, crops, inter_layers=(4,))
