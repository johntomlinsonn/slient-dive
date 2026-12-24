"""Unit and numerical-equivalence tests for silent_dive.fast_decode.

All tests run on tiny synthetic TransformerDecoder / TransformerLM / CTC fixtures
(no model weights required). When `vendor/chaplin` is available locally, additional
tests verify exact equivalence directly against ESPnet's Decoder, TransformerLM,
CTCPrefixScoreTH, and BatchBeamSearch.
"""

from __future__ import annotations

import argparse
import math
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from silent_dive import VENDOR
from silent_dive.fast_decode import (
    FastCTCScorer,
    FastDecoderScorer,
    FastILMScorer,
    FastLMScorer,
    WeightedFullScorer,
    fast_beam_search,
    fast_decoder_log_probs,
    fast_dual_beam_search,
    fast_ilm_log_probs,
    fast_lm_log_probs,
    lm_log_probs,
    mbr_decode,
    precompute_cross_kv,
    run_beam_search,
)


# ---------------------------------------------------------------------------
# Self-contained tiny ESPnet-compatible synthetic fixtures (no vendor needed)
# ---------------------------------------------------------------------------


class _TinyPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128, scaled: bool = False):
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.dropout = nn.Dropout(0.0)
        self.pe: torch.Tensor | None = None
        if scaled:
            self.alpha = nn.Parameter(torch.tensor(0.75))
        self.extend_pe(torch.zeros(1, max_len))

    def extend_pe(self, x: torch.Tensor) -> None:
        if self.pe is not None and self.pe.size(1) >= x.size(1):
            if self.pe.device != x.device or self.pe.dtype != x.dtype:
                self.pe = self.pe.to(device=x.device, dtype=x.dtype)
            return
        pos = torch.arange(0, x.size(1), dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model))
        pe = torch.zeros(x.size(1), self.d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.pe = pe.unsqueeze(0).to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.extend_pe(x)
        if hasattr(self, "alpha"):
            return self.dropout(x + self.alpha * self.pe[:, : x.size(1)])
        return self.dropout(x * self.xscale + self.pe[:, : x.size(1)])


class _TinyMHA(nn.Module):
    def __init__(self, n_head: int, n_feat: int):
        super().__init__()
        self.h = n_head
        self.d_k = n_feat // n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.dropout = nn.Dropout(0.0)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b = q.size(0)
        qh = self.linear_q(q).view(b, -1, self.h, self.d_k).transpose(1, 2)
        kh = self.linear_k(k).view(b, -1, self.h, self.d_k).transpose(1, 2)
        vh = self.linear_v(v).view(b, -1, self.h, self.d_k).transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            m = mask.unsqueeze(1).eq(0)
            scores = scores.masked_fill(m, torch.finfo(scores.dtype).min)
            attn = torch.softmax(scores, dim=-1).masked_fill(m, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(self.dropout(attn), vh)
        out = out.transpose(1, 2).contiguous().view(b, -1, self.h * self.d_k)
        return self.linear_out(out)


class _TinyFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(torch.relu(self.w_1(x))))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, normalize_before: bool = True, concat_after: bool = False):
        super().__init__()
        self.size = d_model
        self.self_attn = _TinyMHA(n_head, d_model)
        self.src_attn = _TinyMHA(n_head, d_model)
        self.feed_forward = _TinyFFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-12)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-12)
        self.norm3 = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(0.0)
        self.normalize_before = normalize_before
        self.concat_after = concat_after
        if concat_after:
            self.concat_linear1 = nn.Linear(2 * d_model, d_model)
            self.concat_linear2 = nn.Linear(2 * d_model, d_model)

    def forward(self, tgt: torch.Tensor, tgt_mask: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        res = tgt
        x = self.norm1(tgt) if self.normalize_before else tgt
        sa = self.self_attn(x, x, x, tgt_mask)
        x = res + (self.concat_linear1(torch.cat((x, sa), dim=-1)) if self.concat_after else self.dropout(sa))
        if not self.normalize_before:
            x = self.norm1(x)

        res = x
        xn = self.norm2(x) if self.normalize_before else x
        ca = self.src_attn(xn, memory, memory, None)
        x = res + (self.concat_linear2(torch.cat((xn, ca), dim=-1)) if self.concat_after else self.dropout(ca))
        if not self.normalize_before:
            x = self.norm2(x)

        res = x
        xn = self.norm3(x) if self.normalize_before else x
        x = res + self.dropout(self.feed_forward(xn))
        if not self.normalize_before:
            x = self.norm3(x)
        return x


class _TinyDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 24,
        n_head: int = 4,
        d_ff: int = 48,
        n_layers: int = 3,
        normalize_before: bool = True,
        concat_after: bool = False,
        scaled_pe: bool = False,
    ):
        super().__init__()
        self.embed = nn.Sequential(nn.Embedding(vocab_size, d_model), _TinyPosEnc(d_model, scaled=scaled_pe))
        self.normalize_before = normalize_before
        self.decoders = nn.ModuleList(
            [_TinyDecoderLayer(d_model, n_head, d_ff, normalize_before, concat_after) for _ in range(n_layers)]
        )
        if normalize_before:
            self.after_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, tgt: torch.Tensor, tgt_mask: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = self.embed(tgt)
        for layer in self.decoders:
            x = layer(x, tgt_mask, memory)
        if self.normalize_before:
            x = self.after_norm(x)
        return self.output_layer(x)


class _TinyEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, normalize_before: bool = True):
        super().__init__()
        self.self_attn = _TinyMHA(n_head, d_model)
        self.feed_forward = _TinyFFN(d_model, d_ff)
        self.norm_mha = nn.LayerNorm(d_model, eps=1e-12)
        self.norm_ff = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(0.0)
        self.ff_scale = 1.0
        self.normalize_before = normalize_before
        self.concat_after = False
        self.macaron_style = False
        self.conv_module = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        res = x
        xn = self.norm_mha(x) if self.normalize_before else x
        x = res + self.dropout(self.self_attn(xn, xn, xn, mask))
        if not self.normalize_before:
            x = self.norm_mha(x)
        res = x
        xn = self.norm_ff(x) if self.normalize_before else x
        x = res + self.ff_scale * self.dropout(self.feed_forward(xn))
        if not self.normalize_before:
            x = self.norm_ff(x)
        return x


class _TinyLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        embed_dim: int = 12,
        d_model: int = 24,
        n_head: int = 4,
        d_ff: int = 48,
        n_layers: int = 4,
        pos_enc: str = "none",
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.embed_drop = None
        pe = _TinyPosEnc(d_model) if pos_enc == "sinusoidal" else nn.Sequential()
        self.encoder = nn.Module()
        self.encoder.embed = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(0.0),
            nn.ReLU(),
            pe,
        )
        self.encoder.encoders = nn.ModuleList([_TinyEncoderLayer(d_model, n_head, d_ff) for _ in range(n_layers)])
        self.encoder.normalize_before = True
        self.encoder.after_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.decoder = nn.Linear(d_model, vocab_size)

    def ref_log_probs_step(self, ys: torch.Tensor) -> torch.Tensor:
        l = ys.size(1)
        causal = torch.tril(torch.ones((l, l), dtype=torch.bool, device=ys.device)).unsqueeze(0)
        mask = (ys != 0).unsqueeze(-2) & causal
        x = self.encoder.embed(self.embed(ys))
        for layer in self.encoder.encoders:
            x = layer(x, mask)
        x = self.encoder.after_norm(x)
        return F.log_softmax(self.decoder(x[:, -1]), dim=-1)


class _TinyCTC(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.ctc_lo = nn.Linear(d_model, vocab_size)

    def log_softmax(self, hs_pad: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.ctc_lo(hs_pad), dim=2)


class _TinyModelWrapper:
    def __init__(self, vocab_size: int = 32, d_model: int = 24, lm_weight: float = 0.3, pos_enc: str = "none", seed: int = 0):
        torch.manual_seed(seed)
        self.tokens = ["<blank>", "<unk>", *[f"t{i}" for i in range(2, vocab_size - 1)], "<eos>"]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.eos = vocab_size - 1
        self.lm_weight = lm_weight
        self.device = "cpu"
        self.model = SimpleNamespace(
            decoder=_TinyDecoder(vocab_size=vocab_size, d_model=d_model).eval(),
            ctc=_TinyCTC(d_model, vocab_size).eval(),
        )
        self.lm = _TinyLM(vocab_size=vocab_size, d_model=d_model, pos_enc=pos_enc).eval() if lm_weight > 0 else None

    def tokenize(self, text: str) -> list[int]:
        if not text:
            return []
        return [self.ids.get(tok, 1) for tok in text.split()]

    def ref_decoder_log_probs(self, enc: torch.Tensor, ys: list[torch.Tensor]) -> torch.Tensor:
        eos = torch.tensor([self.eos])
        inp = pad_sequence([torch.cat([eos, y]) for y in ys], batch_first=True, padding_value=self.eos)
        out = pad_sequence([torch.cat([y, eos]) for y in ys], batch_first=True, padding_value=-1)
        l = inp.size(1)
        mask = torch.tril(torch.ones((l, l), dtype=torch.bool)).unsqueeze(0)
        logits = self.model.decoder(inp, mask, enc[None].expand(len(ys), -1, -1))
        lp = logits.log_softmax(-1).gather(-1, out.clamp(min=0)[..., None])[..., 0]
        return (lp * (out >= 0)).sum(1)


# ---------------------------------------------------------------------------
# 1. Incremental Decoder KV-cache & Cross-Attention K/V Precomputation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("normalize_before", [True, False])
@pytest.mark.parametrize("concat_after", [False, True])
@pytest.mark.parametrize("scaled_pe", [False, True])
def test_fast_decoder_incremental_matches_full_forward(normalize_before, concat_after, scaled_pe):
    torch.manual_seed(42)
    vocab, d_model, t_enc, batch = 29, 24, 15, 5
    dec = _TinyDecoder(
        vocab_size=vocab,
        d_model=d_model,
        n_head=4,
        d_ff=48,
        n_layers=3,
        normalize_before=normalize_before,
        concat_after=concat_after,
        scaled_pe=scaled_pe,
    ).eval()
    enc = torch.randn(t_enc, d_model)

    cross_kv = precompute_cross_kv(dec, enc)
    assert len(cross_kv) == 3
    assert cross_kv[0][0].shape == (1, 4, t_enc, 6)

    scorer = FastDecoderScorer(dec, enc)
    state = scorer.init_state()

    # Step 0 starts with batch=1 (<sos>), then expands and reorders randomly like beam search
    yseq = torch.tensor([[vocab - 1]], dtype=torch.long)
    max_err = 0.0
    for step in range(8):
        fast_lp, state = scorer.step(yseq[:, -1], step, state)

        # Reference full forward on entire prefix yseq
        l = yseq.size(1)
        mask = torch.tril(torch.ones((l, l), dtype=torch.bool)).unsqueeze(0)
        ref_logits = dec(yseq, mask, enc[None].expand(yseq.size(0), -1, -1))
        ref_lp = F.log_softmax(ref_logits[:, -1], dim=-1)

        err = (fast_lp - ref_lp).abs().max().item()
        max_err = max(max_err, err)

        # Random beam selection & expansion to batch size `batch`
        prev_ids = torch.randint(0, yseq.size(0), (batch,))
        next_toks = torch.randint(1, vocab - 1, (batch,))
        state = scorer.select_state(state, prev_ids, next_toks)
        yseq = torch.cat((yseq.index_select(0, prev_ids), next_toks.unsqueeze(1)), dim=1)

    assert max_err < 1e-5, f"Decoder incremental max error {max_err} exceeded 1e-5"


# ---------------------------------------------------------------------------
# 2. Incremental TransformerLM KV-cache (pos_enc='none', 'sinusoidal', & 0-mask)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pos_enc", ["none", "sinusoidal"])
@pytest.mark.parametrize("include_zero_tok", [False, True])
def test_fast_lm_incremental_matches_full_forward(pos_enc, include_zero_tok):
    torch.manual_seed(7)
    vocab, d_model, batch = 31, 24, 6
    lm = _TinyLM(vocab_size=vocab, d_model=d_model, n_layers=4, pos_enc=pos_enc).eval()
    scorer = FastLMScorer(lm)
    state = scorer.init_state()

    yseq = torch.tensor([[vocab - 1]], dtype=torch.long)
    max_err = 0.0
    for step in range(8):
        fast_lp, state = scorer.step(yseq[:, -1], step, state)
        ref_lp = lm.ref_log_probs_step(yseq)
        err = (fast_lp - ref_lp).abs().max().item()
        max_err = max(max_err, err)

        prev_ids = torch.randint(0, yseq.size(0), (batch,))
        low = 0 if include_zero_tok else 1
        next_toks = torch.randint(low, vocab - 1, (batch,))
        state = scorer.select_state(state, prev_ids, next_toks)
        yseq = torch.cat((yseq.index_select(0, prev_ids), next_toks.unsqueeze(1)), dim=1)

    assert max_err < 1e-5, f"LM incremental max error {max_err} exceeded 1e-5"


# ---------------------------------------------------------------------------
# 3. Batched fast_decoder_log_probs & lm_log_probs
# ---------------------------------------------------------------------------


def test_fast_decoder_log_probs_equivalence():
    wrapper = _TinyModelWrapper(vocab_size=32, d_model=24, seed=11)
    enc = torch.randn(19, 24)
    # Variable-length batch exercises the mask-packed path (< 85% valid)
    ys_var = [
        torch.tensor([], dtype=torch.long),
        torch.tensor([3], dtype=torch.long),
        torch.tensor([2, 5, 8, 12], dtype=torch.long),
        *[torch.randint(1, 30, (int(l),)) for l in [1, 2, 4, 7, 11, 3, 6, 9, 5, 8]],
    ]
    # Equal-length batch exercises the dense unpacked path (100% valid)
    ys_eq = [torch.randint(1, 30, (5,)) for _ in range(6)]
    with torch.no_grad():
        for ys in (ys_var, ys_eq):
            ref = wrapper.ref_decoder_log_probs(enc, ys)
            fast = fast_decoder_log_probs(wrapper, enc, ys)
            assert fast.shape == ref.shape
            assert (fast - ref).abs().max().item() < 1e-5
    # Verify autograd compatibility when grad is enabled
    enc_grad = enc.clone().requires_grad_(True)
    out_grad = fast_decoder_log_probs(wrapper, enc_grad, ys_var)
    out_grad.sum().backward()
    assert enc_grad.grad is not None and torch.isfinite(enc_grad.grad).all()
    assert fast_decoder_log_probs(wrapper, enc, []).numel() == 0


@pytest.mark.parametrize("pos_enc", ["none", "sinusoidal"])
def test_fast_lm_log_probs_equivalence(pos_enc):
    wrapper = _TinyModelWrapper(vocab_size=32, d_model=24, lm_weight=0.3, pos_enc=pos_enc, seed=13)
    texts = ["", "t2", "t3 t5 t7", "t4 t9 t2 t6 t8", "t10 t11"]
    ys = [torch.tensor(wrapper.tokenize(t), dtype=torch.long) for t in texts]

    # Reference via step-by-step autoregression
    ref_scores = []
    with torch.no_grad():
        for y in ys:
            seq = torch.cat((torch.tensor([wrapper.eos]), y, torch.tensor([wrapper.eos])))
            total = 0.0
            for t in range(len(seq) - 1):
                lp = wrapper.lm.ref_log_probs_step(seq[: t + 1].unsqueeze(0))[0]
                total += lp[seq[t + 1]].item()
            ref_scores.append(total)
        ref = torch.tensor(ref_scores, dtype=torch.float32)
        fast = lm_log_probs(wrapper, texts)

    assert fast.shape == ref.shape
    assert (fast - ref).abs().max().item() < 1e-5
    assert lm_log_probs(wrapper, []).numel() == 0

    # Equal-length texts exercise the dense unpacked path (100% valid)
    eq_texts = ["t2 t3 t4", "t5 t6 t7", "t8 t9 t10"]
    with torch.no_grad():
        eq_fast = lm_log_probs(wrapper, eq_texts)
        eq_ref = []
        for t in eq_texts:
            y = torch.tensor(wrapper.tokenize(t), dtype=torch.long)
            seq = torch.cat((torch.tensor([wrapper.eos]), y, torch.tensor([wrapper.eos])))
            eq_ref.append(
                sum(wrapper.lm.ref_log_probs_step(seq[: k + 1].unsqueeze(0))[0, seq[k + 1]].item() for k in range(len(seq) - 1))
            )
        assert (eq_fast - torch.tensor(eq_ref)).abs().max().item() < 1e-5

    # Token 0 edge case
    ys_zero = [torch.tensor([3, 0, 5], dtype=torch.long), torch.tensor([4, 6], dtype=torch.long)]
    with torch.no_grad():
        fast_z = fast_lm_log_probs(wrapper.lm, ys_zero, wrapper.eos)
        ref_z = []
        for y in ys_zero:
            seq = torch.cat((torch.tensor([wrapper.eos]), y, torch.tensor([wrapper.eos])))
            total = sum(
                wrapper.lm.ref_log_probs_step(seq[: t + 1].unsqueeze(0))[0, seq[t + 1]].item()
                for t in range(len(seq) - 1)
            )
            ref_z.append(total)
        assert (fast_z - torch.tensor(ref_z)).abs().max().item() < 1e-5

    # Model without LM returns zeros
    no_lm = _TinyModelWrapper(vocab_size=32, d_model=24, lm_weight=0.0, seed=14)
    zeros = lm_log_probs(no_lm, texts)
    assert torch.equal(zeros, torch.zeros(len(texts)))


# ---------------------------------------------------------------------------
# 4. Exact Early Stopping & Dual-Model / TTA Beam Search
# ---------------------------------------------------------------------------


def test_exact_early_stopping_matches_full_search():
    """When length_bonus <= 0, exact early stopping must produce identical top-beam hypotheses."""
    wrapper = _TinyModelWrapper(vocab_size=24, d_model=16, lm_weight=0.3, seed=99)
    # Bias output_layer heavily toward EOS so beam_size hyps end quickly
    with torch.no_grad():
        wrapper.model.decoder.output_layer.bias.fill_(-4.0)
        wrapper.model.decoder.output_layer.bias[wrapper.eos] = 3.0
        wrapper.model.decoder.output_layer.bias[2:6] = 1.5
    enc = torch.randn(20, 16)

    hyps_early = fast_beam_search(
        wrapper, enc, beam_size=4, ctc_weight=0.1, lm_weight=0.3, return_nbest=4, exact_early_stop=True
    )
    hyps_full = fast_beam_search(
        wrapper, enc, beam_size=4, ctc_weight=0.1, lm_weight=0.3, return_nbest=4, exact_early_stop=False
    )

    assert len(hyps_early) == 4 and len(hyps_full) == 4
    for h1, h2 in zip(hyps_early, hyps_full):
        assert torch.equal(h1.yseq, h2.yseq)
        assert abs(h1.score - h2.score) < 1e-5


def test_fast_dual_beam_search_identical_models_and_tta():
    wrapper = _TinyModelWrapper(vocab_size=24, d_model=16, lm_weight=0.3, seed=21)
    enc1 = torch.randn(12, 16)
    enc2 = torch.randn(12, 16)

    # Identical (model, enc) split 50/50 must match single-model fast_beam_search
    single = fast_beam_search(wrapper, enc1, beam_size=6, ctc_weight=0.1, lm_weight=0.3, return_nbest=5)
    dual_same = fast_dual_beam_search(
        [(wrapper, enc1, 0.5), (wrapper, enc1, 0.5)],
        beam_size=6,
        ctc_weight=0.1,
        lm_weight=0.3,
        return_nbest=5,
    )
    assert len(single) == len(dual_same)
    for h1, h2 in zip(single, dual_same):
        assert torch.equal(h1.yseq, h2.yseq)
        assert abs(h1.score - h2.score) < 1e-4

    # Horizontal-flip TTA (two encodings of same model) produces valid ranked hypotheses
    # whose total score equals 0.9*(0.5*dec1 + 0.5*dec2) + 0.1*(0.5*ctc1 + 0.5*ctc2) + 0.3*lm
    dual_tta = fast_dual_beam_search(
        [(wrapper, enc1), (wrapper, enc2)],
        beam_size=6,
        ctc_weight=0.1,
        lm_weight=0.3,
        pre_beam_score_key="full",
        return_nbest=3,
    )
    assert len(dual_tta) == 3
    best = dual_tta[0]
    y = best.yseq[1:-1]  # strip <sos> and <eos>
    with torch.no_grad():
        dec1 = fast_decoder_log_probs(wrapper, enc1, [y])[0].item()
        dec2 = fast_decoder_log_probs(wrapper, enc2, [y])[0].item()
        lm_sc = fast_lm_log_probs(wrapper.lm, [y], wrapper.eos)[0].item()
    assert abs(best.scores["decoder"] - (0.5 * dec1 + 0.5 * dec2)) < 1e-4
    assert abs(best.scores["lm"] - lm_sc) < 1e-4


# ---------------------------------------------------------------------------
# 5. Direct Equivalence Against Vendored ESPnet Modules (when vendor/ exists)
# ---------------------------------------------------------------------------

_CHAPLIN_VENDOR = VENDOR / "chaplin"
_HAS_ESPNET = (_CHAPLIN_VENDOR / "espnet" / "nets" / "batch_beam_search.py").exists()


def _import_chaplin_espnet():
    p = str(_CHAPLIN_VENDOR)
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.mark.skipif(not _HAS_ESPNET, reason="vendor/chaplin not installed")
def test_espnet_ctc_prefix_scorer_exact_equivalence():
    _import_chaplin_espnet()
    from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH

    torch.manual_seed(123)
    t_len, vocab, eos = 18, 40, 39
    logp = F.log_softmax(torch.randn(t_len, vocab), dim=-1)

    ref_ctc = CTCPrefixScoreTH(logp.unsqueeze(0), torch.tensor([t_len]), blank=0, eos=eos)
    fast_ctc = FastCTCScorer(logp, blank=0, eos=eos)

    # Test both pre-beam scoring_ids and full-vocab scoring across multiple steps with repeated tokens
    for use_pre_beam in (True, False):
        ref_state = None
        fast_state = fast_ctc.init_state()
        yseq = torch.tensor([[eos]], dtype=torch.long)

        for step in range(6):
            b = yseq.size(0)
            if use_pre_beam:
                sids = torch.stack([torch.randperm(vocab)[:12] for _ in range(b)])
                # Deliberately include last token in sids on half the beams to exercise repeat rule
                if step > 0:
                    sids[:, 0] = yseq[:, -1]
                    # Keep unique per row
                    for r in range(b):
                        uniq = torch.unique(sids[r], sorted=False)
                        if len(uniq) < 12:
                            extra = [x for x in range(vocab) if x not in uniq.tolist()]
                            sids[r] = torch.cat((uniq, torch.tensor(extra[: 12 - len(uniq)])))
            else:
                sids = None

            ref_local, ref_out = ref_ctc(yseq, ref_state, sids)
            fast_local, fast_out = fast_ctc.step_partial(yseq[:, -1], step, sids, fast_state)

            diff = (fast_local - ref_local).abs().max().item()
            assert diff < 1e-4, f"CTC step {step} (pre_beam={use_pre_beam}) max diff {diff}"

            # Select 4 surviving hypotheses (choosing tokens inside sids when use_pre_beam)
            n_next = 4
            prev_ids = torch.randint(0, b, (n_next,))
            if sids is not None:
                tok_ids = torch.tensor([sids[p, (k + 1) % 12].item() for k, p in enumerate(prev_ids)])
                # Avoid blank=0 or eos
                tok_ids = torch.where((tok_ids == 0) | (tok_ids == eos), sids[prev_ids, 2], tok_ids)
            else:
                tok_ids = torch.randint(1, vocab - 1, (n_next,))

            # Ref state select (matches CTCPrefixScorer.select_state + batch_score_partial stacking)
            r, log_psi, f_min, f_max, idmap = ref_out
            ref_list = []
            for p, tok in zip(prev_ids.tolist(), tok_ids.tolist()):
                s = log_psi[p, tok].expand(vocab)
                if idmap is not None:
                    ref_list.append((r[:, :, p, idmap[p, tok]], s, f_min, f_max))
                else:
                    ref_list.append((r[:, :, p, tok], s, f_min, f_max))
            ref_state = (
                torch.stack([x[0] for x in ref_list], dim=2),
                torch.stack([x[1] for x in ref_list]),
                ref_list[0][2],
                ref_list[0][3],
            )
            fast_state = fast_ctc.select_state(fast_out, prev_ids, tok_ids)
            yseq = torch.cat((yseq.index_select(0, prev_ids), tok_ids.unsqueeze(1)), dim=1)


@pytest.mark.skipif(not _HAS_ESPNET, reason="vendor/chaplin not installed")
@pytest.mark.parametrize(
    "ctc_w, lm_w, length_bonus, pre_beam_key",
    [
        (0.1, 0.3, 0.0, "decoder"),
        (0.1, 0.3, 0.0, "full"),
        (0.1, 0.0, 0.0, "decoder"),
        (0.0, 0.3, 0.0, None),
        (0.1, 0.3, 0.4, "decoder"),
    ],
)
def test_fast_beam_search_matches_espnet_batch_beam_search(ctc_w, lm_w, length_bonus, pre_beam_key):
    _import_chaplin_espnet()
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.ctc import CTC
    from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
    from espnet.nets.pytorch_backend.transformer.decoder import Decoder
    from espnet.nets.scorers.ctc import CTCPrefixScorer
    from espnet.nets.scorers.length_bonus import LengthBonus

    torch.manual_seed(2025)
    vocab, d_model, eos = 48, 32, 47
    tokens = ["<blank>", "<unk>", *[f"w{i}" for i in range(2, eos)], "<eos>"]

    decoder = Decoder(
        odim=vocab, attention_dim=d_model, attention_heads=4, linear_units=64, num_blocks=2, dropout_rate=0.0
    ).eval()
    ctc = CTC(odim=vocab, eprojs=d_model, dropout_rate=0.0).eval()
    lm_args = argparse.Namespace(
        layer=2,
        unit=64,
        att_unit=32,
        embed_unit=16,
        head=4,
        dropout_rate=0.0,
        att_dropout_rate=0.0,
        emb_dropout_rate=0.0,
        tie_weights=False,
        pos_enc="none",
    )
    lm = TransformerLM(vocab, lm_args).eval()

    # Give decoder a mild EOS bias so search terminates naturally before maxlen
    with torch.no_grad():
        decoder.output_layer.bias[eos] += 1.2

    scorers = {
        "decoder": decoder,
        "ctc": CTCPrefixScorer(ctc, eos) if ctc_w > 0 else None,
        "lm": lm if lm_w > 0 else None,
        "length_bonus": LengthBonus(vocab),
    }
    weights = {"decoder": 1.0 - ctc_w, "ctc": ctc_w, "lm": lm_w, "length_bonus": length_bonus}
    ref_beam = BatchBeamSearch(
        beam_size=6,
        vocab_size=vocab,
        scorers=scorers,
        sos=eos,
        eos=eos,
        weights=weights,
        token_list=tokens,
        pre_beam_score_key=pre_beam_key,
    ).eval()

    wrapper = SimpleNamespace(
        model=SimpleNamespace(decoder=decoder, ctc=ctc),
        beam=ref_beam,
        tokens=tokens,
        eos=eos,
        lm_weight=lm_w,
    )

    enc = torch.randn(14, d_model)
    with torch.no_grad():
        ref_hyps = ref_beam(enc)[:5]
        fast_hyps = fast_beam_search(
            wrapper,
            enc,
            beam_size=6,
            ctc_weight=ctc_w,
            lm_weight=lm_w,
            length_bonus=length_bonus,
            pre_beam_score_key=pre_beam_key,
            return_nbest=5,
        )

    assert len(fast_hyps) == len(ref_hyps)
    for rh, fh in zip(ref_hyps, fast_hyps):
        # Strip any duplicate trailing eos ESPnet appends on maxlen-1
        r_toks = [i for i in rh.yseq.tolist() if 0 < i < eos]
        f_toks = [i for i in fh.yseq.tolist() if 0 < i < eos]
        assert f_toks == r_toks, f"Token mismatch: fast={f_toks} vs ref={r_toks}"
        assert abs(fh.score - float(rh.score)) < 1e-4, f"Score mismatch: fast={fh.score} vs ref={float(rh.score)}"


# ---------------------------------------------------------------------------
# 6. Frontier Decoding Upgrades (Defaults Bit-Identity + All 5 Features)
# ---------------------------------------------------------------------------


def _ref_ilm_forward(dec: _TinyDecoder, tgt: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
    """Reference full-sequence ILM forward completely bypassing cross-attention (c_u = 0)."""
    x = dec.embed(tgt)
    for layer in dec.decoders:
        res = x
        xn = layer.norm1(x) if layer.normalize_before else x
        sa = layer.self_attn(xn, xn, xn, tgt_mask)
        x = res + (layer.concat_linear1(torch.cat((xn, sa), dim=-1)) if layer.concat_after else layer.dropout(sa))
        if not layer.normalize_before:
            x = layer.norm1(x)
        # Cross-attention bypassed completely (c_u = 0)
        res = x
        xn = layer.norm3(x) if layer.normalize_before else x
        x = res + layer.dropout(layer.feed_forward(xn))
        if not layer.normalize_before:
            x = layer.norm3(x)
    if dec.normalize_before:
        x = dec.after_norm(x)
    return dec.output_layer(x)


def test_default_upgrade_params_are_bit_identical():
    """Verify ctc_blank_penalty=0, eos_threshold=0, ilm_weight=0, prob_space=False are bit-identical."""
    wrapper = _TinyModelWrapper(vocab_size=28, d_model=16, lm_weight=0.3, seed=301)
    enc1 = torch.randn(14, 16)
    enc2 = torch.randn(14, 16)

    base_single = fast_beam_search(wrapper, enc1, beam_size=6, ctc_weight=0.1, lm_weight=0.3, return_nbest=5)
    explicit_single = fast_beam_search(
        wrapper,
        enc1,
        beam_size=6,
        ctc_weight=0.1,
        lm_weight=0.3,
        return_nbest=5,
        ctc_blank_penalty=0.0,
        eos_threshold=0.0,
        ilm_weight=0.0,
    )
    assert len(base_single) == len(explicit_single)
    for h1, h2 in zip(base_single, explicit_single):
        assert torch.equal(h1.yseq, h2.yseq)
        assert h1.score == h2.score
        assert h1.scores == h2.scores

    base_dual = fast_dual_beam_search(
        [(wrapper, enc1, 0.6), (wrapper, enc2, 0.4)],
        beam_size=6,
        ctc_weight=0.1,
        lm_weight=0.3,
        return_nbest=5,
    )
    explicit_dual = fast_dual_beam_search(
        [(wrapper, enc1, 0.6), (wrapper, enc2, 0.4)],
        beam_size=6,
        ctc_weight=0.1,
        lm_weight=0.3,
        return_nbest=5,
        ctc_blank_penalty=0.0,
        eos_threshold=0.0,
        ilm_weight=0.0,
        prob_space=False,
        ctc_prob_space=None,
    )
    assert len(base_dual) == len(explicit_dual)
    for h1, h2 in zip(base_dual, explicit_dual):
        assert torch.equal(h1.yseq, h2.yseq)
        assert h1.score == h2.score
        assert h1.scores == h2.scores


def test_ctc_blank_penalty_scorer_and_beam_search():
    torch.manual_seed(302)
    t_len, vocab, eos = 12, 20, 19
    raw_logp = F.log_softmax(torch.randn(t_len, vocab), dim=-1)
    raw_copy = raw_logp.clone()

    # Zero penalty is bit-identical and never mutates input
    s0 = FastCTCScorer(raw_logp, blank=0, eos=eos, ctc_blank_penalty=0.0)
    assert torch.equal(s0.logp, raw_logp)

    # Positive penalty subtracts ONLY from blank column (unnormalized) without mutating input
    penalty = 1.75
    s_pen = FastCTCScorer(raw_logp, blank=0, eos=eos, ctc_blank_penalty=penalty)
    assert torch.equal(raw_logp, raw_copy), "Input tensor must not be mutated"
    expected_logp = raw_logp.clone()
    expected_logp[:, 0] -= penalty
    assert torch.allclose(s_pen.logp, expected_logp, atol=0.0)
    assert torch.allclose(s_pen.logp_blank, expected_logp[:, 0], atol=0.0)

    # Step scores match manually penalized logp passed with ctc_blank_penalty=0.0
    s_manual = FastCTCScorer(expected_logp, blank=0, eos=eos, ctc_blank_penalty=0.0)
    tok = torch.tensor([eos], dtype=torch.long)
    lp_pen, _ = s_pen.step_partial(tok, 0, None, None)
    lp_man, _ = s_manual.step_partial(tok, 0, None, None)
    assert torch.equal(lp_pen, lp_man)

    # Blank penalty lowers empty-sequence (<eos> at step 0) CTC score by exactly T * penalty
    lp_base, _ = s0.step_partial(tok, 0, None, None)
    assert abs((lp_base[0, eos] - lp_pen[0, eos]).item() - t_len * penalty) < 1e-4

    # End-to-end fast_beam_search & fast_dual_beam_search reduce blank/deletion bias
    wrapper = _TinyModelWrapper(vocab_size=20, d_model=16, lm_weight=0.0, seed=303)
    with torch.no_grad():
        # Strong blank bias in CTC; mild decoder competition between EOS and token 2
        wrapper.model.ctc.ctc_lo.weight.zero_()
        wrapper.model.ctc.ctc_lo.bias.fill_(-5.0)
        wrapper.model.ctc.ctc_lo.bias[0] = 3.0  # blank dominates
        wrapper.model.ctc.ctc_lo.bias[2] = 0.0
        wrapper.model.decoder.output_layer.weight.zero_()
        wrapper.model.decoder.output_layer.bias.fill_(-5.0)
        wrapper.model.decoder.output_layer.bias[wrapper.eos] = 0.5
        wrapper.model.decoder.output_layer.bias[2] = 0.2
    enc = torch.randn(8, 16)

    hyps_no_pen = fast_beam_search(
        wrapper, enc, beam_size=4, ctc_weight=0.5, lm_weight=0.0, ctc_blank_penalty=0.0, return_nbest=4
    )
    hyps_pen = fast_beam_search(
        wrapper, enc, beam_size=4, ctc_weight=0.5, lm_weight=0.0, ctc_blank_penalty=2.5, return_nbest=4
    )
    # Without blank penalty, strong blank probability encourages empty emission; penalty encourages tokens
    len_no_pen = len(hyps_no_pen[0].yseq) - 2
    len_pen = len(hyps_pen[0].yseq) - 2
    assert len_pen > len_no_pen

    # Dual identical split matches single fast_beam_search with ctc_blank_penalty (both prob_space modes)
    for ps in (False, True):
        dual_pen = fast_dual_beam_search(
            [(wrapper, enc, 0.5), (wrapper, enc, 0.5)],
            beam_size=4,
            ctc_weight=0.5,
            lm_weight=0.0,
            ctc_blank_penalty=2.5,
            prob_space=ps,
            return_nbest=4,
        )
        assert len(dual_pen) == len(hyps_pen)
        for h1, h2 in zip(hyps_pen, dual_pen):
            assert torch.equal(h1.yseq, h2.yseq)
            assert abs(h1.score - h2.score) < 1e-4


def test_eos_threshold_suppresses_early_eos_and_allows_final_step():
    """Verify Chorowski & Jaitly / SpeechBrain eos_threshold behavior across steps."""
    vocab, sos, eos = 6, 5, 5

    class _ControlledScorer:
        # Step 0: eos=-0.80, tok1=-0.90 (eos beats tok1 by 0.10, below log(1.5)=0.405)
        # Step 1: eos=-0.20, tok2=-1.50 (eos beats tok2 by 1.30, above log(1.5)=0.405)
        # Step 2+: eos=-0.80, tok1=-0.90
        def init_state(self):
            return None

        def step(self, tokens: torch.Tensor, pos: int, state):
            b = tokens.size(0)
            scores = torch.full((b, vocab), -5.0)
            if pos == 1:
                scores[:, eos] = -0.20
                scores[:, 2] = -1.50
            else:
                scores[:, eos] = -0.80
                scores[:, 1] = -0.90
            return scores, state

        def select_state(self, state, prev_hyp_ids, new_token_ids=None):
            return state

    scorer = _ControlledScorer()

    # With eos_threshold=0.0, step 0 emits <eos> immediately as top hypothesis
    hyps_0 = run_beam_search(
        {"decoder": scorer},
        {},
        {"decoder": 1.0},
        vocab_size=vocab,
        sos=sos,
        eos=eos,
        maxlen=4,
        device="cpu",
        beam_size=3,
        eos_threshold=0.0,
        return_nbest=3,
    )
    assert hyps_0[0].yseq.tolist() == [sos, eos]

    # With eos_threshold=1.5 (log(1.5) ≈ 0.405), step 0 suppresses <eos>, step 1 allows <eos>
    hyps_15 = run_beam_search(
        {"decoder": scorer},
        {},
        {"decoder": 1.0},
        vocab_size=vocab,
        sos=sos,
        eos=eos,
        maxlen=4,
        device="cpu",
        beam_size=3,
        eos_threshold=1.5,
        return_nbest=3,
    )
    assert hyps_15[0].yseq.tolist() == [sos, 1, eos]
    assert all(h.yseq.tolist() != [sos, eos] for h in hyps_15)

    # With huge eos_threshold=100.0 (log(100) ≈ 4.6), <eos> is suppressed until final step maxlen-1,
    # where <eos> is allowed normally; also test beam_size >= vocab_size so -inf eos is never saved
    hyps_huge = run_beam_search(
        {"decoder": scorer},
        {},
        {"decoder": 1.0},
        vocab_size=vocab,
        sos=sos,
        eos=eos,
        maxlen=3,
        device="cpu",
        beam_size=8,  # > vocab_size to exercise masked -inf eos guard
        eos_threshold=100.0,
        return_nbest=5,
    )
    assert len(hyps_huge) > 0
    assert all(math.isfinite(h.score) for h in hyps_huge)
    # Every ended hypothesis had to reach the final step (maxlen=3 -> len(yseq) >= 4)
    assert all(len(h.yseq) >= 4 for h in hyps_huge)

    # End-to-end check on fast_beam_search and fast_dual_beam_search
    wrapper = _TinyModelWrapper(vocab_size=24, d_model=16, lm_weight=0.2, seed=304)
    with torch.no_grad():
        wrapper.model.decoder.output_layer.bias.fill_(-3.0)
        wrapper.model.decoder.output_layer.bias[wrapper.eos] = 0.6
        wrapper.model.decoder.output_layer.bias[2] = 0.55
    enc = torch.randn(6, 16)
    h_none = fast_beam_search(wrapper, enc, beam_size=4, ctc_weight=0.0, lm_weight=0.0, eos_threshold=0.0)
    h_thr = fast_beam_search(wrapper, enc, beam_size=4, ctc_weight=0.0, lm_weight=0.0, eos_threshold=5.0)
    assert len(h_thr[0].yseq) > len(h_none[0].yseq)

    dual_thr = fast_dual_beam_search(
        [(wrapper, enc, 0.5), (wrapper, enc, 0.5)],
        beam_size=4,
        ctc_weight=0.0,
        lm_weight=0.0,
        eos_threshold=5.0,
    )
    assert torch.equal(dual_thr[0].yseq, h_thr[0].yseq)
    assert abs(dual_thr[0].score - h_thr[0].score) < 1e-4


@pytest.mark.parametrize("normalize_before", [True, False])
@pytest.mark.parametrize("concat_after", [False, True])
@pytest.mark.parametrize("scaled_pe", [False, True])
def test_fast_ilm_incremental_matches_full_forward(normalize_before, concat_after, scaled_pe):
    torch.manual_seed(305)
    vocab, d_model, batch = 29, 24, 5
    dec = _TinyDecoder(
        vocab_size=vocab,
        d_model=d_model,
        n_head=4,
        d_ff=48,
        n_layers=3,
        normalize_before=normalize_before,
        concat_after=concat_after,
        scaled_pe=scaled_pe,
    ).eval()

    # Give src_attn strong non-zero V/O biases to verify ILM truly bypasses src_attn (c_u = 0)
    with torch.no_grad():
        for layer in dec.decoders:
            layer.src_attn.linear_v.bias.fill_(2.5)
            layer.src_attn.linear_out.bias.fill_(-1.5)

    scorer = FastILMScorer(dec)
    state = scorer.init_state()
    yseq = torch.tensor([[vocab - 1]], dtype=torch.long)

    max_err = 0.0
    for step in range(8):
        fast_lp, state = scorer.step(yseq[:, -1], step, state)
        l = yseq.size(1)
        mask = torch.tril(torch.ones((l, l), dtype=torch.bool)).unsqueeze(0)
        ref_logits = _ref_ilm_forward(dec, yseq, mask)
        ref_lp = F.log_softmax(ref_logits[:, -1], dim=-1)
        max_err = max(max_err, (fast_lp - ref_lp).abs().max().item())

        prev_ids = torch.randint(0, yseq.size(0), (batch,))
        next_toks = torch.randint(1, vocab - 1, (batch,))
        state = scorer.select_state(state, prev_ids, next_toks)
        yseq = torch.cat((yseq.index_select(0, prev_ids), next_toks.unsqueeze(1)), dim=1)

    assert max_err < 1e-5, f"ILM incremental max error {max_err} exceeded 1e-5"

    # Confirm c_u = 0 differs from feeding zero memory (which injects V/O biases!)
    zero_mem_scorer = FastDecoderScorer(dec, torch.zeros(5, d_model))
    ilm_lp0, _ = FastILMScorer(dec).step(torch.tensor([vocab - 1]), 0, None)
    zmem_lp0, _ = zero_mem_scorer.step(torch.tensor([vocab - 1]), 0, None)
    assert (ilm_lp0 - zmem_lp0).abs().max().item() > 1e-2


def test_fast_ilm_log_probs_and_beam_search_wiring():
    wrapper = _TinyModelWrapper(vocab_size=28, d_model=20, lm_weight=0.3, seed=306)
    enc1 = torch.randn(12, 20)
    enc2 = torch.randn(12, 20)

    # Variable-length batch (mask-packed path < 85% valid) and equal-length batch (dense path)
    ys_var = [
        torch.tensor([], dtype=torch.long),
        torch.tensor([3], dtype=torch.long),
        torch.tensor([2, 5, 8, 12], dtype=torch.long),
        *[torch.randint(1, 26, (int(l),)) for l in [1, 2, 4, 7, 10, 3, 6, 9]],
    ]
    ys_eq = [torch.randint(1, 26, (5,)) for _ in range(6)]

    scorer = FastILMScorer(wrapper.model.decoder)
    with torch.no_grad():
        for ys in (ys_var, ys_eq):
            batched = fast_ilm_log_probs(wrapper, ys)
            ref = []
            for y in ys:
                seq = torch.cat((torch.tensor([wrapper.eos]), y, torch.tensor([wrapper.eos])))
                st = scorer.init_state()
                total = 0.0
                for t in range(len(seq) - 1):
                    lp, st = scorer.step(seq[t : t + 1], t, st)
                    total += lp[0, seq[t + 1]].item()
                ref.append(total)
            ref_t = torch.tensor(ref, dtype=torch.float32)
            assert batched.shape == ref_t.shape
            assert (batched - ref_t).abs().max().item() < 1e-5
    assert fast_ilm_log_probs(wrapper, []).numel() == 0

    # Verify autograd compatibility
    wrapper.model.decoder.zero_grad()
    out_g = fast_ilm_log_probs(wrapper, ys_eq)
    out_g.sum().backward()
    assert wrapper.model.decoder.output_layer.weight.grad is not None
    wrapper.model.decoder.zero_grad()

    # Give decoder a mild EOS bias so hypotheses terminate naturally before maxlen
    with torch.no_grad():
        wrapper.model.decoder.output_layer.bias[wrapper.eos] += 2.0

    # Verify ilm_weight wiring in fast_beam_search: score = (1-c)*dec + c*ctc + lm_w*lm - ilm_w*ilm
    hyps = fast_beam_search(
        wrapper,
        enc1,
        beam_size=6,
        ctc_weight=0.1,
        lm_weight=0.3,
        ilm_weight=0.25,
        return_nbest=4,
    )
    assert len(hyps) == 4
    best = hyps[0]
    assert "ilm" in best.scores
    assert len(best.yseq) <= enc1.size(0) + 1  # terminated naturally with <eos>
    y = best.yseq[1:-1]
    with torch.no_grad():
        dec_sc = fast_decoder_log_probs(wrapper, enc1, [y])[0].item()
        lm_sc = fast_lm_log_probs(wrapper.lm, [y], wrapper.eos)[0].item()
        ilm_sc = fast_ilm_log_probs(wrapper, [y])[0].item()
    assert abs(best.scores["decoder"] - dec_sc) < 1e-4
    assert abs(best.scores["lm"] - lm_sc) < 1e-4
    assert abs(best.scores["ilm"] - ilm_sc) < 1e-4
    expected_total = 0.9 * dec_sc + 0.1 * best.scores["ctc"] + 0.3 * lm_sc - 0.25 * ilm_sc
    assert abs(best.score - expected_total) < 1e-4

    # Verify ilm_weight wiring in fast_dual_beam_search (TTA same decoder + multi-model 2 decoders)
    dual_tta = fast_dual_beam_search(
        [(wrapper, enc1, 0.5), (wrapper, enc2, 0.5)],
        beam_size=6,
        ctc_weight=0.1,
        lm_weight=0.3,
        ilm_weight=0.25,
        return_nbest=3,
    )
    assert len(dual_tta[0].yseq) <= enc1.size(0) + 1
    y_tta = dual_tta[0].yseq[1:-1]
    with torch.no_grad():
        ilm_tta = fast_ilm_log_probs(wrapper, [y_tta])[0].item()
    assert abs(dual_tta[0].scores["ilm"] - ilm_tta) < 1e-4

    wrapper2 = _TinyModelWrapper(vocab_size=28, d_model=20, lm_weight=0.3, seed=307)
    with torch.no_grad():
        wrapper2.model.decoder.output_layer.bias[wrapper2.eos] += 2.0
    dual_multi = fast_dual_beam_search(
        [(wrapper, enc1, 0.6), (wrapper2, enc2, 0.4)],
        beam_size=5,
        ctc_weight=0.1,
        lm_weight=0.3,
        ilm_weight=0.2,
        return_nbest=3,
    )
    assert len(dual_multi[0].yseq) <= enc1.size(0) + 1
    y_m = dual_multi[0].yseq[1:-1]
    with torch.no_grad():
        ilm1 = fast_ilm_log_probs(wrapper, [y_m])[0].item()
        ilm2 = fast_ilm_log_probs(wrapper2, [y_m])[0].item()
    assert abs(dual_multi[0].scores["ilm"] - (0.6 * ilm1 + 0.4 * ilm2)) < 1e-4


def test_weighted_full_scorer_and_dual_beam_prob_space():
    torch.manual_seed(308)
    w1 = _TinyModelWrapper(vocab_size=24, d_model=16, lm_weight=0.3, seed=308)
    w2 = _TinyModelWrapper(vocab_size=24, d_model=16, lm_weight=0.3, seed=309)
    enc1 = torch.randn(10, 16)
    enc2 = torch.randn(10, 16)
    enc_diff_t = torch.randn(13, 16)

    # 1. WeightedFullScorer prob_space=True matches logsumexp(log(w_m/W) + lp_m) and >= log-linear
    s1 = FastDecoderScorer(w1.model.decoder, enc1)
    s2 = FastDecoderScorer(w2.model.decoder, enc2)
    comb_ll = WeightedFullScorer([s1, s2], [0.25, 0.75], prob_space=False)
    comb_ps = WeightedFullScorer([s1, s2], [0.25, 0.75], prob_space=True)
    # Unnormalized weights [2.0, 6.0] normalize to [0.25, 0.75]
    comb_ps_unnorm = WeightedFullScorer([s1, s2], [2.0, 6.0], prob_space=True)

    st1, st2 = s1.init_state(), s2.init_state()
    st_ll, st_ps, st_un = comb_ll.init_state(), comb_ps.init_state(), comb_ps_unnorm.init_state()
    toks = torch.tensor([w1.eos], dtype=torch.long)
    for pos in range(4):
        lp1, st1 = s1.step(toks, pos, st1)
        lp2, st2 = s2.step(toks, pos, st2)
        lp_ll, st_ll = comb_ll.step(toks, pos, st_ll)
        lp_ps, st_ps = comb_ps.step(toks, pos, st_ps)
        lp_un, st_un = comb_ps_unnorm.step(toks, pos, st_un)

        ref_ll = 0.25 * lp1 + 0.75 * lp2
        ref_ps = torch.logsumexp(
            torch.stack((lp1 + math.log(0.25), lp2 + math.log(0.75)), dim=0), dim=0
        )
        assert (lp_ll - ref_ll).abs().max().item() < 1e-6
        assert (lp_ps - ref_ps).abs().max().item() < 1e-6
        assert (lp_un - ref_ps).abs().max().item() < 1e-6
        # Output is a valid normalized log-probability distribution: sum(exp(lp_ps)) == 1
        assert (torch.logsumexp(lp_ps, dim=-1)).abs().max().item() < 1e-5
        # Jensen's inequality: log(sum w_m p_m) >= sum w_m log(p_m)
        assert (lp_ps >= lp_ll - 1e-6).all()

        prev = torch.tensor([0, 0], dtype=torch.long)
        toks = torch.tensor([2, 3], dtype=torch.long)
        st1 = s1.select_state(st1, prev)
        st2 = s2.select_state(st2, prev)
        st_ll = comb_ll.select_state(st_ll, prev)
        st_ps = comb_ps.select_state(st_ps, prev)
        st_un = comb_ps_unnorm.select_state(st_un, prev)

    # Zero-weight scorer skipped cleanly; invalid weights raise ValueError
    comb_zero = WeightedFullScorer([s1, s2], [1.0, 0.0], prob_space=True)
    lp_z, _ = comb_zero.step(torch.tensor([w1.eos]), 0, comb_zero.init_state())
    lp1_0, _ = s1.step(torch.tensor([w1.eos]), 0, s1.init_state())
    assert torch.allclose(lp_z, lp1_0, atol=1e-6)
    with pytest.raises(ValueError):
        WeightedFullScorer([s1, s2], [-0.5, 1.5], prob_space=True)
    with pytest.raises(ValueError):
        WeightedFullScorer([s1, s2], [0.0, 0.0], prob_space=True)

    # 2. fast_dual_beam_search identical-view split with prob_space=True matches single model
    single = fast_beam_search(w1, enc1, beam_size=5, ctc_weight=0.1, lm_weight=0.3, return_nbest=4)
    dual_same_ps = fast_dual_beam_search(
        [(w1, enc1, 0.5), (w1, enc1, 0.5)],
        beam_size=5,
        ctc_weight=0.1,
        lm_weight=0.3,
        prob_space=True,
        return_nbest=4,
    )
    for h1, h2 in zip(single, dual_same_ps):
        assert torch.equal(h1.yseq, h2.yseq)
        assert abs(h1.score - h2.score) < 1e-4

    # 3. Same-T views with prob_space=True fuse CTC into single "ctc" scorer & use prob-space decoder
    with torch.no_grad():
        w1.model.decoder.output_layer.bias[w1.eos] += 2.0
        w2.model.decoder.output_layer.bias[w2.eos] += 2.0
    dual_ps = fast_dual_beam_search(
        [(w1, enc1, 0.4), (w2, enc2, 0.6)],
        beam_size=5,
        ctc_weight=0.2,
        lm_weight=0.3,
        prob_space=True,
        return_nbest=3,
    )
    best = dual_ps[0]
    assert "ctc" in best.scores and "ctc_0" not in best.scores
    assert len(best.yseq) <= enc1.size(0) + 1
    # Verify best.scores["decoder"] equals step-by-step prob-space mixture sum
    seq = best.yseq
    with torch.no_grad():
        ds1, ds2 = FastDecoderScorer(w1.model.decoder, enc1), FastDecoderScorer(w2.model.decoder, enc2)
        d_st1, d_st2 = ds1.init_state(), ds2.init_state()
        ref_dec = 0.0
        for pos in range(len(seq) - 1):
            p1, d_st1 = ds1.step(seq[pos : pos + 1], pos, d_st1)
            p2, d_st2 = ds2.step(seq[pos : pos + 1], pos, d_st2)
            mix = torch.logsumexp(
                torch.stack((p1 + math.log(0.4), p2 + math.log(0.6)), dim=0), dim=0
            )
            ref_dec += mix[0, seq[pos + 1]].item()
    assert abs(best.scores["decoder"] - ref_dec) < 1e-4

    # Explicit ctc_prob_space=False keeps per-view ctc_0 / ctc_1 even when prob_space=True
    dual_ps_no_ctc = fast_dual_beam_search(
        [(w1, enc1, 0.4), (w2, enc2, 0.6)],
        beam_size=5,
        ctc_weight=0.2,
        lm_weight=0.3,
        prob_space=True,
        ctc_prob_space=False,
        return_nbest=3,
    )
    assert "ctc_0" in dual_ps_no_ctc[0].scores and "ctc_1" in dual_ps_no_ctc[0].scores

    # Different-T views with prob_space=True gracefully fall back to per-view ctc_0 / ctc_1
    dual_diff_t = fast_dual_beam_search(
        [(w1, enc1, 0.4), (w2, enc_diff_t, 0.6)],
        beam_size=5,
        ctc_weight=0.2,
        lm_weight=0.3,
        prob_space=True,
        return_nbest=3,
    )
    assert "ctc_0" in dual_diff_t[0].scores and "ctc_1" in dual_diff_t[0].scores


def test_mbr_decode():
    # Edge cases: empty & single
    assert mbr_decode([]) == ""
    assert mbr_decode([("open browser", -2.3)]) == "open browser"
    with pytest.raises(ValueError):
        mbr_decode([("a", -1.0)], temp=0.0)
    with pytest.raises(ValueError):
        mbr_decode([("a", -1.0)], temp=-1.0)

    # 1. Deduplication via logsumexp: two copies of -2.0 combine to -2.0 + ln(2) ≈ -1.307 > -1.5
    dup_nbest = [
        ("close tab", -1.5),
        ("open tab", -2.0),
        ("open tab", -2.0),
    ]
    assert mbr_decode(dup_nbest, temp=1.0) == "open tab"

    # 2. Consensus beats MAP outlier at temp=1.0, while low temp recovers MAP
    consensus_nbest = [
        ("foo bar baz", -1.0),  # highest single score (MAP)
        ("cat sat mat", -1.2),  # 3-way consensus cluster
        ("cat sat hat", -1.2),
        ("cat sat bat", -1.2),
    ]
    assert mbr_decode(consensus_nbest, temp=1.0) == "cat sat mat"
    assert mbr_decode(consensus_nbest, temp=0.01) == "foo bar baz"

    # 3. Length normalization len_alpha
    len_nbest = [
        ("hi", -1.0),                    # 1 word: -1.0 / 1^1 = -1.0
        ("hello there my friend", -3.0), # 4 words: -3.0 / 4^1 = -0.75
    ]
    assert mbr_decode(len_nbest, temp=1.0, len_alpha=0.0) == "hi"
    assert mbr_decode(len_nbest, temp=1.0, len_alpha=1.0) == "hello there my friend"

    # Empty string candidate handled safely with len_alpha > 0
    assert mbr_decode([("", -2.0), ("open tab", -2.5)], temp=1.0, len_alpha=1.0) == "open tab"

    # 4. Numerical stability with very negative scores & punctuation/case normalization
    extreme = [("HELLO, WORLD!", -10000.0), ("hello world", -10000.5), ("goodbye moon", -9999.8)]
    # "HELLO, WORLD!" and "hello world" have 0 word edit distance between them and combine mass
    assert mbr_decode(extreme, temp=1.0) in ("HELLO, WORLD!", "hello world")

    # 5. End-to-end integration with fast_beam_search N-best
    wrapper = _TinyModelWrapper(vocab_size=24, d_model=16, lm_weight=0.3, seed=310)
    enc = torch.randn(10, 16)
    hyps = fast_beam_search(wrapper, enc, beam_size=6, ctc_weight=0.1, lm_weight=0.3, return_nbest=5)
    nbest = [
        (" ".join(wrapper.tokens[i] for i in h.yseq.tolist() if 0 < i < wrapper.eos), h.score)
        for h in hyps
    ]
    chosen = mbr_decode(nbest, temp=1.0, len_alpha=0.0)
    assert chosen in {t for t, _ in nbest}


@pytest.mark.skipif(not _HAS_ESPNET, reason="vendor/chaplin not installed")
def test_fast_ilm_matches_espnet_decoder_without_cross_attn():
    _import_chaplin_espnet()
    from espnet.nets.pytorch_backend.transformer.decoder import Decoder

    torch.manual_seed(311)
    vocab, d_model, eos = 36, 24, 35
    decoder = Decoder(
        odim=vocab, attention_dim=d_model, attention_heads=4, linear_units=48, num_blocks=2, dropout_rate=0.0
    ).eval()

    # Manual reference pass on real ESPnet Decoder bypassing src_attn (c_u = 0)
    y = torch.tensor([3, 7, 12, 4], dtype=torch.long)
    seq = torch.cat((torch.tensor([eos]), y, torch.tensor([eos])))
    inp = seq[:-1].unsqueeze(0)
    l = inp.size(1)
    mask = torch.tril(torch.ones((l, l), dtype=torch.bool)).unsqueeze(0)

    with torch.no_grad():
        x = decoder.embed(inp)
        for layer in decoder.decoders:
            res = x
            xn = layer.norm1(x) if layer.normalize_before else x
            x = res + layer.self_attn(xn, xn, xn, mask)
            if not layer.normalize_before:
                x = layer.norm1(x)
            res = x
            xn = layer.norm3(x) if layer.normalize_before else x
            x = res + layer.feed_forward(xn)
            if not layer.normalize_before:
                x = layer.norm3(x)
        if decoder.normalize_before:
            x = decoder.after_norm(x)
        ref_lp = F.log_softmax(decoder.output_layer(x), dim=-1)[0]
        ref_seq_lp = sum(ref_lp[t, seq[t + 1]].item() for t in range(l))

        # FastILMScorer step-by-step
        scorer = FastILMScorer(decoder)
        st = scorer.init_state()
        inc_seq_lp = 0.0
        for t in range(l):
            lp_t, st = scorer.step(seq[t : t + 1], t, st)
            assert (lp_t[0] - ref_lp[t]).abs().max().item() < 1e-5
            inc_seq_lp += lp_t[0, seq[t + 1]].item()

        # fast_ilm_log_probs batched
        wrapper = SimpleNamespace(model=SimpleNamespace(decoder=decoder), eos=eos)
        batched_lp = fast_ilm_log_probs(wrapper, [y])[0].item()

    assert abs(inc_seq_lp - ref_seq_lp) < 1e-5
    assert abs(batched_lp - ref_seq_lp) < 1e-5



# Audit regression tests: CTC pre-beam state theft, float16/autocast safety, T==0, prob_space scale invariance
def test_audit_ctc_select_state_missing_token_gets_logzero():
    torch.manual_seed(0)
    logp = F.log_softmax(torch.randn(5, 10), dim=-1)
    ctc = FastCTCScorer(logp, blank=0, eos=9)
    last_ids = torch.tensor([9], dtype=torch.long)
    sids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    _, step_out = ctc.step_partial(last_ids, 0, sids, None)
    # Token 7 is NOT in sids -> must get logzero state, never steal sids[0] (token 1)
    st = ctc.select_state(step_out, torch.tensor([0], dtype=torch.long), torch.tensor([7], dtype=torch.long))
    assert float(st.r_n.max().item()) <= ctc.logzero + 1.0
    assert float(st.r_b.max().item()) <= ctc.logzero + 1.0


def test_audit_fast_decode_float16_autocast_empty_and_prob_space_invariance():
    torch.manual_seed(42)
    m = _TinyModelWrapper(vocab_size=12, d_model=16, lm_weight=0.0, seed=42)
    # 1) Empty T==0 returns [] cleanly even when maxlenratio < 0
    assert fast_beam_search(m, torch.randn(0, 16), maxlenratio=-3.0) == []
    assert fast_dual_beam_search([(m, torch.randn(0, 16), 1.0)], maxlenratio=-3.0) == []

    # 2) float16 encoder output does not overflow FastCTCScorer
    enc_f16 = torch.randn(6, 16, dtype=torch.float16)
    ctc_f16 = FastCTCScorer(m.model.ctc, enc_f16.float(), blank=0, eos=m.eos)
    assert ctc_f16.logp.dtype == torch.float32
    logp_f16 = F.log_softmax(torch.randn(6, 12, dtype=torch.float16), dim=-1)
    ctc_from_f16 = FastCTCScorer(logp_f16, blank=0, eos=m.eos)
    assert ctc_from_f16.logp.dtype == torch.float32

    # 3) Mask-packed fast_decoder_log_probs & fast_ilm_log_probs survive bfloat16 autocast
    enc = torch.randn(6, 16)
    ys = [torch.tensor([1], dtype=torch.long), torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        dec_lp = fast_decoder_log_probs(m, enc, ys)
        ilm_lp = fast_ilm_log_probs(m, ys)
    assert dec_lp.shape == (2,) and torch.isfinite(dec_lp).all()
    assert ilm_lp.shape == (2,) and torch.isfinite(ilm_lp).all()

    # 4) prob_space=True is invariant to scaling view weights ([0.4, 0.6] vs [2.0, 3.0])
    enc2 = torch.randn(6, 16)
    h1 = fast_dual_beam_search([(m, enc, 0.4), (m, enc2, 0.6)], beam_size=4, prob_space=True)
    h2 = fast_dual_beam_search([(m, enc, 2.0), (m, enc2, 3.0)], beam_size=4, prob_space=True)
    assert h1 and h2 and h1[0].yseq.tolist() == h2[0].yseq.tolist()
    assert abs(h1[0].score - h2[0].score) < 1e-4
