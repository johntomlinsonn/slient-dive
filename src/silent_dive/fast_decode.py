"""Fast zero-accuracy-loss decoding and batched scoring for Silent Dive.

Provides:
- Cross-attention K/V precomputation (computed once per clip, fused across beams/candidates
  via `F.scaled_dot_product_attention`).
- True incremental self-attention KV-cache for ESPnet's Transformer Decoder (Chaplin and
  Auto-AVSR), Internal Language Model (ILME), and TransformerLM (Chaplin's 16-layer LM),
  keeping state as batched tensors reordered via `index_select` with zero Python list transposes.
- Vectorized PyTorch CTC prefix scoring numerically equivalent to ESPnet's `CTCPrefixScoreTH`,
  with optional CTC blank penalty.
- Fast batched `fast_decoder_log_probs()`, `fast_ilm_log_probs()`, and `lm_log_probs()`.
- Exact fast `fast_beam_search()` and composable `run_beam_search()` / `fast_dual_beam_search()`
  with EOS thresholding, ILM subtraction, log-linear or probability-space Mixture-of-Experts
  ensembling / horizontal-flip TTA, and Minimum Bayes Risk (`mbr_decode()`) rescoring.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

_LOGZERO = -10000000000.0


class FastHypothesis(NamedTuple):
    """Beam search hypothesis matching ESPnet's Hypothesis interface."""

    yseq: torch.Tensor
    score: float = 0.0
    scores: dict[str, float] = {}

    def asdict(self) -> dict[str, Any]:
        return {
            "yseq": self.yseq.tolist(),
            "score": float(self.score),
            "scores": {k: float(v) for k, v in self.scores.items()},
        }


class KVCache(NamedTuple):
    """Batched per-layer KV-cache: each tensor has shape (B, H, t, d_k)."""

    k: list[torch.Tensor]
    v: list[torch.Tensor]
    valid_mask: torch.Tensor | None = None  # optional (B, 1, 1, t) bool key mask (LM token==0)


def _get_lm(model: Any) -> nn.Module | None:
    """Extract the TransformerLM from a Chaplin/AutoAvsr wrapper if present."""
    lm = getattr(model, "lm", None)
    if lm is not None:
        return lm
    beam = getattr(model, "beam", None)
    if beam is not None:
        scorers = getattr(beam, "scorers", None)
        if isinstance(scorers, dict) and scorers.get("lm") is not None:
            return scorers["lm"]
        full_scorers = getattr(beam, "full_scorers", None)
        if isinstance(full_scorers, dict) and full_scorers.get("lm") is not None:
            return full_scorers["lm"]
    return None


def _apply_pos_enc_step(pe_mod: nn.Module, x: torch.Tensor, pos: int) -> torch.Tensor:
    """Apply ESPnet PositionalEncoding or ScaledPositionalEncoding at a single position `pos`."""
    pe = getattr(pe_mod, "pe", None)
    if pe is None or pe.size(1) <= pos or pe.device != x.device:
        pe_mod.extend_pe(x.new_empty(1, pos + 1))
        pe = pe_mod.pe
    pe_slice = pe[:, pos : pos + 1]
    if pe_slice.dtype != x.dtype:
        pe_slice = pe_slice.to(dtype=x.dtype)
    if hasattr(pe_mod, "alpha"):
        # ScaledPositionalEncoding: x + alpha * pe
        alpha = pe_mod.alpha
        if isinstance(alpha, torch.Tensor) and alpha.dtype != x.dtype:
            alpha = alpha.to(dtype=x.dtype)
        x = x + alpha * pe_slice
    else:
        # PositionalEncoding: x * xscale + pe
        x = x * pe_mod.xscale + pe_slice
    if pe_mod.training and hasattr(pe_mod, "dropout"):
        x = pe_mod.dropout(x)
    return x


def _embed_step(embed_mod: nn.Module, x: torch.Tensor, pos: int) -> torch.Tensor:
    """Run an ESPnet embed module (Embedding/Linear/... + optional PositionalEncoding) for 1 step at `pos`."""
    if isinstance(embed_mod, nn.Sequential):
        for sub in embed_mod:
            if hasattr(sub, "pe") and hasattr(sub, "extend_pe"):
                x = _apply_pos_enc_step(sub, x, pos)
            else:
                x = sub(x)
        return x
    if hasattr(embed_mod, "pe") and hasattr(embed_mod, "extend_pe"):
        return _apply_pos_enc_step(embed_mod, x, pos)
    return embed_mod(x)


def precompute_cross_kv(
    decoder: nn.Module, enc: torch.Tensor
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Precompute cross-attention (K, V) once per clip for every decoder layer.

    Args:
        decoder: ESPnet Transformer Decoder (`model.model.decoder`).
        enc: Encoder output features of shape `(T, D)` or `(1, T, D)`.

    Returns:
        List of `(mem_k, mem_v)` pairs, each of shape `(1, H, T, d_k)`, one per layer.
    """
    mem = enc.unsqueeze(0) if enc.dim() == 2 else enc
    t_len = mem.size(1)
    kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer in decoder.decoders:
        attn = layer.src_attn
        h, d_k = attn.h, attn.d_k
        mem_k = attn.linear_k(mem).view(1, t_len, h, d_k).transpose(1, 2).contiguous()
        mem_v = attn.linear_v(mem).view(1, t_len, h, d_k).transpose(1, 2).contiguous()
        kv_list.append((mem_k, mem_v))
    return kv_list


class FastDecoderScorer:
    """Incremental Transformer Decoder scorer with precomputed cross-attn K/V and true self-attn KV-cache."""

    def __init__(self, decoder: nn.Module, enc: torch.Tensor):
        self.decoder = decoder
        self.enc = enc
        self.device = enc.device
        self.dtype = enc.dtype
        self.cross_kv = precompute_cross_kv(decoder, enc)
        self.layers = list(decoder.decoders)
        self.normalize_before = decoder.normalize_before

    def init_state(self) -> KVCache | None:
        return None

    def step(
        self, tokens: torch.Tensor, pos: int, state: KVCache | None
    ) -> tuple[torch.Tensor, KVCache]:
        """Score next token distribution given only the newest token `tokens` of shape `(B,)` at `pos`."""
        if tokens.device != self.device:
            tokens = tokens.to(self.device)
        b = tokens.size(0)

        # Embed only the newest token: (B, 1) -> (B, 1, D) -> (B, D)
        x = _embed_step(self.decoder.embed, tokens.unsqueeze(1), pos).squeeze(1)

        prev_k = state.k if state is not None else None
        prev_v = state.v if state is not None else None
        new_k: list[torch.Tensor] = []
        new_v: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            # 1. Self-Attention with incremental KV-cache
            residual = x
            x_norm = layer.norm1(x) if layer.normalize_before else x

            sa = layer.self_attn
            h, d_k = sa.h, sa.d_k
            # For seq_len == 1, (B, H*d_k).view(B, H, 1, d_k) matches (B, 1, H, d_k).transpose(1, 2)
            q = sa.linear_q(x_norm).view(b, h, 1, d_k)
            k_cur = sa.linear_k(x_norm).view(b, h, 1, d_k)
            v_cur = sa.linear_v(x_norm).view(b, h, 1, d_k)

            if prev_k is None:
                k_all = k_cur
                v_all = v_cur
            else:
                k_all = torch.cat((prev_k[idx], k_cur), dim=2)
                v_all = torch.cat((prev_v[idx], v_cur), dim=2)
            new_k.append(k_all)
            new_v.append(v_all)

            sa_out = F.scaled_dot_product_attention(q, k_all, v_all)
            sa_out = sa.linear_out(sa_out.reshape(b, h * d_k))

            if layer.concat_after:
                x = residual + layer.concat_linear1(torch.cat((x_norm, sa_out), dim=-1))
            else:
                x = residual + (layer.dropout(sa_out) if layer.training else sa_out)
            if not layer.normalize_before:
                x = layer.norm1(x)

            # 2. Cross-Attention using precomputed (1, H, T, d_k) K/V fused across beams B
            residual = x
            x_norm = layer.norm2(x) if layer.normalize_before else x

            ca = layer.src_attn
            ch, cd_k = ca.h, ca.d_k
            mem_k, mem_v = self.cross_kv[idx]
            # Stack all B beam queries into query dim: (1, H, B, d_k) attending to (1, H, T, d_k)
            cq = ca.linear_q(x_norm).view(b, ch, cd_k).transpose(0, 1).unsqueeze(0)
            ca_out = F.scaled_dot_product_attention(cq, mem_k, mem_v)
            ca_out = ca_out.squeeze(0).transpose(0, 1).reshape(b, ch * cd_k)
            ca_out = ca.linear_out(ca_out)

            if layer.concat_after:
                x = residual + layer.concat_linear2(torch.cat((x_norm, ca_out), dim=-1))
            else:
                x = residual + (layer.dropout(ca_out) if layer.training else ca_out)
            if not layer.normalize_before:
                x = layer.norm2(x)

            # 3. Positionwise Feed-Forward
            residual = x
            x_norm = layer.norm3(x) if layer.normalize_before else x
            ff_out = layer.feed_forward(x_norm)
            x = residual + (layer.dropout(ff_out) if layer.training else ff_out)
            if not layer.normalize_before:
                x = layer.norm3(x)

        if self.normalize_before:
            x = self.decoder.after_norm(x)
        if self.decoder.output_layer is not None:
            logp = F.log_softmax(self.decoder.output_layer(x), dim=-1)
        else:
            logp = x
        return logp, KVCache(new_k, new_v)

    def select_state(
        self,
        state: KVCache,
        prev_hyp_ids: torch.Tensor,
        new_token_ids: torch.Tensor | None = None,
    ) -> KVCache:
        idx = prev_hyp_ids.to(self.device) if prev_hyp_ids.device != self.device else prev_hyp_ids
        return KVCache(
            [k.index_select(0, idx) for k in state.k],
            [v.index_select(0, idx) for v in state.v],
        )


class FastILMScorer:
    """Incremental Internal Language Model scorer (Meng et al., ICASSP 2021).

    Mirrors `FastDecoderScorer` with true self-attention KV-cache, but bypasses the
    cross-attention residual completely (`c_u = 0`, never feeding `memory = zeros` so
    `src_attn` V/O biases are not injected).
    """

    def __init__(self, decoder: nn.Module):
        self.decoder = decoder
        self.layers = list(decoder.decoders)
        self.normalize_before = decoder.normalize_before
        first_param = next(decoder.parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype

    def init_state(self) -> KVCache | None:
        return None

    def step(
        self, tokens: torch.Tensor, pos: int, state: KVCache | None
    ) -> tuple[torch.Tensor, KVCache]:
        """Score next-token ILM log-probs given only the newest token `tokens` `(B,)` at `pos`."""
        if tokens.device != self.device:
            tokens = tokens.to(self.device)
        b = tokens.size(0)

        x = _embed_step(self.decoder.embed, tokens.unsqueeze(1), pos).squeeze(1)

        prev_k = state.k if state is not None else None
        prev_v = state.v if state is not None else None
        new_k: list[torch.Tensor] = []
        new_v: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            # 1. Self-Attention with incremental KV-cache
            residual = x
            x_norm = layer.norm1(x) if layer.normalize_before else x

            sa = layer.self_attn
            h, d_k = sa.h, sa.d_k
            q = sa.linear_q(x_norm).view(b, h, 1, d_k)
            k_cur = sa.linear_k(x_norm).view(b, h, 1, d_k)
            v_cur = sa.linear_v(x_norm).view(b, h, 1, d_k)

            if prev_k is None:
                k_all = k_cur
                v_all = v_cur
            else:
                k_all = torch.cat((prev_k[idx], k_cur), dim=2)
                v_all = torch.cat((prev_v[idx], v_cur), dim=2)
            new_k.append(k_all)
            new_v.append(v_all)

            sa_out = F.scaled_dot_product_attention(q, k_all, v_all)
            sa_out = sa.linear_out(sa_out.reshape(b, h * d_k))

            if layer.concat_after:
                x = residual + layer.concat_linear1(torch.cat((x_norm, sa_out), dim=-1))
            else:
                x = residual + (layer.dropout(sa_out) if layer.training else sa_out)
            if not layer.normalize_before:
                x = layer.norm1(x)

            # 2. Cross-Attention bypassed completely (c_u = 0)

            # 3. Positionwise Feed-Forward
            residual = x
            x_norm = layer.norm3(x) if layer.normalize_before else x
            ff_out = layer.feed_forward(x_norm)
            x = residual + (layer.dropout(ff_out) if layer.training else ff_out)
            if not layer.normalize_before:
                x = layer.norm3(x)

        if self.normalize_before:
            x = self.decoder.after_norm(x)
        if self.decoder.output_layer is not None:
            logp = F.log_softmax(self.decoder.output_layer(x), dim=-1)
        else:
            logp = x
        return logp, KVCache(new_k, new_v)

    def select_state(
        self,
        state: KVCache,
        prev_hyp_ids: torch.Tensor,
        new_token_ids: torch.Tensor | None = None,
    ) -> KVCache:
        idx = prev_hyp_ids.to(self.device) if prev_hyp_ids.device != self.device else prev_hyp_ids
        return KVCache(
            [k.index_select(0, idx) for k in state.k],
            [v.index_select(0, idx) for v in state.v],
        )


class FastLMScorer:
    """Incremental ESPnet TransformerLM scorer with true self-attention KV-cache."""

    def __init__(self, lm: nn.Module):
        self.lm = lm
        self.encoder = lm.encoder
        self.layers = list(lm.encoder.encoders)
        self.normalize_before = lm.encoder.normalize_before
        first_param = next(lm.parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype

    def init_state(self) -> KVCache | None:
        return None

    def step(
        self, tokens: torch.Tensor, pos: int, state: KVCache | None
    ) -> tuple[torch.Tensor, KVCache]:
        """Score next-token log-probs for newest token `tokens` of shape `(B,)` at `pos`."""
        tok = tokens.to(self.device) if tokens.device != self.device else tokens
        b = tok.size(0)

        # Match TransformerLM._target_mask: token id 0 is masked out as padding if it ever appears.
        prev_mask = state.valid_mask if state is not None else None
        has_zero = bool((tok == 0).any().item())
        if prev_mask is not None or has_zero:
            cur_valid = (tok != 0).view(b, 1, 1, 1)
            if prev_mask is None:
                if pos == 0:
                    valid_mask = cur_valid
                else:
                    valid_mask = torch.cat(
                        (
                            torch.ones((b, 1, 1, pos), dtype=torch.bool, device=self.device),
                            cur_valid,
                        ),
                        dim=-1,
                    )
            else:
                valid_mask = torch.cat((prev_mask, cur_valid), dim=-1)
        else:
            valid_mask = None

        # Embed newest token: (B, 1) -> lm.embed -> optional embed_drop -> encoder.embed -> (B, D)
        emb = self.lm.embed(tok.unsqueeze(1))
        if self.lm.embed_drop is not None:
            emb = self.lm.embed_drop(emb)
        x = _embed_step(self.encoder.embed, emb, pos).squeeze(1)

        prev_k = state.k if state is not None else None
        prev_v = state.v if state is not None else None
        new_k: list[torch.Tensor] = []
        new_v: list[torch.Tensor] = []

        # Avoid NaN in SDPA if an entire beam has only token 0 so far
        sdpa_mask = valid_mask
        if sdpa_mask is not None and not bool(sdpa_mask.any(dim=-1).all().item()):
            # Match ESPnet's masked_fill(min_value) + softmax + masked_fill(0.0) fallback
            sdpa_mask = None

        for idx, layer in enumerate(self.layers):
            if getattr(layer, "macaron_style", False):
                residual = x
                x_m = layer.norm_ff_macaron(x) if layer.normalize_before else x
                ff_m = layer.feed_forward_macaron(x_m)
                x = residual + layer.ff_scale * (layer.dropout(ff_m) if layer.training else ff_m)
                if not layer.normalize_before:
                    x = layer.norm_ff_macaron(x)

            # Self-Attention
            residual = x
            x_norm = layer.norm_mha(x) if layer.normalize_before else x

            sa = layer.self_attn
            h, d_k = sa.h, sa.d_k
            q = sa.linear_q(x_norm).view(b, h, 1, d_k)
            k_cur = sa.linear_k(x_norm).view(b, h, 1, d_k)
            v_cur = sa.linear_v(x_norm).view(b, h, 1, d_k)

            if prev_k is None:
                k_all = k_cur
                v_all = v_cur
            else:
                k_all = torch.cat((prev_k[idx], k_cur), dim=2)
                v_all = torch.cat((prev_v[idx], v_cur), dim=2)
            new_k.append(k_all)
            new_v.append(v_all)

            if valid_mask is not None and sdpa_mask is None:
                # Exact ESPnet mask semantics when a row has all-zero tokens
                scores = torch.matmul(q, k_all.transpose(-2, -1)) * (d_k**-0.5)
                inv = ~valid_mask
                scores = scores.masked_fill(inv, torch.finfo(scores.dtype).min)
                attn_w = torch.softmax(scores, dim=-1).masked_fill(inv, 0.0)
                sa_out = torch.matmul(attn_w, v_all)
            else:
                sa_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=sdpa_mask)
            sa_out = sa.linear_out(sa_out.reshape(b, h * d_k))

            if layer.concat_after:
                x = residual + layer.concat_linear(torch.cat((x_norm, sa_out), dim=-1))
            else:
                x = residual + (layer.dropout(sa_out) if layer.training else sa_out)
            if not layer.normalize_before:
                x = layer.norm_mha(x)

            # Feed-Forward
            residual = x
            x_norm = layer.norm_ff(x) if layer.normalize_before else x
            ff_out = layer.feed_forward(x_norm)
            x = residual + layer.ff_scale * (layer.dropout(ff_out) if layer.training else ff_out)
            if not layer.normalize_before:
                x = layer.norm_ff(x)

        if self.normalize_before:
            x = self.encoder.after_norm(x)
        logp = F.log_softmax(self.lm.decoder(x), dim=-1)
        return logp, KVCache(new_k, new_v, valid_mask)

    def select_state(
        self,
        state: KVCache,
        prev_hyp_ids: torch.Tensor,
        new_token_ids: torch.Tensor | None = None,
    ) -> KVCache:
        idx = prev_hyp_ids.to(self.device) if prev_hyp_ids.device != self.device else prev_hyp_ids
        vm = state.valid_mask.index_select(0, idx) if state.valid_mask is not None else None
        return KVCache(
            [k.index_select(0, idx) for k in state.k],
            [v.index_select(0, idx) for v in state.v],
            vm,
        )


class CTCState(NamedTuple):
    """Running CTC prefix state for B hypotheses."""

    r_n: torch.Tensor  # (T, B)
    r_b: torch.Tensor  # (T, B)
    s_prev: torch.Tensor  # (B,)


class CTCStepOutput(NamedTuple):
    """Intermediate CTC step tensors retained only until surviving beams are selected."""

    r_n: torch.Tensor  # (T, B, S)
    r_b: torch.Tensor  # (T, B, S)
    log_psi: torch.Tensor  # (B, V)
    scoring_ids: torch.Tensor | None  # (B, S) or None


class FastCTCScorer:
    """Vectorized PyTorch CTC prefix scorer numerically matching ESPnet's CTCPrefixScoreTH."""

    def __init__(
        self,
        ctc_or_logp: nn.Module | torch.Tensor,
        enc: torch.Tensor | None = None,
        *,
        blank: int = 0,
        eos: int,
        ctc_blank_penalty: float = 0.0,
    ):
        if isinstance(ctc_or_logp, torch.Tensor):
            logp = ctc_or_logp
        else:
            if enc is None:
                raise ValueError("enc is required when passing a CTC module")
            logp = ctc_or_logp.log_softmax(enc.unsqueeze(0)).squeeze(0)
        if ctc_blank_penalty > 0.0:
            logp = logp.clone()
            logp[:, blank] = logp[:, blank] - float(ctc_blank_penalty)
        # Always run CTC prefix DP in float32 to prevent float16 overflow on _LOGZERO / logaddexp.
        self.logp = logp.float().contiguous()  # (T, V)
        self.logp_blank = self.logp[:, blank].contiguous()  # (T,)
        self.input_length = int(self.logp.size(0))
        self.vocab_size = int(self.logp.size(1))
        self.blank = blank
        self.eos = eos
        self.ctc_blank_penalty = float(ctc_blank_penalty)
        self.device = self.logp.device
        self.dtype = self.logp.dtype
        self.logzero = _LOGZERO
        self._init_r_b = torch.cumsum(self.logp_blank, dim=0)  # (T,)

    def init_state(self) -> CTCState | None:
        return None

    def step_partial(
        self,
        last_tokens: torch.Tensor,
        output_length: int,
        scoring_ids: torch.Tensor | None,
        state: CTCState | None,
    ) -> tuple[torch.Tensor, CTCStepOutput]:
        """Compute local CTC prefix score deltas `(B, V)` and candidate states."""
        last_ids = last_tokens.to(self.device) if last_tokens.device != self.device else last_tokens
        b = last_ids.size(0)
        t_len = self.input_length

        if state is None:
            r_prev_n = torch.full((t_len, b), self.logzero, dtype=self.dtype, device=self.device)
            r_prev_b = self._init_r_b.unsqueeze(1).expand(t_len, b).contiguous()
            s_prev = torch.zeros(b, dtype=self.dtype, device=self.device)
        else:
            r_prev_n, r_prev_b, s_prev = state

        if scoring_ids is not None:
            sids = scoring_ids.to(self.device) if scoring_ids.device != self.device else scoring_ids
            snum = sids.size(1)
            # Gather frame log-probs for selected candidate tokens: (T, B, S)
            x_n = torch.index_select(self.logp, 1, sids.reshape(-1)).view(t_len, b, snum)
        else:
            sids = None
            snum = self.vocab_size
            x_n = self.logp.unsqueeze(1).expand(t_len, b, snum)

        # log(r_t^n(g) + r_t^b(g))
        r_sum = torch.logaddexp(r_prev_n, r_prev_b)  # (T, B)

        # Vectorized repeated-label masking (zero Python loops, no (B, V) idmap)
        if sids is not None:
            same_mask = sids == last_ids.unsqueeze(1)  # (B, S)
            log_phi = torch.where(
                same_mask.unsqueeze(0),
                r_prev_b.unsqueeze(2),
                r_sum.unsqueeze(2),
            )
        else:
            log_phi = r_sum.unsqueeze(2).expand(t_len, b, snum).clone()
            log_phi[:, torch.arange(b, device=self.device), last_ids] = r_prev_b

        r_n = torch.full((t_len, b, snum), self.logzero, dtype=self.dtype, device=self.device)
        r_b = torch.full((t_len, b, snum), self.logzero, dtype=self.dtype, device=self.device)
        if output_length == 0:
            r_n[0] = x_n[0]

        start = max(output_length, 1)
        if start < t_len:
            rn_prev = r_n[start - 1]
            rb_prev = r_b[start - 1]
            for t in range(start, t_len):
                rn_cur = torch.logaddexp(rn_prev, log_phi[t - 1]) + x_n[t]
                rb_cur = torch.logaddexp(rn_prev, rb_prev) + self.logp_blank[t]
                r_n[t] = rn_cur
                r_b[t] = rb_cur
                rn_prev = rn_cur
                rb_prev = rb_cur

        # Prefix log-probability log(psi)
        if start < t_len:
            terms = torch.cat(
                (log_phi[start - 1 : t_len - 1] + x_n[start:t_len], r_n[start - 1 : start]),
                dim=0,
            )
            log_psi_sub = torch.logsumexp(terms, dim=0)  # (B, S)
        else:
            ref_idx = min(start - 1, t_len - 1)
            log_psi_sub = r_n[ref_idx]

        if sids is not None:
            log_psi = torch.full(
                (b, self.vocab_size), self.logzero, dtype=self.dtype, device=self.device
            )
            log_psi.scatter_(1, sids, log_psi_sub)
        else:
            log_psi = log_psi_sub.clone()

        # EOS gets total end-of-sequence probability r_sum[T - 1]; blank is forbidden
        log_psi[:, self.eos] = r_sum[t_len - 1]
        log_psi[:, self.blank] = self.logzero

        local_scores = log_psi - s_prev.unsqueeze(1)
        return local_scores, CTCStepOutput(r_n, r_b, log_psi, sids)

    def select_state(
        self,
        step_out: CTCStepOutput,
        prev_hyp_ids: torch.Tensor,
        new_token_ids: torch.Tensor,
    ) -> CTCState:
        pidx = prev_hyp_ids.to(self.device) if prev_hyp_ids.device != self.device else prev_hyp_ids
        tids = new_token_ids.to(self.device) if new_token_ids.device != self.device else new_token_ids
        r_n, r_b, log_psi, sids = step_out

        s_new = log_psi[pidx, tids]  # (K,)
        if sids is not None:
            # Find position of each surviving token within its parent's pre-beam candidates
            matches = sids[pidx] == tids.unsqueeze(1)
            found = matches.any(dim=1)
            s_idx = matches.to(torch.int64).argmax(dim=1)
        else:
            found = None
            s_idx = tids
        r_n_new = r_n[:, pidx, s_idx].contiguous()  # (T, K)
        r_b_new = r_b[:, pidx, s_idx].contiguous()  # (T, K)
        if found is not None and not bool(found.all().item()):
            missing = ~found
            r_n_new[:, missing] = self.logzero
            r_b_new[:, missing] = self.logzero
        return CTCState(r_n_new, r_b_new, s_new)


class WeightedFullScorer:
    """Combines multiple full step scorers via log-linear or probability-space weights."""

    def __init__(
        self,
        scorers: Sequence[Any],
        weights: Sequence[float],
        *,
        prob_space: bool = False,
    ):
        if len(scorers) != len(weights) or not scorers:
            raise ValueError("scorers and weights must be non-empty and have the same length")
        self.scorers = list(scorers)
        self.weights = [float(w) for w in weights]
        self.prob_space = bool(prob_space)
        if self.prob_space:
            if any(w < 0.0 for w in self.weights) or sum(self.weights) <= 0.0:
                raise ValueError("prob_space=True requires non-negative weights with positive sum")
            w_sum = sum(self.weights)
            self._log_weights = [
                math.log(w / w_sum) if w > 0.0 else float("-inf") for w in self.weights
            ]

    def init_state(self) -> list[Any]:
        return [s.init_state() for s in self.scorers]

    def step(
        self, tokens: torch.Tensor, pos: int, state: list[Any]
    ) -> tuple[torch.Tensor, list[Any]]:
        if self.prob_space:
            terms: list[torch.Tensor] = []
            new_states = []
            ref_device = None
            ref_dtype = None
            for scorer, log_w, st in zip(self.scorers, self._log_weights, state):
                logp, nst = scorer.step(tokens, pos, st)
                new_states.append(nst)
                if log_w == float("-inf"):
                    continue
                if ref_device is None:
                    ref_device, ref_dtype = logp.device, logp.dtype
                elif logp.device != ref_device or logp.dtype != ref_dtype:
                    logp = logp.to(device=ref_device, dtype=ref_dtype)
                terms.append(logp + log_w)
            total = terms[0] if len(terms) == 1 else torch.logsumexp(torch.stack(terms, dim=0), dim=0)
            return total, new_states

        total = None
        new_states = []
        for scorer, w, st in zip(self.scorers, self.weights, state):
            logp, nst = scorer.step(tokens, pos, st)
            new_states.append(nst)
            if total is None:
                total = w * logp
            else:
                if logp.device != total.device or logp.dtype != total.dtype:
                    logp = logp.to(device=total.device, dtype=total.dtype)
                total = total + w * logp
        return total, new_states

    def select_state(
        self,
        state: list[Any],
        prev_hyp_ids: torch.Tensor,
        new_token_ids: torch.Tensor | None = None,
    ) -> list[Any]:
        return [
            scorer.select_state(st, prev_hyp_ids, new_token_ids)
            for scorer, st in zip(self.scorers, state)
        ]


def fast_decoder_log_probs(
    model: Any,
    enc: torch.Tensor,
    ys: Sequence[torch.Tensor],
    *,
    decoder: nn.Module | None = None,
    eos: int | None = None,
) -> torch.Tensor:
    """Fast batched decoder log-probabilities matching `Chaplin._decoder_log_probs(enc, ys)`.

    Precomputes cross-attention K/V once for `enc` `(T, D)` instead of `len(ys)` times,
    and runs both self-attention and cross-attention via `F.scaled_dot_product_attention`.
    """
    n = len(ys)
    if n == 0:
        return torch.empty(0, dtype=torch.float32)

    dec = decoder if decoder is not None else model.model.decoder
    eos_id = eos if eos is not None else model.eos
    device = enc.device

    eos_t = torch.tensor([eos_id], dtype=torch.long)
    y_tensors = [torch.as_tensor(y, dtype=torch.long) for y in ys]
    inp = pad_sequence(
        [torch.cat((eos_t, y)) for y in y_tensors], batch_first=True, padding_value=eos_id
    ).to(device)
    out = pad_sequence(
        [torch.cat((y, eos_t)) for y in y_tensors], batch_first=True, padding_value=-1
    ).to(device)

    cross_kv = precompute_cross_kv(dec, enc)
    seq_len = inp.size(1)

    x_full = dec.embed(inp)
    valid_mask = out >= 0
    n_valid = int(valid_mask.sum().item())

    # Mask-packed fast path: skips padded tail tokens in linear/cross-attn/FFN/output projections.
    if not torch.is_grad_enabled() and not dec.training and n_valid < int(0.85 * n * seq_len):
        d_model = x_full.size(-1)
        valid_idx = torch.nonzero(valid_mask.view(-1), as_tuple=False).view(-1)
        x = x_full.view(n * seq_len, d_model).index_select(0, valid_idx)
        seq_ids = (
            torch.arange(n, device=device)
            .unsqueeze(1)
            .expand(n, seq_len)
            .reshape(-1)
            .index_select(0, valid_idx)
        )
        targets = out.view(-1).index_select(0, valid_idx)

        buf_q = buf_k = buf_v = None

        for idx, layer in enumerate(dec.decoders):
            # 1. Causal Self-Attention (projections on M valid tokens only)
            residual = x
            x_norm = layer.norm1(x) if layer.normalize_before else x

            sa = layer.self_attn
            h, d_k = sa.h, sa.d_k
            q_v, k_v, v_v = sa.linear_q(x_norm), sa.linear_k(x_norm), sa.linear_v(x_norm)
            if buf_q is None or buf_q.dtype != q_v.dtype:
                buf_q = q_v.new_zeros((n * seq_len, d_model))
                buf_k = k_v.new_zeros((n * seq_len, d_model))
                buf_v = v_v.new_zeros((n * seq_len, d_model))
            buf_q.index_copy_(0, valid_idx, q_v)
            buf_k.index_copy_(0, valid_idx, k_v)
            buf_v.index_copy_(0, valid_idx, v_v)
            q = buf_q.view(n, seq_len, h, d_k).transpose(1, 2)
            k = buf_k.view(n, seq_len, h, d_k).transpose(1, 2)
            v = buf_v.view(n, seq_len, h, d_k).transpose(1, 2)
            sa_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            sa_out = (
                sa_out.transpose(1, 2)
                .contiguous()
                .view(n * seq_len, d_model)
                .index_select(0, valid_idx)
            )
            sa_out = sa.linear_out(sa_out)

            if layer.concat_after:
                x = residual + layer.concat_linear1(torch.cat((x_norm, sa_out), dim=-1))
            else:
                x = residual + sa_out
            if not layer.normalize_before:
                x = layer.norm1(x)

            # 2. Cross-Attention on M valid tokens only using precomputed (1, H, T, d_k) K/V
            residual = x
            x_norm = layer.norm2(x) if layer.normalize_before else x

            ca = layer.src_attn
            ch, cd_k = ca.h, ca.d_k
            mem_k, mem_v = cross_kv[idx]
            cq = ca.linear_q(x_norm).view(n_valid, ch, cd_k).transpose(0, 1).unsqueeze(0)
            ca_out = F.scaled_dot_product_attention(cq, mem_k, mem_v)
            ca_out = ca_out.squeeze(0).transpose(0, 1).reshape(n_valid, ch * cd_k)
            ca_out = ca.linear_out(ca_out)

            if layer.concat_after:
                x = residual + layer.concat_linear2(torch.cat((x_norm, ca_out), dim=-1))
            else:
                x = residual + ca_out
            if not layer.normalize_before:
                x = layer.norm2(x)

            # 3. Positionwise Feed-Forward on M valid tokens only
            residual = x
            x_norm = layer.norm3(x) if layer.normalize_before else x
            x = residual + layer.feed_forward(x_norm)
            if not layer.normalize_before:
                x = layer.norm3(x)

        if dec.normalize_before:
            x = dec.after_norm(x)
        logits = dec.output_layer(x)
        lp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return torch.zeros(n, dtype=lp.dtype, device=device).scatter_add_(0, seq_ids, lp).cpu()

    x = x_full
    for idx, layer in enumerate(dec.decoders):
        # 1. Causal Self-Attention via SDPA
        residual = x
        x_norm = layer.norm1(x) if layer.normalize_before else x

        sa = layer.self_attn
        h, d_k = sa.h, sa.d_k
        q = sa.linear_q(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        k = sa.linear_k(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        v = sa.linear_v(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        drop_p = sa.dropout.p if layer.training else 0.0
        sa_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        sa_out = sa_out.transpose(1, 2).contiguous().view(n, seq_len, h * d_k)
        sa_out = sa.linear_out(sa_out)

        if layer.concat_after:
            x = residual + layer.concat_linear1(torch.cat((x_norm, sa_out), dim=-1))
        else:
            x = residual + (layer.dropout(sa_out) if layer.training else sa_out)
        if not layer.normalize_before:
            x = layer.norm1(x)

        # 2. Cross-Attention reusing precomputed (1, H, T, d_k) K/V across all N * seq_len queries
        residual = x
        x_norm = layer.norm2(x) if layer.normalize_before else x

        ca = layer.src_attn
        ch, cd_k = ca.h, ca.d_k
        mem_k, mem_v = cross_kv[idx]
        cq = (
            ca.linear_q(x_norm)
            .view(n, seq_len, ch, cd_k)
            .permute(2, 0, 1, 3)
            .reshape(1, ch, n * seq_len, cd_k)
        )
        ca_drop_p = ca.dropout.p if layer.training else 0.0
        ca_out = F.scaled_dot_product_attention(cq, mem_k, mem_v, dropout_p=ca_drop_p)
        ca_out = ca_out.view(ch, n, seq_len, cd_k).permute(1, 2, 0, 3).reshape(n, seq_len, ch * cd_k)
        ca_out = ca.linear_out(ca_out)

        if layer.concat_after:
            x = residual + layer.concat_linear2(torch.cat((x_norm, ca_out), dim=-1))
        else:
            x = residual + (layer.dropout(ca_out) if layer.training else ca_out)
        if not layer.normalize_before:
            x = layer.norm2(x)

        # 3. Positionwise Feed-Forward
        residual = x
        x_norm = layer.norm3(x) if layer.normalize_before else x
        ff_out = layer.feed_forward(x_norm)
        x = residual + (layer.dropout(ff_out) if layer.training else ff_out)
        if not layer.normalize_before:
            x = layer.norm3(x)

    if dec.normalize_before:
        x = dec.after_norm(x)
    logits = dec.output_layer(x)
    lp = logits.log_softmax(-1).gather(-1, out.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * (out >= 0)).sum(1).cpu()


def fast_ilm_log_probs(
    model: Any,
    ys: Sequence[torch.Tensor],
    *,
    decoder: nn.Module | None = None,
    eos: int | None = None,
) -> torch.Tensor:
    """Batched Internal Language Model log-probabilities `log P_ILM(y, <eos> | <sos>)`.

    Mirrors `fast_decoder_log_probs()` and `FastILMScorer`, bypassing each decoder layer's
    cross-attention sublayer completely (`c_u = 0`) for fast closed-set / N-best ILM rescoring.
    """
    n = len(ys)
    if n == 0:
        return torch.empty(0, dtype=torch.float32)

    dec = decoder if decoder is not None else model.model.decoder
    eos_id = eos if eos is not None else model.eos
    device = next(dec.parameters()).device

    eos_t = torch.tensor([eos_id], dtype=torch.long)
    y_tensors = [torch.as_tensor(y, dtype=torch.long) for y in ys]
    inp = pad_sequence(
        [torch.cat((eos_t, y)) for y in y_tensors], batch_first=True, padding_value=eos_id
    ).to(device)
    out = pad_sequence(
        [torch.cat((y, eos_t)) for y in y_tensors], batch_first=True, padding_value=-1
    ).to(device)

    seq_len = inp.size(1)
    x_full = dec.embed(inp)
    valid_mask = out >= 0
    n_valid = int(valid_mask.sum().item())

    if not torch.is_grad_enabled() and not dec.training and n_valid < int(0.85 * n * seq_len):
        d_model = x_full.size(-1)
        valid_idx = torch.nonzero(valid_mask.view(-1), as_tuple=False).view(-1)
        x = x_full.view(n * seq_len, d_model).index_select(0, valid_idx)
        seq_ids = (
            torch.arange(n, device=device)
            .unsqueeze(1)
            .expand(n, seq_len)
            .reshape(-1)
            .index_select(0, valid_idx)
        )
        targets = out.view(-1).index_select(0, valid_idx)

        buf_q = buf_k = buf_v = None

        for layer in dec.decoders:
            residual = x
            x_norm = layer.norm1(x) if layer.normalize_before else x

            sa = layer.self_attn
            h, d_k = sa.h, sa.d_k
            q_v, k_v, v_v = sa.linear_q(x_norm), sa.linear_k(x_norm), sa.linear_v(x_norm)
            if buf_q is None or buf_q.dtype != q_v.dtype:
                buf_q = q_v.new_zeros((n * seq_len, d_model))
                buf_k = k_v.new_zeros((n * seq_len, d_model))
                buf_v = v_v.new_zeros((n * seq_len, d_model))
            buf_q.index_copy_(0, valid_idx, q_v)
            buf_k.index_copy_(0, valid_idx, k_v)
            buf_v.index_copy_(0, valid_idx, v_v)
            q = buf_q.view(n, seq_len, h, d_k).transpose(1, 2)
            k = buf_k.view(n, seq_len, h, d_k).transpose(1, 2)
            v = buf_v.view(n, seq_len, h, d_k).transpose(1, 2)
            sa_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            sa_out = (
                sa_out.transpose(1, 2)
                .contiguous()
                .view(n * seq_len, d_model)
                .index_select(0, valid_idx)
            )
            sa_out = sa.linear_out(sa_out)

            if layer.concat_after:
                x = residual + layer.concat_linear1(torch.cat((x_norm, sa_out), dim=-1))
            else:
                x = residual + sa_out
            if not layer.normalize_before:
                x = layer.norm1(x)

            # Cross-Attention bypassed completely (c_u = 0)

            residual = x
            x_norm = layer.norm3(x) if layer.normalize_before else x
            x = residual + layer.feed_forward(x_norm)
            if not layer.normalize_before:
                x = layer.norm3(x)

        if dec.normalize_before:
            x = dec.after_norm(x)
        logits = dec.output_layer(x)
        lp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return torch.zeros(n, dtype=lp.dtype, device=device).scatter_add_(0, seq_ids, lp).cpu()

    x = x_full
    for layer in dec.decoders:
        residual = x
        x_norm = layer.norm1(x) if layer.normalize_before else x

        sa = layer.self_attn
        h, d_k = sa.h, sa.d_k
        q = sa.linear_q(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        k = sa.linear_k(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        v = sa.linear_v(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        drop_p = sa.dropout.p if layer.training else 0.0
        sa_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        sa_out = sa_out.transpose(1, 2).contiguous().view(n, seq_len, h * d_k)
        sa_out = sa.linear_out(sa_out)

        if layer.concat_after:
            x = residual + layer.concat_linear1(torch.cat((x_norm, sa_out), dim=-1))
        else:
            x = residual + (layer.dropout(sa_out) if layer.training else sa_out)
        if not layer.normalize_before:
            x = layer.norm1(x)

        # Cross-Attention bypassed completely (c_u = 0)

        residual = x
        x_norm = layer.norm3(x) if layer.normalize_before else x
        ff_out = layer.feed_forward(x_norm)
        x = residual + (layer.dropout(ff_out) if layer.training else ff_out)
        if not layer.normalize_before:
            x = layer.norm3(x)

    if dec.normalize_before:
        x = dec.after_norm(x)
    logits = dec.output_layer(x)
    lp = logits.log_softmax(-1).gather(-1, out.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * (out >= 0)).sum(1).cpu()


@torch.no_grad()
def fast_lm_log_probs(
    lm: nn.Module, ys: Sequence[torch.Tensor], eos: int
) -> torch.Tensor:
    """Batched TransformerLM log P(y, <eos> | <sos>) for token sequences in one forward pass."""
    n = len(ys)
    if n == 0:
        return torch.empty(0, dtype=torch.float32)

    device = next(lm.parameters()).device
    eos_t = torch.tensor([eos], dtype=torch.long)
    y_tensors = [torch.as_tensor(y, dtype=torch.long) for y in ys]

    # Pad inp with eos (non-zero) so causal attention on padded tail never produces NaN;
    # valid positions 0..L_i-1 only attend to 0..t <= L_i-1 (never to padded positions).
    inp = pad_sequence(
        [torch.cat((eos_t, y)) for y in y_tensors], batch_first=True, padding_value=eos
    ).to(device)
    out = pad_sequence(
        [torch.cat((y, eos_t)) for y in y_tensors], batch_first=True, padding_value=-1
    ).to(device)

    seq_len = inp.size(1)
    has_zero = bool((inp == 0).any().item())
    if has_zero:
        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        attn_mask = (inp != 0).view(n, 1, 1, seq_len) & causal.view(1, 1, seq_len, seq_len)
        use_causal = False
    else:
        attn_mask = None
        use_causal = True

    emb = lm.embed(inp)
    if lm.embed_drop is not None:
        emb = lm.embed_drop(emb)
    x_full = lm.encoder.embed(emb)

    valid_mask = out >= 0
    n_valid = int(valid_mask.sum().item())
    if not has_zero and not lm.training and n_valid < int(0.85 * n * seq_len):
        d_model = x_full.size(-1)
        valid_idx = torch.nonzero(valid_mask.view(-1), as_tuple=False).view(-1)
        x = x_full.view(n * seq_len, d_model).index_select(0, valid_idx)
        seq_ids = (
            torch.arange(n, device=device)
            .unsqueeze(1)
            .expand(n, seq_len)
            .reshape(-1)
            .index_select(0, valid_idx)
        )
        targets = out.view(-1).index_select(0, valid_idx)

        buf_q = buf_k = buf_v = None

        for layer in lm.encoder.encoders:
            if getattr(layer, "macaron_style", False):
                residual = x
                x_m = layer.norm_ff_macaron(x) if layer.normalize_before else x
                x = residual + layer.ff_scale * layer.feed_forward_macaron(x_m)
                if not layer.normalize_before:
                    x = layer.norm_ff_macaron(x)

            residual = x
            x_norm = layer.norm_mha(x) if layer.normalize_before else x
            sa = layer.self_attn
            h, d_k = sa.h, sa.d_k
            q_v, k_v, v_v = sa.linear_q(x_norm), sa.linear_k(x_norm), sa.linear_v(x_norm)
            if buf_q is None or buf_q.dtype != q_v.dtype:
                buf_q = q_v.new_zeros((n * seq_len, d_model))
                buf_k = k_v.new_zeros((n * seq_len, d_model))
                buf_v = v_v.new_zeros((n * seq_len, d_model))
            buf_q.index_copy_(0, valid_idx, q_v)
            buf_k.index_copy_(0, valid_idx, k_v)
            buf_v.index_copy_(0, valid_idx, v_v)
            q = buf_q.view(n, seq_len, h, d_k).transpose(1, 2)
            k = buf_k.view(n, seq_len, h, d_k).transpose(1, 2)
            v = buf_v.view(n, seq_len, h, d_k).transpose(1, 2)
            sa_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            sa_out = (
                sa_out.transpose(1, 2)
                .contiguous()
                .view(n * seq_len, d_model)
                .index_select(0, valid_idx)
            )
            sa_out = sa.linear_out(sa_out)
            if layer.concat_after:
                x = residual + layer.concat_linear(torch.cat((x_norm, sa_out), dim=-1))
            else:
                x = residual + sa_out
            if not layer.normalize_before:
                x = layer.norm_mha(x)

            residual = x
            x_norm = layer.norm_ff(x) if layer.normalize_before else x
            x = residual + layer.ff_scale * layer.feed_forward(x_norm)
            if not layer.normalize_before:
                x = layer.norm_ff(x)

        if lm.encoder.normalize_before:
            x = lm.encoder.after_norm(x)
        logits = lm.decoder(x)
        lp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return torch.zeros(n, dtype=lp.dtype, device=device).scatter_add_(0, seq_ids, lp).cpu()

    x = x_full
    for layer in lm.encoder.encoders:
        if getattr(layer, "macaron_style", False):
            residual = x
            x_m = layer.norm_ff_macaron(x) if layer.normalize_before else x
            ff_m = layer.feed_forward_macaron(x_m)
            x = residual + layer.ff_scale * (layer.dropout(ff_m) if layer.training else ff_m)
            if not layer.normalize_before:
                x = layer.norm_ff_macaron(x)

        residual = x
        x_norm = layer.norm_mha(x) if layer.normalize_before else x

        sa = layer.self_attn
        h, d_k = sa.h, sa.d_k
        q = sa.linear_q(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        k = sa.linear_k(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        v = sa.linear_v(x_norm).view(n, seq_len, h, d_k).transpose(1, 2)
        sa_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=use_causal
        )
        sa_out = sa_out.transpose(1, 2).contiguous().view(n, seq_len, h * d_k)
        sa_out = sa.linear_out(sa_out)

        if layer.concat_after:
            x = residual + layer.concat_linear(torch.cat((x_norm, sa_out), dim=-1))
        else:
            x = residual + (layer.dropout(sa_out) if layer.training else sa_out)
        if not layer.normalize_before:
            x = layer.norm_mha(x)

        residual = x
        x_norm = layer.norm_ff(x) if layer.normalize_before else x
        ff_out = layer.feed_forward(x_norm)
        x = residual + layer.ff_scale * (layer.dropout(ff_out) if layer.training else ff_out)
        if not layer.normalize_before:
            x = layer.norm_ff(x)

    if lm.encoder.normalize_before:
        x = lm.encoder.after_norm(x)
    logits = lm.decoder(x)
    lp = logits.log_softmax(-1).gather(-1, out.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * (out >= 0)).sum(1).cpu()


@torch.no_grad()
def lm_log_probs(
    model: Any, texts: Sequence[str], *, lm: nn.Module | None = None
) -> torch.Tensor:
    """Batched TransformerLM log-probabilities for candidate texts on CPU.

    Returns zeros of shape `(len(texts),)` if the model has no LM (e.g. AutoAvsr).
    """
    if len(texts) == 0:
        return torch.empty(0, dtype=torch.float32)
    lm_mod = lm if lm is not None else _get_lm(model)
    if lm_mod is None:
        return torch.zeros(len(texts), dtype=torch.float32)
    ys = [torch.tensor(model.tokenize(t), dtype=torch.long) for t in texts]
    return fast_lm_log_probs(lm_mod, ys, model.eos)


def _end_detect(
    ended_hyps: list[FastHypothesis], i: int, m_steps: int = 3, d_end: float = -10.0
) -> bool:
    """ESPnet end_detect (Watanabe et al. Eq. 50) without tensor-to-list serialization."""
    if not ended_hyps:
        return False
    best_score = max(h.score for h in ended_hyps)
    count = 0
    for m in range(m_steps):
        hyp_len = i - m
        same_len_best = None
        for h in ended_hyps:
            if len(h.yseq) == hyp_len:
                if same_len_best is None or h.score > same_len_best:
                    same_len_best = h.score
        if same_len_best is not None and (same_len_best - best_score) < d_end:
            count += 1
    return count == m_steps


@torch.no_grad()
def run_beam_search(
    full_scorers: dict[str, Any],
    part_scorers: dict[str, Any],
    weights: dict[str, float],
    *,
    vocab_size: int,
    sos: int,
    eos: int,
    maxlen: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    beam_size: int = 40,
    pre_beam_ratio: float = 1.5,
    pre_beam_score_key: str | None = "decoder",
    length_bonus: float = 0.0,
    maxlenratio: float = 0.0,
    return_nbest: int | None = 5,
    exact_early_stop: bool = True,
    eos_threshold: float = 0.0,
) -> list[FastHypothesis]:
    """Batched beam search engine over composable incremental step scorers."""
    device = torch.device(device)
    active_full = {k: s for k, s in full_scorers.items() if s is not None and weights.get(k, 0.0) != 0.0}
    active_part = {k: s for k, s in part_scorers.items() if s is not None and weights.get(k, 0.0) != 0.0}

    pre_beam_size = int(pre_beam_ratio * beam_size)
    if eos_threshold > 0.0:
        pre_beam_size = min(vocab_size, max(pre_beam_size, beam_size + 2))
    if (
        pre_beam_score_key is not None
        and pre_beam_score_key != "full"
        and pre_beam_score_key not in active_full
    ):
        raise KeyError(f"{pre_beam_score_key!r} is not found in active full scorers {list(active_full)}")
    do_pre_beam = (
        pre_beam_score_key is not None
        and pre_beam_size < vocab_size
        and len(active_part) > 0
    )

    # Exact early stopping is valid whenever every step contribution is <= 0
    can_exact_stop = (
        exact_early_stop
        and length_bonus <= 0.0
        and all(weights.get(k, 0.0) >= 0.0 for k in (*active_full, *active_part))
    )
    stop_k = max(beam_size, return_nbest or beam_size)

    # Initial single hypothesis [<sos>]
    yseq = torch.tensor([[sos]], dtype=torch.long, device=device)
    running_score = torch.zeros(1, dtype=dtype, device=device)
    all_score_keys = list(active_full.keys()) + list(active_part.keys())
    if length_bonus != 0.0:
        all_score_keys.append("length_bonus")
    running_comp: dict[str, torch.Tensor] = {
        k: torch.zeros(1, dtype=dtype, device=device) for k in all_score_keys
    }
    full_states = {k: s.init_state() for k, s in active_full.items()}
    part_states = {k: s.init_state() for k, s in active_part.items()}

    ended_hyps: list[FastHypothesis] = []
    ended_scores: list[float] = []

    for i in range(maxlen):
        n_batch = yseq.size(0)
        last_tokens = yseq[:, -1]

        weighted_scores = torch.zeros((n_batch, vocab_size), dtype=dtype, device=device)
        step_full_scores: dict[str, torch.Tensor] = {}
        step_full_states: dict[str, Any] = {}

        for k, scorer in active_full.items():
            sc, st = scorer.step(last_tokens, i, full_states[k])
            if sc.device != device or sc.dtype != dtype:
                sc = sc.to(device=device, dtype=dtype)
            step_full_scores[k] = sc
            step_full_states[k] = st
            weighted_scores = weighted_scores + weights[k] * sc

        if length_bonus != 0.0:
            weighted_scores = weighted_scores + length_bonus

        part_ids: torch.Tensor | None = None
        if do_pre_beam:
            pre_scores = (
                weighted_scores
                if pre_beam_score_key == "full"
                else step_full_scores[pre_beam_score_key]
            )
            part_ids = torch.topk(pre_scores, pre_beam_size, dim=-1)[1]

        step_part_scores: dict[str, torch.Tensor] = {}
        step_part_states: dict[str, Any] = {}
        for k, scorer in active_part.items():
            sc, st = scorer.step_partial(last_tokens, i, part_ids, part_states[k])
            if sc.device != device or sc.dtype != dtype:
                sc = sc.to(device=device, dtype=dtype)
            step_part_scores[k] = sc
            step_part_states[k] = st
            weighted_scores = weighted_scores + weights[k] * sc

        if part_ids is not None:
            # Pruned tokens outside part_ids (other than eos) have no valid partial state and must not enter top-K.
            allowed_mask = torch.zeros((n_batch, vocab_size), dtype=torch.bool, device=device)
            allowed_mask.scatter_(1, part_ids, True)
            allowed_mask[:, eos] = True
            weighted_scores = weighted_scores.masked_fill(~allowed_mask, float("-inf"))

        if eos_threshold > 0.0 and i < maxlen - 1:
            # Chorowski & Jaitly (2017) / SpeechBrain probability-space EOS threshold:
            # suppress <eos> unless eos_score >= max_non_eos_score + log(eos_threshold).
            eos_scores = weighted_scores[:, eos]
            non_eos = weighted_scores.clone()
            non_eos[:, eos] = float("-inf")
            max_non_eos = non_eos.max(dim=-1).values
            suppress_eos = eos_scores < (max_non_eos + math.log(eos_threshold))
            if bool(suppress_eos.any().item()):
                weighted_scores = weighted_scores.clone()
                weighted_scores[suppress_eos, eos] = float("-inf")

        weighted_scores = weighted_scores + running_score.unsqueeze(1)

        # Global top-K across (n_batch * vocab_size)
        k_top = min(beam_size, weighted_scores.numel())
        top_scores, top_ids = weighted_scores.view(-1).topk(k_top)
        prev_hyp_ids = torch.div(top_ids, vocab_size, rounding_mode="trunc")
        new_token_ids = top_ids % vocab_size

        next_yseq = torch.cat((yseq.index_select(0, prev_hyp_ids), new_token_ids.unsqueeze(1)), dim=1)

        # Compute updated component scores for the selected top-K hypotheses
        next_comp: dict[str, torch.Tensor] = {}
        for k in active_full:
            next_comp[k] = running_comp[k][prev_hyp_ids] + step_full_scores[k][prev_hyp_ids, new_token_ids]
        for k in active_part:
            next_comp[k] = running_comp[k][prev_hyp_ids] + step_part_scores[k][prev_hyp_ids, new_token_ids]
        if length_bonus != 0.0:
            next_comp["length_bonus"] = running_comp["length_bonus"][prev_hyp_ids] + 1.0

        is_eos = new_token_ids == eos
        if i == maxlen - 1:
            # Force all remaining hypotheses to end on the final iteration
            for b in range(k_top):
                seq_b = next_yseq[b]
                if not bool(is_eos[b].item()):
                    seq_b = torch.cat((seq_b, torch.tensor([eos], dtype=torch.long, device=device)))
                sc_b = float(top_scores[b].item())
                ended_hyps.append(
                    FastHypothesis(
                        yseq=seq_b,
                        score=sc_b,
                        scores={k: float(v[b].item()) for k, v in next_comp.items()},
                    )
                )
                ended_scores.append(sc_b)
            break

        if bool(is_eos.any().item()):
            ended_idx = torch.nonzero(is_eos, as_tuple=False).view(-1)
            for b_t in ended_idx.tolist():
                sc_b = float(top_scores[b_t].item())
                if eos_threshold > 0.0 and sc_b == float("-inf"):
                    continue
                ended_hyps.append(
                    FastHypothesis(
                        yseq=next_yseq[b_t],
                        score=sc_b,
                        scores={k: float(v[b_t].item()) for k, v in next_comp.items()},
                    )
                )
                ended_scores.append(sc_b)

        alive_idx = torch.nonzero(~is_eos, as_tuple=False).view(-1)
        if alive_idx.numel() == 0:
            break

        # Exact early stopping check (top_scores is sorted descending, so alive_idx[0] is max running)
        if can_exact_stop and len(ended_scores) >= stop_k:
            best_running = float(top_scores[alive_idx[0]].item())
            ended_scores.sort(reverse=True)
            if ended_scores[stop_k - 1] > best_running + 1e-4:
                break

        # ESPnet end_detect fallback when maxlenratio == 0.0
        if maxlenratio == 0.0 and _end_detect(ended_hyps, i):
            break

        # Reorder states ONLY for surviving hypotheses
        surv_prev = prev_hyp_ids.index_select(0, alive_idx)
        surv_tok = new_token_ids.index_select(0, alive_idx)
        yseq = next_yseq.index_select(0, alive_idx)
        running_score = top_scores.index_select(0, alive_idx)
        running_comp = {k: v.index_select(0, alive_idx) for k, v in next_comp.items()}
        full_states = {
            k: scorer.select_state(step_full_states[k], surv_prev, surv_tok)
            for k, scorer in active_full.items()
        }
        part_states = {
            k: scorer.select_state(step_part_states[k], surv_prev, surv_tok)
            for k, scorer in active_part.items()
        }

    ended_hyps.sort(key=lambda h: h.score, reverse=True)
    if return_nbest is not None:
        return ended_hyps[:return_nbest]
    return ended_hyps


def _resolve_maxlen(t_len: int, maxlenratio: float) -> int:
    if maxlenratio == 0.0:
        return t_len
    if maxlenratio < 0.0:
        return -int(maxlenratio)
    return max(1, int(maxlenratio * t_len))


@torch.no_grad()
def fast_beam_search(
    model: Any,
    enc: torch.Tensor,
    beam_size: int = 40,
    ctc_weight: float = 0.1,
    lm_weight: float | None = None,
    length_bonus: float = 0.0,
    pre_beam_score_key: str | None = "decoder",
    return_nbest: int | None = 5,
    *,
    maxlenratio: float = 0.0,
    pre_beam_ratio: float = 1.5,
    lm: nn.Module | None = None,
    exact_early_stop: bool = True,
    ctc_blank_penalty: float = 0.0,
    eos_threshold: float = 0.0,
    ilm_weight: float = 0.0,
) -> list[FastHypothesis]:
    """Fast exact equivalent of ESPnet's `BatchBeamSearch` for Chaplin / AutoAvsr models."""
    if int(enc.shape[0]) == 0:
        return []
    lm_w = model.lm_weight if lm_weight is None else lm_weight
    lm_mod = lm if lm is not None else (_get_lm(model) if lm_w != 0.0 else None)

    full_scorers: dict[str, Any] = {"decoder": FastDecoderScorer(model.model.decoder, enc)}
    if lm_mod is not None and lm_w != 0.0:
        full_scorers["lm"] = FastLMScorer(lm_mod)
    if ilm_weight != 0.0:
        full_scorers["ilm"] = FastILMScorer(model.model.decoder)

    part_scorers: dict[str, Any] = {}
    if ctc_weight != 0.0 and getattr(model.model, "ctc", None) is not None:
        part_scorers["ctc"] = FastCTCScorer(
            model.model.ctc,
            enc,
            blank=0,
            eos=model.eos,
            ctc_blank_penalty=ctc_blank_penalty,
        )

    weights = {
        "decoder": 1.0 - ctc_weight,
        "ctc": ctc_weight,
        "lm": lm_w if "lm" in full_scorers else 0.0,
    }
    if ilm_weight != 0.0:
        weights["ilm"] = -float(ilm_weight)
    maxlen = _resolve_maxlen(int(enc.shape[0]), maxlenratio)

    return run_beam_search(
        full_scorers,
        part_scorers,
        weights,
        vocab_size=len(model.tokens),
        sos=model.eos,
        eos=model.eos,
        maxlen=maxlen,
        device=enc.device,
        dtype=enc.dtype,
        beam_size=beam_size,
        pre_beam_ratio=pre_beam_ratio,
        pre_beam_score_key=pre_beam_score_key,
        length_bonus=length_bonus,
        maxlenratio=maxlenratio,
        return_nbest=return_nbest,
        exact_early_stop=exact_early_stop,
        eos_threshold=eos_threshold,
    )


@torch.no_grad()
def fast_dual_beam_search(
    models_and_encs: Sequence[tuple[Any, torch.Tensor] | tuple[Any, torch.Tensor, float]],
    *,
    beam_size: int = 40,
    ctc_weight: float = 0.1,
    lm_weight: float | None = None,
    length_bonus: float = 0.0,
    pre_beam_score_key: str | None = "decoder",
    return_nbest: int | None = 5,
    maxlenratio: float = 0.0,
    pre_beam_ratio: float = 1.5,
    lm: nn.Module | None = None,
    exact_early_stop: bool = True,
    ctc_blank_penalty: float = 0.0,
    eos_threshold: float = 0.0,
    ilm_weight: float = 0.0,
    prob_space: bool = False,
    ctc_prob_space: bool | None = None,
) -> list[FastHypothesis]:
    """Synchronous token-level multi-model / TTA beam search.

    Args:
        models_and_encs: Sequence of `(model, enc)` (equal weights) or `(model, enc, weight)`.
            Works for horizontal-flip TTA (same model with two encodings) or any in-process
            ensemble sharing the same vocabulary.
        prob_space: When True, combine decoder (and multi-model ILM) views as a
            probability-space Mixture-of-Experts `logsumexp(log(w_m) + log_p_m)` instead of
            log-linear `sum(w_m * log_p_m)`.
        ctc_prob_space: Whether to average CTC frame log-probs in probability space when all
            CTC encodings share identical length `T`. Defaults to `prob_space` when `None`.
    """
    if not models_and_encs:
        raise ValueError("models_and_encs must be non-empty")

    normalized: list[tuple[Any, torch.Tensor, float]] = []
    default_w = 1.0 / len(models_and_encs)
    for item in models_and_encs:
        if len(item) == 2:
            m, e = item
            normalized.append((m, e, default_w))
        elif len(item) == 3:
            m, e, w = item
            normalized.append((m, e, float(w)))
        else:
            raise ValueError("Each item must be (model, enc) or (model, enc, weight)")

    if any(int(e.shape[0]) == 0 for _, e, _ in normalized):
        return []
    if prob_space:
        total_w = sum(w for _, _, w in normalized)
        if any(w < 0.0 for _, _, w in normalized) or total_w <= 0.0:
            raise ValueError("prob_space=True requires non-negative weights with positive sum")
        normalized = [(m, e, w / total_w) for m, e, w in normalized]

    lead_model, lead_enc, _ = normalized[0]
    lm_w = lead_model.lm_weight if lm_weight is None else lm_weight
    lm_mod = lm
    if lm_mod is None and lm_w != 0.0:
        for m, _, _ in normalized:
            lm_mod = _get_lm(m)
            if lm_mod is not None:
                break

    dec_scorers = [FastDecoderScorer(m.model.decoder, e) for m, e, _ in normalized]
    dec_weights = [w for _, _, w in normalized]
    full_scorers: dict[str, Any] = {
        "decoder": (
            dec_scorers[0]
            if len(dec_scorers) == 1 and dec_weights[0] == 1.0
            else WeightedFullScorer(dec_scorers, dec_weights, prob_space=prob_space)
        )
    }
    if lm_mod is not None and lm_w != 0.0:
        full_scorers["lm"] = FastLMScorer(lm_mod)

    weights: dict[str, float] = {
        "decoder": 1.0 - ctc_weight,
        "lm": lm_w if "lm" in full_scorers else 0.0,
    }
    if ilm_weight != 0.0:
        # Deduplicate identical decoders (e.g. horizontal-flip TTA) so ILM runs once per unique decoder.
        unique_decoders: dict[int, tuple[nn.Module, float]] = {}
        for m, _, w in normalized:
            dec_mod = m.model.decoder
            dec_id = id(dec_mod)
            if dec_id in unique_decoders:
                prev_dec, prev_w = unique_decoders[dec_id]
                unique_decoders[dec_id] = (prev_dec, prev_w + w)
            else:
                unique_decoders[dec_id] = (dec_mod, w)
        ilm_entries = list(unique_decoders.values())
        if len(ilm_entries) == 1 and (prob_space or abs(ilm_entries[0][1] - 1.0) < 1e-12):
            full_scorers["ilm"] = FastILMScorer(ilm_entries[0][0])
        else:
            full_scorers["ilm"] = WeightedFullScorer(
                [FastILMScorer(d) for d, _ in ilm_entries],
                [w for _, w in ilm_entries],
                prob_space=prob_space,
            )
        weights["ilm"] = -float(ilm_weight)

    part_scorers: dict[str, Any] = {}
    use_ctc_prob_space = prob_space if ctc_prob_space is None else bool(ctc_prob_space)
    if ctc_weight != 0.0:
        ctc_items = [
            (idx, m, e, w)
            for idx, (m, e, w) in enumerate(normalized)
            if getattr(m.model, "ctc", None) is not None and w != 0.0
        ]
        same_t = len(ctc_items) > 1 and len({int(e.shape[0]) for _, _, e, _ in ctc_items}) == 1
        if use_ctc_prob_space and same_t:
            if any(w < 0.0 for _, _, _, w in ctc_items) or sum(w for _, _, _, w in ctc_items) <= 0.0:
                raise ValueError("ctc_prob_space=True requires non-negative weights with positive sum")
            w_sum = sum(w for _, _, _, w in ctc_items)
            ctc_terms: list[torch.Tensor] = []
            for _, m, e, w in ctc_items:
                lp = m.model.ctc.log_softmax(e.unsqueeze(0)).squeeze(0)
                if lp.device != lead_enc.device or lp.dtype != lead_enc.dtype:
                    lp = lp.to(device=lead_enc.device, dtype=lead_enc.dtype)
                ctc_terms.append(lp + math.log(w / w_sum))
            combined_ctc_logp = torch.logsumexp(torch.stack(ctc_terms, dim=0), dim=0)
            part_scorers["ctc"] = FastCTCScorer(
                combined_ctc_logp,
                blank=0,
                eos=lead_model.eos,
                ctc_blank_penalty=ctc_blank_penalty,
            )
            weights["ctc"] = ctc_weight * w_sum
        else:
            for idx, m, e, w in ctc_items:
                key = f"ctc_{idx}"
                part_scorers[key] = FastCTCScorer(
                    m.model.ctc,
                    e,
                    blank=0,
                    eos=lead_model.eos,
                    ctc_blank_penalty=ctc_blank_penalty,
                )
                weights[key] = ctc_weight * w

    max_t = max(int(e.shape[0]) for _, e, _ in normalized)
    maxlen = _resolve_maxlen(max_t, maxlenratio)

    return run_beam_search(
        full_scorers,
        part_scorers,
        weights,
        vocab_size=len(lead_model.tokens),
        sos=lead_model.eos,
        eos=lead_model.eos,
        maxlen=maxlen,
        device=lead_enc.device,
        dtype=lead_enc.dtype,
        beam_size=beam_size,
        pre_beam_ratio=pre_beam_ratio,
        pre_beam_score_key=pre_beam_score_key,
        length_bonus=length_bonus,
        maxlenratio=maxlenratio,
        return_nbest=return_nbest,
        exact_early_stop=exact_early_stop,
        eos_threshold=eos_threshold,
    )


def _mbr_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def _word_edit_distance(ref: list[str], hyp: list[str]) -> int:
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def _logsumexp_floats(vals: Sequence[float]) -> float:
    if len(vals) == 1:
        return float(vals[0])
    m = max(vals)
    if m == float("-inf"):
        return float("-inf")
    return m + math.log(sum(math.exp(v - m) for v in vals))


def mbr_decode(
    nbest: Sequence[tuple[str, float]],
    *,
    temp: float = 1.0,
    len_alpha: float = 0.0,
) -> str:
    """Minimum Bayes Risk (MBR) decoding over an N-best list of `(text, log_score)` pairs.

    Deduplicates identical candidate texts by logsumexp-ing their scores, applies optional
    length normalization `s / max(1, len(words(t)))**len_alpha`, computes softmax posterior
    `q_tau` at temperature `temp`, and returns the candidate minimizing expected word edit
    distance `sum_j q_j * edit_distance(words(h_i), words(h_j))`.
    """
    if temp <= 0.0:
        raise ValueError(f"temp must be > 0, got {temp}")
    if not nbest:
        return ""

    # 1. Deduplicate candidate texts preserving first-seen order (logsumexp duplicate scores)
    grouped: dict[str, list[float]] = {}
    for text, score in nbest:
        grouped.setdefault(text, []).append(float(score))

    candidates = list(grouped.keys())
    if len(candidates) == 1:
        return candidates[0]

    word_lists = [_mbr_words(t) for t in candidates]
    raw_scores = [_logsumexp_floats(grouped[t]) for t in candidates]

    # 2. Optional length normalization
    if len_alpha != 0.0:
        norm_scores = [
            s / (max(1, len(w)) ** len_alpha) for s, w in zip(raw_scores, word_lists)
        ]
    else:
        norm_scores = raw_scores

    # 3. Softmax posterior q_tau at temperature temp
    scaled = [s / temp for s in norm_scores]
    max_s = max(scaled)
    if max_s == float("-inf"):
        q = [1.0 / len(candidates)] * len(candidates)
    else:
        exps = [math.exp(s - max_s) for s in scaled]
        z = sum(exps)
        q = [e / z for e in exps]

    # 4. Expected word edit distance sum_j q_j * edits(h_i, h_j)
    n = len(candidates)
    risks = [0.0] * n
    for i in range(n):
        wi = word_lists[i]
        qi = q[i]
        for j in range(i + 1, n):
            d = _word_edit_distance(wi, word_lists[j])
            if d:
                risks[i] += q[j] * d
                risks[j] += qi * d

    best_idx = min(range(n), key=lambda i: (risks[i], -q[i]))
    return candidates[best_idx]
