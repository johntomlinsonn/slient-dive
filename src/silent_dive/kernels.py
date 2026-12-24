"""Runtime kernel patches and true variable-length batched training for Chaplin & Auto-AVSR.

Provides:
- `patch_model_kernels(model_obj)`: idempotent runtime patch for both `Chaplin` and `AutoAvsr`
  (and raw ESPnet `E2E` modules) fixing:
    1. `MultiHeadedAttention` -> fused `F.scaled_dot_product_attention` (fixes Chaplin's
       `numpy.finfo` CPU sync & bf16 crash, unlocks Metal fused SDPA on MPS).
    2. `RelPositionMultiHeadedAttention` / `LegacyRelPositionMultiHeadedAttention` -> pre-scaled
       attention scores (`1 / sqrt(d_k)` before sum, safe in fp16), autocast-safe bias/pos casts,
       `torch.finfo` (no `numpy.finfo`), and fused SDPA with additive relative-position bias.
    3. `PositionalEncoding` / `ScaledPositionalEncoding` / `LegacyRelPositionalEncoding` /
       `RelPositionalEncoding` -> keep `self.pe` permanently in `float32` on device and cast only
       the sliced view to `x.dtype`.
    4. `EncoderLayer` + `ConvolutionModule` -> zero padded frames before `conv_module`, right
       before `depthwise_conv` (preventing `pointwise_cov1.bias` leakage across ±15 frames × 12
       layers), and after `conv_module` before residual add; zero overhead when `mask is None`.
- `encode_batch(model, crops_list, inter_layers=())`: true batched variable-length encoding with
  zero padding leakage and optional intermediate Conformer layer capture (for InterCTC).
- `loss_batch(model, crops_list, phrases, ...)`: batched encoder + decoder + single-sync CPU CTC
  loss in `float32`, supporting length normalization, InterCTC, and sample weights.
"""

from __future__ import annotations

import math
import types
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


def make_non_pad_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Boolean non-padding mask `(B, 1, T_max)` where `True` marks valid frames."""
    if max_len is None:
        max_len = int(lengths.max().item())
    ids = torch.arange(max_len, device=lengths.device, dtype=lengths.dtype)
    return (ids.unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(1)


def subsequent_mask(size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Lower-triangular causal mask `(size, size)` of dtype `torch.bool`."""
    return torch.tril(torch.ones((size, size), device=device, dtype=torch.bool))


# ---------------------------------------------------------------------------
# 1. Attention kernel patches
# ---------------------------------------------------------------------------


def _patched_forward_attention(
    self,
    value: torch.Tensor,
    scores: torch.Tensor,
    mask: torch.Tensor | None,
    rtn_attn: bool = False,
):
    n_batch = value.size(0)
    if mask is not None:
        inv_mask = mask.unsqueeze(1).eq(0)  # (B_or_1, 1, *, T2), True where masked out
        min_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(inv_mask, min_value)
        attn = torch.softmax(scores, dim=-1).masked_fill(inv_mask, 0.0)
    else:
        attn = torch.softmax(scores, dim=-1)

    self.attn = attn.detach() if rtn_attn else None
    p_attn = self.dropout(attn)
    x = torch.matmul(p_attn, value)  # (B, H, T1, d_k)
    x = x.transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)
    if rtn_attn:
        return self.linear_out(x), attn
    return self.linear_out(x)


def _patched_mha_forward(
    self,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
    rtn_attn: bool = False,
):
    q, k, v = self.forward_qkv(query, key, value)
    if rtn_attn:
        scale = 1.0 / math.sqrt(self.d_k)
        scores = torch.matmul(q * scale, k.transpose(-2, -1))
        return self.forward_attention(v, scores, mask, rtn_attn=True)

    dropout_p = self.dropout.p if self.training else 0.0
    if mask is not None:
        mask_bool = mask.unsqueeze(1).bool()  # (B_or_1, 1, T1_or_1, T2)
        row_has_any = mask_bool.any(dim=-1, keepdim=True)
        safe_mask = mask_bool | ~row_has_any
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask, dropout_p=dropout_p)
        x = x.masked_fill(~row_has_any, 0.0)
    else:
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p)

    self.attn = None
    x = x.transpose(1, 2).contiguous().view(query.size(0), -1, self.h * self.d_k)
    return self.linear_out(x)


def _patched_rel_shift(self, x: torch.Tensor) -> torch.Tensor:
    zero_pad = torch.zeros((*x.size()[:3], 1), device=x.device, dtype=x.dtype)
    x_padded = torch.cat([zero_pad, x], dim=-1)
    x_padded = x_padded.view(*x.size()[:2], x.size(3) + 1, x.size(2))
    x = x_padded[:, :, 1:].view_as(x)
    if not getattr(self, "_sd_is_legacy_rel", False):
        x = x[:, :, :, : x.size(-1) // 2 + 1]
    if getattr(self, "zero_triu", False):
        ones = torch.ones((x.size(2), x.size(3)), device=x.device, dtype=x.dtype)
        x = x * torch.tril(ones, x.size(3) - x.size(2))[None, None, :, :]
    return x


def _patched_rel_mha_forward(
    self,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pos_emb: torch.Tensor,
    mask: torch.Tensor | None,
):
    q, k, v = self.forward_qkv(query, key, value)
    q = q.transpose(1, 2)  # (B, T1, H, d_k)

    n_batch_pos = pos_emb.size(0)
    if pos_emb.dtype != query.dtype:
        pos_emb = pos_emb.to(dtype=query.dtype)
    p = self.linear_pos(pos_emb).view(n_batch_pos, -1, self.h, self.d_k).transpose(1, 2)
    if p.dtype != q.dtype:
        p = p.to(dtype=q.dtype)

    bias_u = self.pos_bias_u.to(dtype=q.dtype) if self.pos_bias_u.dtype != q.dtype else self.pos_bias_u
    bias_v = self.pos_bias_v.to(dtype=q.dtype) if self.pos_bias_v.dtype != q.dtype else self.pos_bias_v
    q_with_bias_u = (q + bias_u).transpose(1, 2)  # (B, H, T1, d_k)
    q_with_bias_v = (q + bias_v).transpose(1, 2)  # (B, H, T1, d_k)

    scale = 1.0 / math.sqrt(self.d_k)
    matrix_bd = self.rel_shift(torch.matmul(q_with_bias_v * scale, p.transpose(-2, -1)))

    if getattr(self, "_sd_rel_attn_sdpa", True):
        dropout_p = self.dropout.p if self.training else 0.0
        if mask is not None:
            mask_bool = mask.unsqueeze(1).bool()  # (B_or_1, 1, T1_or_1, T2)
            row_has_any = mask_bool.any(dim=-1, keepdim=True)
            safe_mask = mask_bool | ~row_has_any
            attn_bias = matrix_bd.masked_fill(~safe_mask, float("-inf"))
            x = F.scaled_dot_product_attention(
                q_with_bias_u, k, v, attn_mask=attn_bias, dropout_p=dropout_p
            )
            x = x.masked_fill(~row_has_any, 0.0)
        else:
            x = F.scaled_dot_product_attention(
                q_with_bias_u, k, v, attn_mask=matrix_bd, dropout_p=dropout_p
            )
        self.attn = None
        x = x.transpose(1, 2).contiguous().view(query.size(0), -1, self.h * self.d_k)
        return self.linear_out(x)

    matrix_ac = torch.matmul(q_with_bias_u * scale, k.transpose(-2, -1))
    scores = matrix_ac + matrix_bd
    return self.forward_attention(v, scores, mask)


# ---------------------------------------------------------------------------
# 2. PositionalEncoding / RelPositionalEncoding float32-cache patches
# ---------------------------------------------------------------------------


def _patched_pe_extend(self, x: torch.Tensor) -> None:
    target_len = x.size(1)
    if self.pe is not None and self.pe.dtype == torch.float32 and self.pe.size(1) >= target_len:
        if self.pe.device != x.device:
            self.pe = self.pe.to(device=x.device)
        return
    length = max(target_len, self.pe.size(1) if self.pe is not None else 0)
    pe = torch.zeros(length, self.d_model, dtype=torch.float32)
    if getattr(self, "reverse", False):
        position = torch.arange(length - 1, -1, -1.0, dtype=torch.float32).unsqueeze(1)
    else:
        position = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    self.pe = pe.unsqueeze(0).to(device=x.device, dtype=torch.float32)


def _patched_pe_forward(self, x: torch.Tensor) -> torch.Tensor:
    self.extend_pe(x)
    pe_slice = self.pe[:, : x.size(1)]
    if pe_slice.dtype != x.dtype:
        pe_slice = pe_slice.to(dtype=x.dtype)
    return self.dropout(x * self.xscale + pe_slice)


def _patched_scaled_pe_forward(self, x: torch.Tensor) -> torch.Tensor:
    self.extend_pe(x)
    pe_slice = self.pe[:, : x.size(1)]
    if pe_slice.dtype != x.dtype:
        pe_slice = pe_slice.to(dtype=x.dtype)
    alpha = self.alpha.to(dtype=x.dtype) if self.alpha.dtype != x.dtype else self.alpha
    return self.dropout(x + alpha * pe_slice)


def _patched_legacy_rel_pe_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    self.extend_pe(x)
    pe_slice = self.pe[:, : x.size(1)]
    if pe_slice.dtype != x.dtype:
        pe_slice = pe_slice.to(dtype=x.dtype)
    return self.dropout(x * self.xscale), self.dropout(pe_slice)


def _patched_rel_pe_extend(self, x: torch.Tensor) -> None:
    needed = x.size(1) * 2 - 1
    if self.pe is not None and self.pe.dtype == torch.float32 and self.pe.size(1) >= needed:
        if self.pe.device != x.device:
            self.pe = self.pe.to(device=x.device)
        return
    half_len = max(x.size(1), (self.pe.size(1) + 1) // 2 if self.pe is not None else 0)
    pe_positive = torch.zeros(half_len, self.d_model, dtype=torch.float32)
    pe_negative = torch.zeros(half_len, self.d_model, dtype=torch.float32)
    position = torch.arange(0, half_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model)
    )
    pe_positive[:, 0::2] = torch.sin(position * div_term)
    pe_positive[:, 1::2] = torch.cos(position * div_term)
    pe_negative[:, 0::2] = torch.sin(-1.0 * position * div_term)
    pe_negative[:, 1::2] = torch.cos(-1.0 * position * div_term)
    pe_positive = torch.flip(pe_positive, [0]).unsqueeze(0)
    pe_negative = pe_negative[1:].unsqueeze(0)
    pe = torch.cat([pe_positive, pe_negative], dim=1)
    self.pe = pe.to(device=x.device, dtype=torch.float32)


def _patched_rel_pe_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    self.extend_pe(x)
    x = x * self.xscale
    center = self.pe.size(1) // 2
    pos_emb = self.pe[:, center - x.size(1) + 1 : center + x.size(1)]
    if pos_emb.dtype != x.dtype:
        pos_emb = pos_emb.to(dtype=x.dtype)
    return self.dropout(x), self.dropout(pos_emb)


# ---------------------------------------------------------------------------
# 3. ConvolutionModule & EncoderLayer padding-leak patches
# ---------------------------------------------------------------------------


def _patched_conv_module_forward(
    self, x: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """ConvolutionModule forward with optional `(B, 1, T)` bool valid-frame mask.

    Zeroing right before `depthwise_conv` is critical: `pointwise_cov1` has a learned bias, so
    zeroing only the input `x` would still leak `glu(pointwise_cov1.bias)` across ±15 frames.
    """
    x = x.transpose(1, 2)  # (B, C, T)
    x = F.glu(self.pointwise_cov1(x), dim=1)
    if mask is not None:
        x = x.masked_fill(~mask, 0.0)
    x = self.depthwise_conv(x)
    if mask is not None and self.norm.training and isinstance(self.norm, nn.BatchNorm1d):
        valid = mask.squeeze(1)  # (B, T)
        x_t = x.transpose(1, 2)  # (B, T, C)
        x_valid = x_t[valid]  # (N_valid, C)
        if x_valid.size(0) > 1:
            y_valid = self.norm(x_valid)
            y = torch.zeros_like(x_t, dtype=y_valid.dtype)
            y[valid] = y_valid
            x = y.transpose(1, 2)
        else:
            x = self.norm(x)
    else:
        x = self.norm(x)
    x = self.activation(x)
    x = self.pointwise_cov2(x)
    if mask is not None:
        x = x.masked_fill(~mask, 0.0)
    return x.transpose(1, 2)


def _patched_encoder_layer_forward(self, x_input, mask, cache=None):
    if isinstance(x_input, tuple):
        x, pos_emb = x_input[0], x_input[1]
    else:
        x, pos_emb = x_input, None

    if self.macaron_style:
        residual = x
        if self.normalize_before:
            x = self.norm_ff_macaron(x)
        x = residual + self.ff_scale * self.dropout(self.feed_forward_macaron(x))
        if not self.normalize_before:
            x = self.norm_ff_macaron(x)

    residual = x
    if self.normalize_before:
        x = self.norm_mha(x)

    if cache is None:
        x_q = x
        attn_mask = mask
    else:
        assert cache.shape == (x.shape[0], x.shape[1] - 1, self.size)
        x_q = x[:, -1:, :]
        residual = residual[:, -1:, :]
        attn_mask = None if mask is None else mask[:, -1:, :]

    if pos_emb is not None:
        x_att = self.self_attn(x_q, x, x, pos_emb, attn_mask)
    else:
        x_att = self.self_attn(x_q, x, x, attn_mask)

    if self.concat_after:
        x_concat = torch.cat((x, x_att), dim=-1)
        x = residual + self.concat_linear(x_concat)
    else:
        x = residual + self.dropout(x_att)
    if not self.normalize_before:
        x = self.norm_mha(x)

    if self.conv_module is not None:
        residual = x
        if self.normalize_before:
            x = self.norm_conv(x)
        if mask is not None and mask.dim() == 3 and mask.size(1) == 1 and mask.size(2) == x.size(1):
            conv_mask = mask.bool()  # (B, 1, T)
            valid_btc = conv_mask.transpose(1, 2)  # (B, T, 1)
            x = x.masked_fill(~valid_btc, 0.0)
            if getattr(self.conv_module, "_sd_accepts_mask", False):
                x_conv = self.conv_module(x, mask=conv_mask)
            else:
                x_conv = self.conv_module(x)
            x_conv = x_conv.masked_fill(~valid_btc, 0.0)
        else:
            x_conv = self.conv_module(x)
        x = residual + self.dropout(x_conv)
        if not self.normalize_before:
            x = self.norm_conv(x)

    residual = x
    if self.normalize_before:
        x = self.norm_ff(x)
    x = residual + self.ff_scale * self.dropout(self.feed_forward(x))
    if not self.normalize_before:
        x = self.norm_ff(x)

    if self.conv_module is not None:
        x = self.norm_final(x)

    if cache is not None:
        x = torch.cat([cache, x], dim=1)

    if pos_emb is not None:
        return (x, pos_emb), mask
    return x, mask


# ---------------------------------------------------------------------------
# 4. Idempotent runtime patcher
# ---------------------------------------------------------------------------


def _is_rel_mha(m: nn.Module) -> bool:
    return (
        hasattr(m, "linear_pos")
        and hasattr(m, "pos_bias_u")
        and hasattr(m, "pos_bias_v")
        and hasattr(m, "rel_shift")
        and hasattr(m, "forward_qkv")
    )


def _is_mha(m: nn.Module) -> bool:
    return (
        not _is_rel_mha(m)
        and hasattr(m, "linear_q")
        and hasattr(m, "linear_k")
        and hasattr(m, "linear_v")
        and hasattr(m, "linear_out")
        and hasattr(m, "forward_qkv")
        and hasattr(m, "forward_attention")
        and hasattr(m, "d_k")
        and hasattr(m, "h")
    )


def _is_pos_enc(m: nn.Module) -> bool:
    return (
        hasattr(m, "extend_pe")
        and hasattr(m, "pe")
        and hasattr(m, "d_model")
        and hasattr(m, "xscale")
        and hasattr(m, "dropout")
    )


def _is_conv_module(m: nn.Module) -> bool:
    return (
        hasattr(m, "pointwise_cov1")
        and hasattr(m, "depthwise_conv")
        and hasattr(m, "norm")
        and hasattr(m, "pointwise_cov2")
        and hasattr(m, "activation")
    )


def _is_encoder_layer(m: nn.Module) -> bool:
    return (
        hasattr(m, "self_attn")
        and hasattr(m, "feed_forward")
        and hasattr(m, "conv_module")
        and hasattr(m, "norm_mha")
        and hasattr(m, "norm_ff")
        and hasattr(m, "normalize_before")
        and hasattr(m, "macaron_style")
    )


def patch_model_kernels(model_obj, *, rel_attn_sdpa: bool = True):
    """Apply runtime kernel fixes in-place to a `Chaplin`, `AutoAvsr`, or ESPnet `nn.Module`.

    Idempotent: calling multiple times is safe. Passing a different `rel_attn_sdpa` value updates
    relative-attention modules cleanly without double-wrapping.
    """
    root = getattr(model_obj, "model", model_obj)
    if not isinstance(root, nn.Module):
        raise TypeError(f"Expected a Chaplin/AutoAvsr wrapper or nn.Module, got {type(model_obj)!r}")

    for m in root.modules():
        if _is_rel_mha(m):
            m._sd_rel_attn_sdpa = bool(rel_attn_sdpa)
            if not getattr(m, "_sd_kernel_patched", False):
                m._sd_is_legacy_rel = type(m).__name__ == "LegacyRelPositionMultiHeadedAttention"
                m.forward_attention = types.MethodType(_patched_forward_attention, m)
                m.rel_shift = types.MethodType(_patched_rel_shift, m)
                m.forward = types.MethodType(_patched_rel_mha_forward, m)
                m._sd_kernel_patched = True

        elif _is_mha(m):
            if not getattr(m, "_sd_kernel_patched", False):
                m.forward_attention = types.MethodType(_patched_forward_attention, m)
                m.forward = types.MethodType(_patched_mha_forward, m)
                m._sd_kernel_patched = True

        elif _is_pos_enc(m):
            if not getattr(m, "_sd_kernel_patched", False):
                cls_name = type(m).__name__
                is_rel_new = cls_name == "RelPositionalEncoding" or not hasattr(m, "reverse")
                if is_rel_new:
                    m.extend_pe = types.MethodType(_patched_rel_pe_extend, m)
                    m.forward = types.MethodType(_patched_rel_pe_forward, m)
                elif cls_name == "LegacyRelPositionalEncoding" or getattr(m, "reverse", False):
                    m.extend_pe = types.MethodType(_patched_pe_extend, m)
                    m.forward = types.MethodType(_patched_legacy_rel_pe_forward, m)
                elif hasattr(m, "alpha"):
                    m.extend_pe = types.MethodType(_patched_pe_extend, m)
                    m.forward = types.MethodType(_patched_scaled_pe_forward, m)
                else:
                    m.extend_pe = types.MethodType(_patched_pe_extend, m)
                    m.forward = types.MethodType(_patched_pe_forward, m)
                # Ensure any previously quantized PE cache is restored to pristine float32.
                if m.pe is not None and m.pe.dtype != torch.float32:
                    dev = m.pe.device
                    half_or_len = (m.pe.size(1) + 1) // 2 if is_rel_new else m.pe.size(1)
                    m.pe = None
                    m.extend_pe(torch.empty((1, half_or_len), device=dev, dtype=torch.float32))
                m._sd_kernel_patched = True

        elif _is_conv_module(m):
            if not getattr(m, "_sd_kernel_patched", False):
                m.forward = types.MethodType(_patched_conv_module_forward, m)
                m._sd_accepts_mask = True
                m._sd_kernel_patched = True

        elif _is_encoder_layer(m):
            if not getattr(m, "_sd_kernel_patched", False):
                m.forward = types.MethodType(_patched_encoder_layer_forward, m)
                m._sd_kernel_patched = True

    root._sd_kernel_patched = True
    return model_obj


# ---------------------------------------------------------------------------
# 5. Batched variable-length encoding & loss
# ---------------------------------------------------------------------------


def _prepare_batch_pixels(
    crops_list: Sequence[np.ndarray],
    device: torch.device | str,
    size: int = 88,
) -> tuple[torch.Tensor, list[int]]:
    """Center-crop (if > size), normalize, and zero-pad clips to `(B, T_max, size, size)`."""
    if not crops_list:
        raise ValueError("crops_list must be non-empty")
    lens: list[int] = []
    for i, c in enumerate(crops_list):
        if c.ndim != 3 or c.shape[0] <= 0:
            raise ValueError(f"crops_list[{i}] must have shape (T>0, H, W), got {c.shape}")
        if c.shape[1] < size or c.shape[2] < size:
            raise ValueError(f"crops_list[{i}] spatial size {c.shape[1:]} < {size}")
        lens.append(int(c.shape[0]))

    t_max = max(lens)
    buf = torch.zeros((len(crops_list), t_max, size, size), dtype=torch.float32)
    for i, (crops, length) in enumerate(zip(crops_list, lens)):
        my = (crops.shape[1] - size) // 2
        mx = (crops.shape[2] - size) // 2
        view = crops[:, my : my + size, mx : mx + size]
        arr = view if view.flags.c_contiguous else np.ascontiguousarray(view)
        dst = buf[i, :length]
        dst.copy_(torch.from_numpy(arr))
        dst.div_(255.0).sub_(0.421).div_(0.165)

    return buf.to(device), lens


def _apply_feat_specaug(xs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Feature-space SpecAugment on `(B, T, D)` visual features (post-frontend, pre-Conformer)."""
    b, t_max, d = xs.shape
    lens_cpu = lengths.detach().cpu().tolist()
    mask = torch.ones((b, t_max, d), dtype=torch.float32)
    max_c = max(1, min(64, d // 12))
    for i, ti in enumerate(lens_cpu):
        if ti > 4:
            # 1-2 temporal span masks totaling ~15-25% of valid frames
            n_t = 2 if ti >= 20 else 1
            max_w = max(2, min(8, int(round(ti * 0.15))))
            for _ in range(n_t):
                w = int(torch.randint(1, max_w + 1, (1,)).item())
                s = int(torch.randint(0, max(1, ti - w + 1), (1,)).item())
                mask[i, s : s + w, :] = 0.0
        # 1-2 contiguous channel masks (~8% width each)
        for _ in range(2):
            cw = int(torch.randint(1, max_c + 1, (1,)).item())
            cs = int(torch.randint(0, max(1, d - cw + 1), (1,)).item())
            mask[i, :, cs : cs + cw] = 0.0
    return xs * mask.to(device=xs.device, dtype=xs.dtype)


def encode_batch(
    model,
    crops_list: Sequence[np.ndarray],
    inter_layers: Sequence[int] = (),
    *,
    feat_specaug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Encode a batch of variable-length mouth crop sequences without padding leakage.

    Works on both `Chaplin` and `AutoAvsr` (auto-detecting frontend layout) and auto-applies
    `patch_model_kernels` if not yet patched.

    Args:
        model: `Chaplin` or `AutoAvsr` instance (or compatible mock with `.model` and `.device`).
        crops_list: sequence of `B` uint8/numeric arrays `[T_i, H, W]` (`H, W >= 88`).
        inter_layers: optional 0-indexed Conformer layer indices to capture (e.g. `(3, 7)`).

    Returns:
        `(enc, lengths, inter_outs)`:
        - `enc`: `(B, T_max, D)` encoder output with padded frames zeroed.
        - `lengths`: `(B,)` int64 valid frame counts on `enc.device`.
        - `inter_outs`: list of `(B, T_max, D)` tensors for each index in `inter_layers`
          (in the same order, normalized with `after_norm` if `normalize_before` and padded
          frames zeroed).
    """
    e2e = model.model
    if not getattr(e2e, "_sd_kernel_patched", False):
        patch_model_kernels(model)

    device = model.device
    x, lens = _prepare_batch_pixels(crops_list, device=device)
    lengths = torch.tensor(lens, dtype=torch.long, device=device)
    t_max = x.size(1)
    any_padded = min(lens) < t_max
    layer_mask = make_non_pad_mask(lengths, max_len=t_max) if any_padded else None
    valid_btc = layer_mask.transpose(1, 2) if layer_mask is not None else None  # (B, T_max, 1)

    encoder = e2e.encoder
    if getattr(e2e, "frontend", None) is not None:
        # Auto-AVSR layout: (B, T_max, 1, 88, 88) -> frontend -> proj_encoder -> encoder
        xs = e2e.frontend(x.unsqueeze(2))
        if valid_btc is not None:
            xs = xs.masked_fill(~valid_btc, 0.0)
        if getattr(e2e, "proj_encoder", None) is not None:
            xs = e2e.proj_encoder(xs)
    elif getattr(encoder, "frontend", None) is not None:
        # Chaplin layout: (B, 1, T_max, 88, 88) -> encoder.frontend -> encoder.embed
        xs = encoder.frontend(x.unsqueeze(1))
        if valid_btc is not None:
            xs = xs.masked_fill(~valid_btc, 0.0)
    else:
        xs = x

    embed = encoder.embed
    if type(embed).__name__ == "Conv2dSubsampling":
        xs, layer_mask = embed(xs, layer_mask)
        if layer_mask is not None:
            valid_btc = layer_mask.transpose(1, 2)
            lengths = layer_mask.squeeze(1).sum(dim=-1, dtype=torch.long)
        else:
            valid_btc = None
            sub_t = xs[0].size(1) if isinstance(xs, tuple) else xs.size(1)
            lengths = torch.full_like(lengths, sub_t)
    else:
        xs = embed(xs)

    if feat_specaug and encoder.training:
        if isinstance(xs, tuple):
            xs = (_apply_feat_specaug(xs[0], lengths), *xs[1:])
        else:
            xs = _apply_feat_specaug(xs, lengths)

    inter_tuple = tuple(inter_layers)
    num_layers = len(encoder.encoders)
    for idx in inter_tuple:
        if not (0 <= idx < num_layers):
            raise IndexError(f"inter_layer index {idx} out of range for {num_layers} encoder layers")

    apply_after_norm = bool(getattr(encoder, "normalize_before", False)) and (
        getattr(encoder, "after_norm", None) is not None
    )

    captured: dict[int, torch.Tensor] = {}
    if not inter_tuple:
        xs, _ = encoder.encoders(xs, layer_mask)
    else:
        target_set = set(inter_tuple)
        layer_drop_rate = float(getattr(encoder.encoders, "layer_drop_rate", 0.0))
        probs = (
            torch.empty(num_layers).uniform_()
            if (layer_drop_rate > 0.0 and encoder.encoders.training)
            else None
        )
        for idx, layer in enumerate(encoder.encoders):
            if probs is None or probs[idx] >= layer_drop_rate:
                xs, layer_mask = layer(xs, layer_mask)
            if idx in target_set:
                h = xs[0] if isinstance(xs, tuple) else xs
                if apply_after_norm:
                    h = encoder.after_norm(h)
                if valid_btc is not None:
                    h = h.masked_fill(~valid_btc, 0.0)
                captured[idx] = h

    enc = xs[0] if isinstance(xs, tuple) else xs
    if apply_after_norm:
        enc = encoder.after_norm(enc)
    if valid_btc is not None:
        enc = enc.masked_fill(~valid_btc, 0.0)

    inter_outs = [captured[idx] for idx in inter_tuple]
    return enc, lengths, inter_outs


def _min_ctc_input_length(y: torch.Tensor) -> int:
    """Minimum number of CTC frames required to emit target sequence `y`."""
    n = int(y.numel())
    if n <= 1:
        return n
    return n + int((y[1:] == y[:-1]).sum().item())


def loss_batch(
    model,
    crops_list: Sequence[np.ndarray],
    phrases: Sequence[str],
    *,
    ctc_weight: float = 0.1,
    smoothing: float = 0.1,
    length_norm: bool = False,
    inter_layers: Sequence[int] = (),
    inter_ctc_weight: float = 0.0,
    sample_weights: Sequence[float] | torch.Tensor | np.ndarray | None = None,
    feat_specaug: bool = False,
) -> torch.Tensor:
    """Compute batched hybrid CTC + attention loss in `float32` (autocast-safe).

    Loss per sample:
        `ctc_weight * ctc_loss + (1 - ctc_weight) * att_loss + inter_ctc_weight * mean(inter_ctc)`

    When `length_norm=False`, `inter_ctc_weight=0.0`, and `sample_weights=None`, this matches the
    mean of per-clip `tune.loss_of` to numerical precision (`< 1e-4`).

    - Runs ONE batched `encode_batch`.
    - Runs ONE batched decoder forward.
    - Runs ONE batched `F.ctc_loss` on CPU in `float32` (single GPU->CPU transfer for the whole
      batch + any intermediate InterCTC heads), safely skipping samples where CTC alignment is
      impossible (`len(y) == 0` or `T < len(y) + adjacent_repeats`).
    """
    b = len(crops_list)
    if b == 0:
        raise ValueError("crops_list must be non-empty")
    if len(phrases) != b:
        raise ValueError(f"phrases length ({len(phrases)}) must match crops_list length ({b})")

    use_inter = bool(inter_layers) and inter_ctc_weight > 0.0
    enc, lengths, inter_outs = encode_batch(
        model,
        crops_list,
        inter_layers=tuple(inter_layers) if use_inter else (),
        feat_specaug=feat_specaug,
    )
    device = enc.device
    t_max = enc.size(1)
    lens_list = lengths.detach().cpu().tolist()
    any_padded = min(lens_list) < t_max
    enc_mask = make_non_pad_mask(lengths, max_len=t_max) if any_padded else None

    ys = [torch.tensor(model.tokenize(p), dtype=torch.long) for p in phrases]
    eos = torch.tensor([model.eos], dtype=torch.long)

    att_weight = 1.0 - ctc_weight
    has_final_ctc = ctc_weight > 0.0

    per_sample = torch.zeros(b, dtype=torch.float32, device=device)

    # --- Batched Decoder Cross-Entropy (in float32) ---
    if att_weight > 0.0:
        inp = pad_sequence(
            [torch.cat([eos, y]) for y in ys], batch_first=True, padding_value=model.eos
        ).to(device)
        out = pad_sequence(
            [torch.cat([y, eos]) for y in ys], batch_first=True, padding_value=-1
        ).to(device)
        tgt_mask = subsequent_mask(inp.size(1), device=device).unsqueeze(0)
        logits, _ = model.model.decoder(inp, tgt_mask, enc, enc_mask)
        ce_tokens = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            out.reshape(-1),
            ignore_index=-1,
            label_smoothing=smoothing,
            reduction="none",
        ).view(b, -1)
        att_per_sample = ce_tokens.sum(dim=1)
        if length_norm:
            token_counts = (out != -1).sum(dim=1).clamp_min(1).to(dtype=torch.float32)
            att_per_sample = att_per_sample / token_counts
        per_sample = per_sample + att_weight * att_per_sample

    # --- Batched CTC (+ optional InterCTC) in ONE GPU->CPU transfer & ONE F.ctc_loss call ---
    ctc_heads: list[torch.Tensor] = []
    if has_final_ctc:
        ctc_heads.append(enc)
    if use_inter:
        ctc_heads.extend(inter_outs)

    if ctc_heads:
        k = len(ctc_heads)
        stacked = ctc_heads[0] if k == 1 else torch.cat(ctc_heads, dim=0)  # (K*B, T_max, D)
        ctc_mod = model.model.ctc
        ctc_logits = ctc_mod.ctc_lo(ctc_mod.dropout(stacked))
        log_p_cpu = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1).cpu()  # (T_max, K*B, V)

        in_lens_cpu = torch.tensor(lens_list, dtype=torch.long)
        tgt_lens_cpu = torch.tensor([len(y) for y in ys], dtype=torch.long)
        valid_base = [
            i
            for i in range(b)
            if tgt_lens_cpu[i] > 0 and in_lens_cpu[i] >= _min_ctc_input_length(ys[i])
        ]

        if not valid_base:
            ctc_all = torch.zeros((k, b), dtype=torch.float32, device=device) + (
                ctc_logits.float().sum() * 0.0
            )
        elif len(valid_base) == b:
            targets_cat = torch.cat(ys)
            targets_in = targets_cat if k == 1 else targets_cat.repeat(k)
            in_lens_in = in_lens_cpu if k == 1 else in_lens_cpu.repeat(k)
            tgt_lens_in = tgt_lens_cpu if k == 1 else tgt_lens_cpu.repeat(k)
            ctc_vals = F.ctc_loss(
                log_p_cpu,
                targets_in,
                in_lens_in,
                tgt_lens_in,
                reduction="none",
                zero_infinity=True,
            )
            ctc_all = ctc_vals.view(k, b).to(device)
        else:
            valid_all = [head_idx * b + i for head_idx in range(k) for i in valid_base]
            log_p_in = log_p_cpu[:, valid_all, :]
            targets_valid = torch.cat([ys[i] for i in valid_base])
            targets_in = targets_valid if k == 1 else targets_valid.repeat(k)
            in_lens_v = in_lens_cpu[valid_base]
            tgt_lens_v = tgt_lens_cpu[valid_base]
            in_lens_in = in_lens_v if k == 1 else in_lens_v.repeat(k)
            tgt_lens_in = tgt_lens_v if k == 1 else tgt_lens_v.repeat(k)
            ctc_vals = F.ctc_loss(
                log_p_in,
                targets_in,
                in_lens_in,
                tgt_lens_in,
                reduction="none",
                zero_infinity=True,
            )
            ctc_flat = torch.zeros(k * b, dtype=torch.float32)
            ctc_flat[valid_all] = ctc_vals
            ctc_all = ctc_flat.view(k, b).to(device)

        if length_norm:
            ctc_denom = tgt_lens_cpu.clamp_min(1).to(device=device, dtype=torch.float32)
            ctc_all = ctc_all / ctc_denom.unsqueeze(0)

        offset = 0
        if has_final_ctc:
            per_sample = per_sample + ctc_weight * ctc_all[0]
            offset = 1
        if use_inter:
            per_sample = per_sample + inter_ctc_weight * ctc_all[offset:].mean(dim=0)

    if sample_weights is None:
        return per_sample.mean()

    w = torch.as_tensor(sample_weights, dtype=torch.float32, device=device)
    if w.shape != (b,):
        raise ValueError(f"sample_weights must have shape ({b},), got {tuple(w.shape)}")
    return (per_sample * w).sum() / w.sum().clamp_min(1e-12)
