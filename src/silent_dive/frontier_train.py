"""Proven frontier VSR training & N-best rescoring primitives for Silent Dive.

Graduates the verified Task 1 & Task 2 research primitives for Chaplin (`E2E`) and
Auto-AVSR (both `load_autoavsr_in_chaplin` and native `AutoAvsr`):

1. Lossless PEFT adapters:
   - `DoRALinear` (Liu et al., ICML 2024)
   - `Conv1dLoRA` (pointwise Conformer Conv1d LoRA/DoRA with MPS Metal GEMM `F.linear` path)
   - `Conv2dLoRA` (72K-param surgical ResNet-18 `layer4` 3x3 Conv2d LoRA)
   - `inject_conv_peft` / `merge_conv_peft`, `inject_conv2d_lora` / `merge_conv2d_lora`
2. Decoder-LM protection & LoRA+ parameter grouping:
   - `configure_decoder_protection` (keeps `decoder.output_layer` & `decoder.after_norm` trainable)
   - `build_protected_param_groups`, `build_loraplus_param_groups` (Hayou et al., ICML 2024)
3. Frozen-frontend & post-layer3 feature caching, Temporal CutMix, & CR-CTC cached batch loss:
   - `extract_frontend_cache`, `extract_post_layer3_cache`
   - `speed_perturb_features`, `encode_from_cached_features`, `forward_from_layer3`
   - `apply_temporal_cutmix`, `loss_batch_cached` (Yao et al., ICLR 2025)
4. Weight-space merging & soft phrase balancing:
   - `lines_wise_ft_merge` (LiNeS block-wise WiSE-FT, Wang et al., ICLR 2025)
   - `compute_soft_phrase_weights` (`count ** -power` soft balancing)
5. CPU-only GNMT length-de-biased Pool-15 N-best rescorer:
   - `gnmt_pool_rescore` (zero command-list leakage, reusable by `pair.py` / `fast_decode.py`)
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .fast_decode import lm_log_probs
from .kernels import (
    _apply_feat_specaug,
    _min_ctc_input_length,
    _prepare_batch_pixels,
    make_non_pad_mask,
    patch_model_kernels,
    subsequent_mask,
)
from .score import words as _words
from .train_opt import (
    LoRALinear,
    TrainConfig,
    _apply_affine_clip,
    _apply_photometric_clip,
    _clip_meta,
    _is_no_decay,
    _set_submodule,
    _unwrap_module,
    amp_context,
    augment_vsr,
    cr_ctc_kl_loss,
    distill_kl_loss,
    freeze_batchnorm,
)

__all__ = [
    # 1. Lossless PEFT adapters
    "Conv1dLoRA",
    "DoRALinear",
    "Conv2dLoRA",
    "inject_conv_peft",
    "merge_conv_peft",
    "inject_conv2d_lora",
    "merge_conv2d_lora",
    # 2. Decoder protection & LoRA+ param groups
    "configure_decoder_protection",
    "build_protected_param_groups",
    "build_loraplus_param_groups",
    # 3. Cached-feature / post-layer3 engine, CutMix, & CR-CTC cached loss
    "extract_frontend_cache",
    "extract_post_layer3_cache",
    "speed_perturb_features",
    "encode_from_cached_features",
    "forward_from_layer3",
    "apply_temporal_cutmix",
    "loss_batch_cached",
    # 4. LiNeS WiSE-FT & soft phrase balancing
    "lines_wise_ft_merge",
    "compute_soft_phrase_weights",
    # 5. GNMT Pool-15 N-best rescorer
    "gnmt_pool_rescore",
]

_FRONTEND_PREFIXES = ("encoder.frontend.", "frontend.")
_POINTWISE_CONV_LEAVES = ("pointwise_cov1", "pointwise_cov2", "pointwise_conv1", "pointwise_conv2")
_CONFORMER_LINEAR_LEAVES = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")
_XATTN_LINEAR_LEAVES = ("linear_q", "linear_k", "linear_v", "linear_out")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _model_device(model: Any) -> torch.device:
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)
    net = _unwrap_module(model)
    first = next(net.parameters(), None)
    return first.device if first is not None else torch.device("cpu")


def _model_dtype(model: Any) -> torch.dtype:
    net = _unwrap_module(model)
    first = next(net.parameters(), None)
    return first.dtype if first is not None else torch.float32


def _ensure_rng(rng: random.Random | None) -> random.Random:
    return rng if rng is not None else random.Random()


def _get_frontend(model: Any) -> tuple[nn.Module, nn.Module | None]:
    """Return `(frontend, proj_encoder)` for Chaplin, Auto-AVSR, or a raw `Conv3dResNet`."""
    root = _unwrap_module(model)
    if hasattr(root, "frontend3D") and hasattr(root, "trunk"):
        return root, None
    if getattr(root, "frontend", None) is not None:
        return root.frontend, getattr(root, "proj_encoder", None)
    encoder = getattr(root, "encoder", None)
    if encoder is not None and getattr(encoder, "frontend", None) is not None:
        return encoder.frontend, None
    raise AttributeError(f"Could not locate visual frontend on {type(root).__name__}")


def _run_frontend(e2e: nn.Module, x_pixels: torch.Tensor) -> torch.Tensor:
    """Run Chaplin (`encoder.frontend`) or raw Auto-AVSR (`e2e.frontend`) on `(B, T, 88, 88)`."""
    if getattr(e2e, "frontend", None) is not None:
        return e2e.frontend(x_pixels.unsqueeze(2))
    encoder = getattr(e2e, "encoder", None)
    if encoder is not None and getattr(encoder, "frontend", None) is not None:
        return encoder.frontend(x_pixels.unsqueeze(1))
    raise ValueError("Model does not expose `encoder.frontend` or `frontend`.")


def _center_crop(crops: np.ndarray, size: int = 88) -> np.ndarray:
    h, w = crops.shape[1], crops.shape[2]
    my = (h - size) // 2
    mx = (w - size) // 2
    view = crops[:, my : my + size, mx : mx + size]
    return view if view.flags.c_contiguous else np.ascontiguousarray(view)


def _clip_to_crops(clip: Any) -> np.ndarray:
    if isinstance(clip, np.ndarray):
        return clip
    mouth_fn = getattr(clip, "mouth", None)
    if callable(mouth_fn):
        return mouth_fn()
    raise TypeError(f"Expected np.ndarray or Clip with .mouth(), got {type(clip)!r}")


def _unpack_clip_items(clips: Sequence[Any] | Mapping[Any, np.ndarray]) -> list[tuple[Any, np.ndarray]]:
    """Accept `Clip` objects, `(clip_id, crops_ndarray)` pairs, or `{clip_id: crops}`."""
    items: list[tuple[Any, np.ndarray]] = []
    seen: set[Any] = set()
    if isinstance(clips, Mapping):
        for cid, crops in clips.items():
            if cid not in seen:
                seen.add(cid)
                items.append((cid, np.asarray(crops)))
        return items

    for idx, entry in enumerate(clips):
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], np.ndarray):
            cid, crops = entry
            if cid not in seen:
                seen.add(cid)
                items.append((cid, crops))
        elif hasattr(entry, "mouth"):
            cid = getattr(entry, "id", id(entry))
            if cid not in seen:
                seen.add(cid)
                items.append((cid, entry.mouth()))
        elif isinstance(entry, np.ndarray):
            cid = idx
            if cid not in seen:
                seen.add(cid)
                items.append((cid, entry))
        else:
            raise TypeError(f"Unsupported clip item type: {type(entry).__name__}")
    return items


# ---------------------------------------------------------------------------
# 1. Lossless PEFT Adapters: DoRALinear, Conv1dLoRA, Conv2dLoRA
# ---------------------------------------------------------------------------


class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (Liu et al., ICML 2024) around `nn.Linear`.

    Decomposes adapted weights into trainable row-wise magnitude `m` and low-rank directional
    update `W_0 + (alpha / r) * B @ A`:

        W_dora = m * (W_0 + scaling * B @ A) / ||W_0 + scaling * B @ A||_2

    At initialization (`B = 0`, `m = ||W_0||_2`), `W_dora == W_0` identically.
    Supports exact lossless `merge_and_unload() -> nn.Linear`.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"DoRA rank must be positive, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_dropout: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        init_mag = base.weight.detach().float().norm(p=2, dim=1).to(device=device, dtype=dtype)
        self.magnitude = nn.Parameter(init_mag)

    def _direction_norm_fp32(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.base.weight.device.type, enabled=False):
            w_eff = self.base.weight.float() + self.scaling * (
                self.lora_B.float() @ self.lora_A.float()
            )
            return w_eff.norm(p=2, dim=1).clamp_min(1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.base.weight, bias=None)
        delta_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        w_norm = self._direction_norm_fp32()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scale = (self.magnitude.float() / w_norm).to(dtype=base_out.dtype)
        out = (base_out + delta_out) * scale
        if self.base.bias is not None:
            out = out + self.base.bias.to(dtype=out.dtype)
        return out

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        """Fold magnitude + directional LoRA update losslessly into `base.weight` and return `nn.Linear`."""
        w0 = self.base.weight.detach().float()
        w_eff = w0 + self.scaling * (self.lora_B.detach().float() @ self.lora_A.detach().float())
        w_norm = w_eff.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
        w_merged = (self.magnitude.detach().float().unsqueeze(1) / w_norm) * w_eff
        self.base.weight.copy_(w_merged.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        self.base.weight.requires_grad_(True)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(True)
        return self.base


class Conv1dLoRA(nn.Module):
    """Low-Rank (or DoRA) adapter around a pointwise `nn.Conv1d` (`kernel_size=(1,)`).

    Uses 2D `lora_A` `(rank, in_channels)` and `lora_B` `(out_channels, rank)` so it
    integrates seamlessly with `build_loraplus_param_groups` and supports exact lossless
    `merge_and_unload() -> nn.Conv1d`.

    For standard stride=1, padding=0, dilation=1 pointwise convs, executes via `F.linear`
    on `(B, T, C)` so Apple MPS routes through Metal GEMM instead of
    `MPSNDArrayConvolutionA18` (which asserts on non-contiguous bf16 gradients from `F.glu`).
    """

    def __init__(
        self,
        base: nn.Conv1d,
        rank: int,
        alpha: float = 16.0,
        dropout: float = 0.05,
        *,
        use_dora: bool = False,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"Conv1dLoRA rank must be positive, got {rank}")
        if base.kernel_size != (1,) or base.groups != 1:
            raise ValueError(
                f"Conv1dLoRA requires pointwise Conv1d (kernel_size=(1,), groups=1), "
                f"got kernel_size={base.kernel_size}, groups={base.groups}"
            )
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.use_dora = bool(use_dora)

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_dropout: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_channels, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_channels, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        if self.use_dora:
            init_mag = (
                base.weight.detach().squeeze(-1).float().norm(p=2, dim=1).to(device=device, dtype=dtype)
            )
            self.magnitude: nn.Parameter | None = nn.Parameter(init_mag)
        else:
            self.register_parameter("magnitude", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fast_gemm = (
            self.base.stride == (1,)
            and self.base.padding == (0,)
            and self.base.dilation == (1,)
        )
        if fast_gemm:
            x_t = x.transpose(1, 2)  # (B, T, C_in)
            delta_t = F.linear(F.linear(self.lora_dropout(x_t), self.lora_A), self.lora_B) * self.scaling
            w_2d = self.base.weight.squeeze(-1)  # (C_out, C_in)
            if not self.use_dora:
                out_t = F.linear(x_t, w_2d, self.base.bias) + delta_t
                return out_t.transpose(1, 2)

            assert self.magnitude is not None
            base_t = F.linear(x_t, w_2d, bias=None)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                w_eff = w_2d.float() + self.scaling * (self.lora_B.float() @ self.lora_A.float())
                w_norm = w_eff.norm(p=2, dim=1).clamp_min(1e-8)
                scale = (self.magnitude.float() / w_norm).to(dtype=base_t.dtype)
            out_t = (base_t + delta_t) * scale
            if self.base.bias is not None:
                out_t = out_t + self.base.bias.to(dtype=out_t.dtype)
            return out_t.transpose(1, 2)

        x_drop = self.lora_dropout(x)
        h = F.conv1d(
            x_drop,
            self.lora_A.unsqueeze(-1),
            bias=None,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
        )
        delta = F.conv1d(h, self.lora_B.unsqueeze(-1)) * self.scaling

        if not self.use_dora:
            return self.base(x) + delta

        assert self.magnitude is not None
        base_out = F.conv1d(
            x,
            self.base.weight,
            bias=None,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
        )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w_eff = self.base.weight.squeeze(-1).float() + self.scaling * (
                self.lora_B.float() @ self.lora_A.float()
            )
            w_norm = w_eff.norm(p=2, dim=1).clamp_min(1e-8)
            scale = (self.magnitude.float() / w_norm).to(dtype=base_out.dtype)
        out = (base_out + delta) * scale.view(1, -1, 1)
        if self.base.bias is not None:
            out = out + self.base.bias.to(dtype=out.dtype).view(1, -1, 1)
        return out

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Conv1d:
        """Fold LoRA/DoRA update losslessly into `base.weight` and return standard `nn.Conv1d`."""
        w0 = self.base.weight.detach().squeeze(-1).float()
        w_eff = w0 + self.scaling * (self.lora_B.detach().float() @ self.lora_A.detach().float())
        if self.use_dora and self.magnitude is not None:
            w_norm = w_eff.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
            w_merged = (self.magnitude.detach().float().unsqueeze(1) / w_norm) * w_eff
        else:
            w_merged = w_eff
        self.base.weight.copy_(
            w_merged.unsqueeze(-1).to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        )
        self.base.weight.requires_grad_(True)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(True)
        return self.base


class Conv2dLoRA(nn.Module):
    """Low-Rank Adaptation wrapper around `nn.Conv2d` with mathematically lossless merge.

    Factorizes `Delta W in R^{C_out x C_in x kH x kW}` as:
        - `lora_A`: `Conv2d(C_in, rank, kernel_size=base.kernel_size, stride=base.stride,
          padding=base.padding, dilation=base.dilation, bias=False)`
        - `lora_B`: `Conv2d(rank, C_out, kernel_size=1, stride=1, padding=0, bias=False)`

    For ResNet-18 `layer4` (4x 3x3 convs, `rank=4`, `alpha=8.0`), adds only ~72K params
    and merges losslessly back into bare `nn.Conv2d` for zero inference overhead.
    """

    def __init__(
        self,
        base: nn.Conv2d,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Conv2d):
            raise TypeError(f"Conv2dLoRA requires an nn.Conv2d base, got {type(base).__name__}")
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if base.groups != 1:
            raise ValueError(f"Conv2dLoRA requires groups == 1 for lossless merge, got {base.groups}")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_dropout: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Conv2d(
            in_channels=base.in_channels,
            out_channels=self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.lora_B = nn.Conv2d(
            in_channels=self.rank,
            out_channels=base.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
            device=device,
            dtype=dtype,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def delta_weight(self) -> torch.Tensor:
        """Return the merged convolution kernel delta of shape `(C_out, C_in, kH, kW)`."""
        w_b = self.lora_B.weight.squeeze(-1).squeeze(-1)  # (C_out, r)
        w_a = self.lora_A.weight.reshape(self.rank, -1)   # (r, C_in * kH * kW)
        return (w_b @ w_a).reshape_as(self.base.weight) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_B(self.lora_A(self.lora_dropout(x)))
        return out + delta * self.scaling

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Conv2d:
        """Fold `scaling * (lora_B @ lora_A)` into `base.weight` and return the bare `nn.Conv2d`."""
        delta = self.delta_weight().to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        self.base.weight.add_(delta)
        self.base.weight.requires_grad_(True)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(True)
        return self.base


_PEFT_TYPES = (DoRALinear, LoRALinear, Conv1dLoRA)


def inject_conv_peft(
    model: Any,
    rank: int = 8,
    alpha: float = 16.0,
    use_dora: bool = True,
    unfreeze_dwconv: bool = True,
    unfreeze_norms: bool = True,
    train_embed: bool = True,
    train_ctc_head: bool = True,
    train_dec_xattn: bool = True,
    train_dec_output: bool = False,
    dropout: float = 0.05,
) -> list[str]:
    """Inject Conv-aware Conformer PEFT (`DoRALinear`/`LoRALinear` + `Conv1dLoRA`) into `model`.

    - Freezes all base parameters first (protecting pretrained frontend & decoder LM).
    - Wraps Conformer attention + FFN linears (`linear_q/k/v/out`, `w_1`, `w_2`) with
      `DoRALinear` (if `use_dora=True`) else `LoRALinear`.
    - Wraps Conformer pointwise convolutions (`pointwise_cov1`, `pointwise_cov2`) with
      `Conv1dLoRA(..., use_dora=use_dora)`.
    - Optionally unfreezes Conformer `depthwise_conv` (k=31), encoder/xattn norms,
      `encoder.embed.0` (or `proj_encoder`), `ctc.ctc_lo`, decoder cross-attention
      (`src_attn` via DoRA/LoRA), and `decoder.output_layer` + `decoder.after_norm`.

    Returns list of wrapped module paths.
    """
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    net = _unwrap_module(model)

    existing = [name for name, mod in net.named_modules() if isinstance(mod, _PEFT_TYPES)]
    if existing:
        return existing

    for p in net.parameters():
        p.requires_grad_(False)

    linear_cls = DoRALinear if use_dora else LoRALinear
    linear_matches: list[tuple[str, nn.Linear]] = []
    conv_matches: list[tuple[str, nn.Conv1d]] = []

    for full_name, mod in net.named_modules():
        leaf = full_name.rsplit(".", 1)[-1]
        if isinstance(mod, nn.Linear):
            if full_name.startswith("encoder.encoders.") and leaf in _CONFORMER_LINEAR_LEAVES:
                linear_matches.append((full_name, mod))
            elif (
                train_dec_xattn
                and full_name.startswith("decoder.decoders.")
                and ".src_attn." in full_name
                and leaf in _XATTN_LINEAR_LEAVES
            ):
                linear_matches.append((full_name, mod))
        elif isinstance(mod, nn.Conv1d):
            if (
                full_name.startswith("encoder.encoders.")
                and leaf in _POINTWISE_CONV_LEAVES
                and mod.kernel_size == (1,)
                and mod.groups == 1
            ):
                conv_matches.append((full_name, mod))

    adapted: list[str] = []
    for full_name, lin in linear_matches:
        _set_submodule(net, full_name, linear_cls(lin, rank=rank, alpha=alpha, dropout=dropout))
        adapted.append(full_name)

    for full_name, conv in conv_matches:
        _set_submodule(
            net,
            full_name,
            Conv1dLoRA(conv, rank=rank, alpha=alpha, dropout=dropout, use_dora=use_dora),
        )
        adapted.append(full_name)

    for name, p in net.named_parameters():
        if unfreeze_dwconv and name.startswith("encoder.encoders.") and ".depthwise_conv." in name:
            p.requires_grad_(True)
        elif train_embed and (name.startswith("encoder.embed.0.") or name.startswith("proj_encoder.")):
            p.requires_grad_(True)
        elif train_ctc_head and name.startswith("ctc.ctc_lo."):
            p.requires_grad_(True)
        elif train_dec_output and (
            name.startswith("decoder.output_layer.") or name.startswith("decoder.after_norm.")
        ):
            p.requires_grad_(True)

    if unfreeze_norms:
        for mod_name, mod in net.named_modules():
            if not isinstance(mod, (nn.LayerNorm, nn.BatchNorm1d)):
                continue
            in_encoder = mod_name.startswith("encoder.encoders.") or mod_name == "encoder.after_norm"
            in_dec_xattn = (
                train_dec_xattn
                and mod_name.startswith("decoder.decoders.")
                and mod_name.endswith(".norm2")
            )
            if in_encoder or in_dec_xattn:
                for p in mod.parameters(recurse=False):
                    p.requires_grad_(True)

    return adapted


@torch.no_grad()
def merge_conv_peft(model: Any) -> list[str]:
    """Losslessly merge all `DoRALinear`, `LoRALinear`, and `Conv1dLoRA` modules back to standard layers."""
    net = _unwrap_module(model)
    peft_paths = [name for name, mod in net.named_modules() if isinstance(mod, _PEFT_TYPES)]
    for path in peft_paths:
        mod = net.get_submodule(path)
        assert isinstance(mod, _PEFT_TYPES)
        _set_submodule(net, path, mod.merge_and_unload())
    return peft_paths


def inject_conv2d_lora(
    model: Any,
    *,
    target_prefix: str = "trunk.layer4",
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.0,
    kernel_size: tuple[int, int] | None = (3, 3),
    include_1x1: bool = False,
) -> list[str]:
    """Wrap matching `nn.Conv2d` layers inside the visual frontend with `Conv2dLoRA`.

    Default targets `trunk.layer4` 3x3 convolutions (~72K trainable params on ResNet-18).
    Returns the list of adapted submodule paths relative to the frontend.
    """
    frontend, _ = _get_frontend(model)
    existing = [name for name, mod in frontend.named_modules() if isinstance(mod, Conv2dLoRA)]
    if existing:
        return existing

    targets: list[tuple[str, nn.Conv2d]] = []
    for name, mod in frontend.named_modules():
        if not isinstance(mod, nn.Conv2d):
            continue
        if target_prefix and not (name == target_prefix or name.startswith(target_prefix + ".")):
            continue
        if kernel_size is not None and not include_1x1 and tuple(mod.kernel_size) != tuple(kernel_size):
            continue
        if not include_1x1 and tuple(mod.kernel_size) == (1, 1):
            continue
        targets.append((name, mod))

    adapted: list[str] = []
    for name, conv in targets:
        _set_submodule(frontend, name, Conv2dLoRA(conv, rank=rank, alpha=alpha, dropout=dropout))
        adapted.append(name)

    return adapted


@torch.no_grad()
def merge_conv2d_lora(model: Any) -> list[str]:
    """Losslessly merge all `Conv2dLoRA` wrappers in `model` back into standard `nn.Conv2d`."""
    root = _unwrap_module(model)
    merged: list[str] = []
    found = [(name, mod) for name, mod in root.named_modules() if isinstance(mod, Conv2dLoRA)]
    for name, mod in found:
        _set_submodule(root, name, mod.merge_and_unload())
        merged.append(name)
    return merged


# ---------------------------------------------------------------------------
# 2. Decoder-LM Protection & LoRA+ Parameter Groups
# ---------------------------------------------------------------------------


def configure_decoder_protection(
    model: Any,
    freeze_dec_lm: bool = False,
    dec_lm_lr_mult: float = 0.15,
    dec_xattn_lr_mult: float = 0.5,
    dec_out_lr_mult: float = 0.5,
) -> dict[str, float]:
    """Configure soft or hard decoder-LM protection while keeping `decoder.output_layer` trainable.

    Fixes the `train_opt.py` H3 bug where `freeze_decoder_lm=True` froze `decoder.output_layer`
    and `decoder.after_norm` alongside decoder self-attention/FFN.

    - Always keeps visual frontend (`encoder.frontend.*`, `frontend.*`) and `decoder.embed.*` frozen.
    - Always keeps Conformer encoder, `ctc.ctc_lo`, decoder cross-attention (`src_attn`, `norm2`),
      `decoder.after_norm`, and `decoder.output_layer` trainable.
    - Decoder LM sublayers (`self_attn`, `feed_forward`, `norm1`, `norm3`):
        * `freeze_dec_lm=True` -> frozen (`requires_grad=False`).
        * `freeze_dec_lm=False` -> trainable with LR multiplier `dec_lm_lr_mult`.

    Returns:
        Mapping `param_name -> lr_mult` for all trainable parameters.
    """
    net = _unwrap_module(model)
    lr_mults: dict[str, float] = {}

    for name, p in net.named_parameters():
        if name.startswith(_FRONTEND_PREFIXES) or name.startswith("decoder.embed."):
            p.requires_grad_(False)
            continue

        if name.startswith("decoder.output_layer.") or name.startswith("decoder.after_norm."):
            p.requires_grad_(True)
            lr_mults[name] = float(dec_out_lr_mult)
        elif name.startswith("decoder.decoders.") and (".src_attn." in name or ".norm2." in name):
            p.requires_grad_(True)
            lr_mults[name] = float(dec_xattn_lr_mult)
        elif name.startswith("decoder."):
            if freeze_dec_lm:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                lr_mults[name] = float(dec_lm_lr_mult)
        else:
            p.requires_grad_(True)
            lr_mults[name] = 1.0

    return lr_mults


def build_protected_param_groups(
    model: Any,
    lr: float,
    lr_mults: Mapping[str, float],
    weight_decay: float = 0.03,
    *,
    no_decay_1d: bool = True,
) -> list[dict[str, Any]]:
    """Build optimizer param groups from `configure_decoder_protection` LR multipliers."""
    net = _unwrap_module(model)
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        mult = float(lr_mults.get(name, 1.0))
        lr_val = round(float(lr) * mult, 15)
        wd_val = 0.0 if (no_decay_1d and _is_no_decay(name, p)) else float(weight_decay)
        buckets.setdefault((lr_val, wd_val), []).append(p)

    return [
        {"params": params, "lr": lr_val, "weight_decay": wd_val}
        for (lr_val, wd_val), params in buckets.items()
    ]


def build_loraplus_param_groups(
    model: Any,
    lr: float,
    lr_b_mult: float = 12.0,
    weight_decay: float = 0.03,
    *,
    no_decay_1d: bool = True,
    lr_mults: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Build LoRA+ parameter groups (Hayou et al., ICML 2024).

    Assigns `lr` to `lora_A` (and base/magnitude/unfrozen params) and `lr * lr_b_mult` to
    `lora_B` matrices across `DoRALinear`, `LoRALinear`, `Conv1dLoRA`, and `Conv2dLoRA`,
    with optional 1D weight-decay exemption and per-parameter `lr_mults`.
    """
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")
    if lr_b_mult <= 0.0:
        raise ValueError(f"lr_b_mult must be > 0, got {lr_b_mult}")

    net = _unwrap_module(model)
    buckets: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        extra_mult = float(lr_mults.get(name, 1.0)) if lr_mults is not None else 1.0
        if name.endswith(".lora_B") or name.endswith(".lora_B.weight"):
            role = "lora_B"
            lr_val = round(float(lr) * float(lr_b_mult) * extra_mult, 15)
            wd_val = float(weight_decay)
        elif name.endswith(".lora_A") or name.endswith(".lora_A.weight"):
            role = "lora_A"
            lr_val = round(float(lr) * extra_mult, 15)
            wd_val = float(weight_decay)
        elif name.endswith(".magnitude"):
            role = "dora_magnitude"
            lr_val = round(float(lr) * extra_mult, 15)
            wd_val = 0.0 if no_decay_1d else float(weight_decay)
        else:
            is_nd = no_decay_1d and _is_no_decay(name, p)
            role = "other_no_decay" if is_nd else "other_decay"
            lr_val = round(float(lr) * extra_mult, 15)
            wd_val = 0.0 if is_nd else float(weight_decay)
        buckets.setdefault((role, lr_val, wd_val), []).append(p)

    return [
        {"name": role, "params": params, "lr": lr_val, "weight_decay": wd_val}
        for (role, lr_val, wd_val), params in buckets.items()
    ]


# ---------------------------------------------------------------------------
# 3. Feature-Space & Post-Layer3 Caching, Temporal CutMix, & CR-CTC Cached Loss
# ---------------------------------------------------------------------------


def _make_spatial_view(
    crops: np.ndarray,
    view_idx: int,
    rng: random.Random,
    *,
    include_flip: bool,
    crop_jitter: bool,
    photometric: float,
    vert_scale: float,
    size: int = 88,
) -> np.ndarray:
    """Create deterministic/augmented spatial view of `[T, H, W]` uint8 crops (no temporal warp)."""
    if view_idx == 0:
        return _center_crop(crops, size=size)
    if view_idx == 1 and include_flip:
        return _center_crop(crops, size=size)[:, :, ::-1].copy()

    x = crops
    if vert_scale > 0.0:
        x = _apply_affine_clip(x, rng, max_deg=0.0, max_scale=0.0, vert_scale=vert_scale)

    h, w = x.shape[1], x.shape[2]
    crop_h, crop_w = min(size, h), min(size, w)
    if crop_jitter and (h > crop_h or w > crop_w):
        dy = rng.randint(0, h - crop_h)
        dx = rng.randint(0, w - crop_w)
        x = x[:, dy : dy + crop_h, dx : dx + crop_w].copy()
    else:
        x = _center_crop(x, size=size).copy()

    if include_flip and rng.random() < 0.5:
        x = x[:, :, ::-1].copy()

    if photometric > 0.0:
        x = _apply_photometric_clip(x, rng, photometric)

    return x


@torch.no_grad()
def extract_frontend_cache(
    model: Any,
    clips: Sequence[Any] | Mapping[Any, np.ndarray],
    n_views: int = 4,
    seed: int = 0,
    batch_size: int = 16,
    include_flip: bool = True,
    crop_jitter: bool = True,
    photometric: float = 0.2,
    vert_scale: float = 0.0,
    use_bf16: bool = True,
) -> dict[Any, list[torch.Tensor]]:
    """Run frozen visual frontend ONCE across `n_views` spatial views and cache fp16 CPU features.

    Views:
      - view 0: clean center crop
      - view 1 (when `include_flip=True` and `n_views >= 2`): clean horizontal flip
      - views 2..n_views-1: spatial jitter (random crop, photometric, optional vert_scale & flip)

    Returns:
      `dict[clip_id, list[Tensor]]` where each tensor has shape `[T, 512]`, `dtype=torch.float16`,
      on CPU.
    """
    if n_views < 1:
        raise ValueError(f"n_views must be >= 1, got {n_views}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    items = _unpack_clip_items(clips)
    if not items:
        return {}

    e2e = _unwrap_module(model)
    if not getattr(e2e, "_sd_kernel_patched", False):
        patch_model_kernels(model)

    device = _model_device(model)
    was_training = e2e.training
    e2e.eval()

    rng = random.Random(seed)
    cache: dict[Any, list[torch.Tensor]] = {cid: [] for cid, _ in items}
    amp_str = "bfloat16" if use_bf16 else ""

    try:
        for view_idx in range(n_views):
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                batch_views = [
                    _make_spatial_view(
                        crops,
                        view_idx,
                        rng,
                        include_flip=include_flip,
                        crop_jitter=crop_jitter,
                        photometric=photometric,
                        vert_scale=vert_scale,
                    )
                    for _, crops in chunk
                ]
                x, lens = _prepare_batch_pixels(batch_views, device=device)
                with amp_context(str(device), amp_str):
                    feats = _run_frontend(e2e, x)  # (B, T_max, 512)
                for j, ((cid, _), length) in enumerate(zip(chunk, lens)):
                    cache[cid].append(
                        feats[j, :length].detach().to(device="cpu", dtype=torch.float16).contiguous()
                    )
    finally:
        if was_training:
            e2e.train()
            freeze_batchnorm(e2e)

    return cache


@torch.no_grad()
def _extract_post_layer3_features(
    model: Any,
    crops_list: Sequence[np.ndarray],
    *,
    dtype: torch.dtype = torch.float16,
    size: int = 88,
    batch_size: int = 8,
    to_cpu: bool = True,
) -> list[torch.Tensor]:
    """Run frozen `frontend3D + trunk.layer1..3` once, returning `[T_i, 256, H', W']` tensors."""
    if not crops_list:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    frontend, _ = _get_frontend(model)
    trunk = frontend.trunk
    device = _model_device(model)
    param_dtype = next(frontend.parameters()).dtype

    frozen_stages = (frontend.frontend3D, trunk.layer1, trunk.layer2, trunk.layer3)
    prev_modes = [m.training for m in frozen_stages]
    for m in frozen_stages:
        m.eval()

    order = sorted(range(len(crops_list)), key=lambda i: int(crops_list[i].shape[0]))
    results: list[torch.Tensor | None] = [None] * len(crops_list)

    try:
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            batch_crops = [crops_list[i] for i in batch_ids]
            x, lens = _prepare_batch_pixels(batch_crops, device=device, size=size)
            if x.dtype != param_dtype:
                x = x.to(dtype=param_dtype)

            h = frontend.frontend3D(x.unsqueeze(1))
            b, c, t_new, h_sp, w_sp = h.shape
            h2 = h.transpose(1, 2).reshape(b * t_new, c, h_sp, w_sp)
            h2 = trunk.layer1(h2)
            h2 = trunk.layer2(h2)
            h2 = trunk.layer3(h2)
            h2 = h2.view(b, t_new, h2.size(1), h2.size(2), h2.size(3))

            for bi, orig_idx in enumerate(batch_ids):
                feat = h2[bi, : lens[bi]].contiguous()
                if feat.dtype != dtype:
                    feat = feat.to(dtype=dtype)
                if to_cpu:
                    feat = feat.cpu()
                results[orig_idx] = feat
    finally:
        for m, was_training in zip(frozen_stages, prev_modes):
            m.train(was_training)

    return [t for t in results if t is not None]


@torch.no_grad()
def extract_post_layer3_cache(
    model: Any,
    clips: Sequence[Any],
    n_views: int = 4,
    seed: int = 0,
    *,
    augment_cfg: TrainConfig | None = None,
    augment_fn: Callable[[np.ndarray, random.Random], np.ndarray] | None = None,
    include_clean_view: bool = True,
    dtype: torch.dtype = torch.float16,
    batch_size: int = 8,
    size: int = 88,
    to_cpu: bool = True,
) -> list[list[torch.Tensor]]:
    """Pre-compute `n_views` post-layer3 feature tensors `[T, 256, 6, 6]` per clip.

    Runs frozen `frontend3D + trunk.layer1..3` once so trainable `layer4` (e.g., `Conv2dLoRA`)
    can train without recomputing early ResNet stages on every epoch.
    """
    if n_views < 1:
        raise ValueError(f"n_views must be >= 1, got {n_views}")
    if not clips:
        return []

    rng = random.Random(seed)
    cfg = augment_cfg if augment_cfg is not None else TrainConfig()
    should_augment_single = (augment_cfg is not None) or (augment_fn is not None)

    flat_crops: list[np.ndarray] = []
    for clip in clips:
        base_crops = _clip_to_crops(clip)
        for v in range(n_views):
            if v == 0 and (include_clean_view or (n_views == 1 and not should_augment_single)):
                view_crops = base_crops
            elif augment_fn is not None:
                view_crops = augment_fn(base_crops, rng)
            else:
                view_crops = augment_vsr(base_crops, rng, cfg)
            flat_crops.append(view_crops)

    flat_feats = _extract_post_layer3_features(
        model,
        flat_crops,
        dtype=dtype,
        size=size,
        batch_size=batch_size,
        to_cpu=to_cpu,
    )

    cache: list[list[torch.Tensor]] = []
    offset = 0
    for _ in clips:
        cache.append(flat_feats[offset : offset + n_views])
        offset += n_views
    return cache


def speed_perturb_features(
    feat_list: Sequence[torch.Tensor],
    speed_range: tuple[float, float] = (0.85, 1.15),
    min_frames_list: Sequence[int] | None = None,
    rng: random.Random | None = None,
) -> list[torch.Tensor]:
    """Apply CTC-safe linear temporal resampling (`F.interpolate`) to `[T_i, D]` feature tensors."""
    lo, hi = float(speed_range[0]), float(speed_range[1])
    if lo <= 0.0 or lo > hi:
        raise ValueError(f"Invalid speed_range: {speed_range}")
    if lo == 1.0 and hi == 1.0:
        return list(feat_list)

    r = _ensure_rng(rng)
    out: list[torch.Tensor] = []
    for i, f in enumerate(feat_list):
        if f.ndim != 2 or f.size(0) <= 0:
            raise ValueError(f"feat_list[{i}] must have shape (T>0, D), got {tuple(f.shape)}")
        t = int(f.size(0))
        min_f = int(min_frames_list[i]) if min_frames_list is not None else 8
        min_factor = min_f / max(t, 1)
        lo_eff = max(lo, min_factor)
        hi_eff = max(hi, lo_eff)
        factor = r.uniform(lo_eff, hi_eff)
        target_len = max(min_f, int(round(t * factor)))
        if target_len == t:
            out.append(f)
        else:
            f_ncl = f.float().transpose(0, 1).unsqueeze(0)  # (1, D, T)
            f_res = F.interpolate(f_ncl, size=target_len, mode="linear", align_corners=False)
            out.append(f_res.squeeze(0).transpose(0, 1).to(dtype=f.dtype))
    return out


def _pad_features_to_device(
    feat_list: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[int]]:
    """Pad variable-length `[T_i, D]` feature tensors onto `device` without GPU->CPU syncs."""
    if not feat_list:
        raise ValueError("feat_list must be non-empty")
    lens: list[int] = []
    feat_dim = int(feat_list[0].size(1))
    for i, f in enumerate(feat_list):
        if f.ndim != 2 or f.size(0) <= 0 or f.size(1) != feat_dim:
            raise ValueError(
                f"feat_list[{i}] must have shape (T>0, {feat_dim}), got {tuple(f.shape)}"
            )
        lens.append(int(f.size(0)))

    t_max = max(lens)
    b = len(feat_list)
    if all(f.device == device for f in feat_list):
        buf = torch.zeros((b, t_max, feat_dim), device=device, dtype=dtype)
        for i, (f, ti) in enumerate(zip(feat_list, lens)):
            buf[i, :ti].copy_(f.to(dtype=dtype))
        return buf, lens

    buf_cpu = torch.zeros((b, t_max, feat_dim), dtype=dtype)
    for i, (f, ti) in enumerate(zip(feat_list, lens)):
        buf_cpu[i, :ti].copy_(
            f.detach().to(device="cpu", dtype=dtype) if not f.requires_grad else f.to(device="cpu", dtype=dtype)
        )
    return buf_cpu.to(device), lens


def _apply_feature_space_augment(
    xs: torch.Tensor,
    lens: Sequence[int],
    *,
    feat_specaug: bool,
    time_mask_mult: float,
    feat_noise: float,
    rng: random.Random,
    valid_btc: torch.Tensor | None,
) -> torch.Tensor:
    """Apply adaptive time masking, channel masking, and scale-matched Gaussian noise in feature space."""
    b, t_max, d = xs.shape
    out = xs

    if feat_specaug:
        t_keep = torch.ones((b, t_max, 1), dtype=torch.bool)
        c_keep = torch.ones((b, 1, d), dtype=torch.bool)
        max_c = max(1, min(48, d // 10))
        mult = max(0.0, float(time_mask_mult))

        for i, ti in enumerate(lens):
            if ti > 2 and mult > 0.0:
                base_masks = ti // 25 + 1
                n_t = max(1, int(round(base_masks * mult)))
                max_w = max(1, min(10, max(1, ti // 5)))
                for _ in range(n_t):
                    w = rng.randint(1, max_w)
                    s = rng.randrange(ti)
                    t_keep[i, s : min(ti, s + w), 0] = False
                if not t_keep[i, :ti, 0].any():
                    t_keep[i, rng.randrange(ti), 0] = True

            n_c = 2 if mult >= 1.5 else 1
            for _ in range(n_c):
                cw = rng.randint(1, max_c)
                cs = rng.randint(0, max(0, d - cw))
                c_keep[i, 0, cs : cs + cw] = False

        t_keep_dev = t_keep.to(device=out.device)
        c_keep_dev = c_keep.to(device=out.device)

        if valid_btc is not None:
            v_f = valid_btc.to(dtype=out.dtype)
            denom = v_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            clip_mean = (out * v_f).sum(dim=1, keepdim=True) / denom
        else:
            clip_mean = out.mean(dim=1, keepdim=True)

        out = torch.where(t_keep_dev, out, clip_mean)
        out = out * c_keep_dev.to(dtype=out.dtype)

    if feat_noise > 0.0:
        if valid_btc is not None:
            v_f = valid_btc.to(dtype=torch.float32)
            denom = (v_f.sum(dim=1, keepdim=True) * float(d)).clamp_min(1.0)
            rms = ((out.detach().float() * v_f).pow(2).sum(dim=(1, 2), keepdim=True) / denom).sqrt().clamp_min(1e-6)
        else:
            rms = out.detach().float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        noise = torch.randn_like(out) * (rms * float(feat_noise)).to(dtype=out.dtype)
        out = out + noise

    if valid_btc is not None:
        out = out.masked_fill(~valid_btc, 0.0)
    return out


def _forward_conformer_from_padded(
    model: Any,
    xs: torch.Tensor,
    lens: list[int],
    inter_layers: Sequence[int] = (),
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[torch.Tensor]]:
    """Run `proj_encoder` (if any) + `encoder.embed` + Conformer layers + `after_norm`."""
    e2e = _unwrap_module(model)
    if not getattr(e2e, "_sd_kernel_patched", False):
        patch_model_kernels(model)

    encoder = e2e.encoder
    device = xs.device
    t_max = int(xs.size(1))
    lengths = torch.tensor(lens, dtype=torch.long, device=device)
    any_padded = min(lens) < t_max
    layer_mask = make_non_pad_mask(lengths, max_len=t_max) if any_padded else None
    valid_btc = layer_mask.transpose(1, 2) if layer_mask is not None else None

    if valid_btc is not None:
        xs = xs.masked_fill(~valid_btc, 0.0)

    if getattr(e2e, "frontend", None) is not None and getattr(e2e, "proj_encoder", None) is not None:
        xs = e2e.proj_encoder(xs)

    embed = encoder.embed
    out_lens = list(lens)
    if type(embed).__name__ == "Conv2dSubsampling":
        xs, layer_mask = embed(xs, layer_mask)
        if layer_mask is not None:
            valid_btc = layer_mask.transpose(1, 2)
            lengths = layer_mask.squeeze(1).sum(dim=-1, dtype=torch.long)
            out_lens = lengths.detach().cpu().tolist()
        else:
            valid_btc = None
            sub_t = int(xs[0].size(1) if isinstance(xs, tuple) else xs.size(1))
            lengths = torch.full_like(lengths, sub_t)
            out_lens = [sub_t] * len(lens)
    else:
        xs = embed(xs)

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
    return enc, lengths, out_lens, inter_outs


def _encode_from_cached_features_with_lens(
    model: Any,
    feat_list: Sequence[torch.Tensor],
    *,
    feat_specaug: bool = False,
    time_mask_mult: float = 1.0,
    speed_range: tuple[float, float] = (0.85, 1.15),
    min_frames_list: Sequence[int] | None = None,
    rng: random.Random | None = None,
    feat_noise: float = 0.0,
    inter_layers: Sequence[int] = (),
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[torch.Tensor]]:
    e2e = _unwrap_module(model)
    encoder = e2e.encoder
    r = _ensure_rng(rng)

    feats = list(feat_list)
    if encoder.training and speed_range != (1.0, 1.0):
        feats = speed_perturb_features(feats, speed_range=speed_range, min_frames_list=min_frames_list, rng=r)

    device = _model_device(model)
    dtype = _model_dtype(model)
    xs, lens = _pad_features_to_device(feats, device=device, dtype=dtype)
    t_max = int(xs.size(1))
    any_padded = min(lens) < t_max
    valid_btc = (
        make_non_pad_mask(torch.tensor(lens, dtype=torch.long, device=device), max_len=t_max).transpose(1, 2)
        if any_padded
        else None
    )

    if encoder.training and (feat_specaug or feat_noise > 0.0):
        xs = _apply_feature_space_augment(
            xs,
            lens,
            feat_specaug=feat_specaug,
            time_mask_mult=time_mask_mult,
            feat_noise=feat_noise,
            rng=r,
            valid_btc=valid_btc,
        )

    return _forward_conformer_from_padded(model, xs, lens, inter_layers=inter_layers)


def encode_from_cached_features(
    model: Any,
    feat_list: Sequence[torch.Tensor],
    *,
    feat_specaug: bool = False,
    time_mask_mult: float = 1.0,
    speed_range: tuple[float, float] = (0.85, 1.15),
    min_frames_list: Sequence[int] | None = None,
    rng: random.Random | None = None,
    feat_noise: float = 0.0,
    inter_layers: Sequence[int] = (),
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Encode cached `[T_i, 512]` frontend features through Conformer with optional feature-space augs."""
    enc, lengths, _, inter_outs = _encode_from_cached_features_with_lens(
        model,
        feat_list,
        feat_specaug=feat_specaug,
        time_mask_mult=time_mask_mult,
        speed_range=speed_range,
        min_frames_list=min_frames_list,
        rng=rng,
        feat_noise=feat_noise,
        inter_layers=inter_layers,
    )
    return enc, lengths, inter_outs


def forward_from_layer3(
    model: Any,
    l3_feats_list: Sequence[torch.Tensor],
    inter_layers: Sequence[int] = (),
    *,
    feat_specaug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Run trainable `trunk.layer4` + `avgpool` -> `[T, 512]` -> Conformer from cached layer3 features.

    Skips `frontend3D + layer1..3` AND skips padded frames through `layer4` (only valid frames
    are concatenated and passed through `layer4` + `avgpool`).
    """
    if not l3_feats_list:
        raise ValueError("l3_feats_list must be non-empty")

    e2e = _unwrap_module(model)
    if not getattr(e2e, "_sd_kernel_patched", False):
        patch_model_kernels(model)

    frontend, proj_encoder = _get_frontend(model)
    trunk = frontend.trunk
    encoder = e2e.encoder
    device = _model_device(model)
    l4_dtype = next(trunk.layer4.parameters()).dtype

    lens: list[int] = []
    moved: list[torch.Tensor] = []
    for i, feat in enumerate(l3_feats_list):
        if feat.ndim != 4 or feat.size(0) <= 0:
            raise ValueError(
                f"l3_feats_list[{i}] must have shape (T>0, C, H, W), got {tuple(feat.shape)}"
            )
        lens.append(int(feat.size(0)))
        t = feat.to(device=device, dtype=l4_dtype) if (feat.device != device or feat.dtype != l4_dtype) else feat
        moved.append(t)

    b = len(moved)
    t_max = max(lens)
    lengths = torch.tensor(lens, dtype=torch.long, device=device)
    any_padded = min(lens) < t_max
    layer_mask = make_non_pad_mask(lengths, max_len=t_max) if any_padded else None
    valid_btc = layer_mask.transpose(1, 2) if layer_mask is not None else None

    flat = moved[0] if b == 1 else torch.cat(moved, dim=0)
    h4 = trunk.layer4(flat)
    pooled = trunk.avgpool(h4).flatten(1)

    if not any_padded:
        xs = pooled.view(b, t_max, -1)
    else:
        chunks = torch.split(pooled, lens, dim=0)
        xs = pad_sequence(chunks, batch_first=True, padding_value=0.0)

    if proj_encoder is not None:
        xs = proj_encoder(xs)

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


def apply_temporal_cutmix(
    feat_list: Sequence[torch.Tensor],
    phrases: Sequence[str],
    min_frames_list: Sequence[int] | None,
    rng: random.Random,
    prob: float = 0.35,
    gap_frames: int = 2,
    max_frames: int = 160,
) -> tuple[list[torch.Tensor], list[str], list[int] | None]:
    """Concatenate pairs of clips `[f_i; mean_gap; f_j]` in feature space with probability `prob`.

    Preserves batch size `B` and caps concatenated clips at `max_frames` to keep memory bounded.
    Updates `min_frames_list` conservatively (`min_i + min_j + 1`) so CTC alignment stays valid.
    """
    b = len(feat_list)
    if len(phrases) != b:
        raise ValueError(f"phrases length ({len(phrases)}) must match feat_list length ({b})")
    if min_frames_list is not None and len(min_frames_list) != b:
        raise ValueError(
            f"min_frames_list length ({len(min_frames_list)}) must match feat_list length ({b})"
        )
    if b < 2 or prob <= 0.0:
        return (
            list(feat_list),
            list(phrases),
            list(min_frames_list) if min_frames_list is not None else None,
        )

    gap = max(0, int(gap_frames))
    out_feats: list[torch.Tensor] = []
    out_phrases: list[str] = []
    out_mins: list[int] | None = [] if min_frames_list is not None else None

    for i in range(b):
        fi = feat_list[i]
        pi = phrases[i]
        mi = int(min_frames_list[i]) if min_frames_list is not None else 0

        if rng.random() < prob:
            ti = int(fi.size(0))
            candidates = [
                j
                for j in range(b)
                if j != i and (ti + gap + int(feat_list[j].size(0))) <= max_frames
            ]
            if candidates:
                j = rng.choice(candidates)
                fj = feat_list[j].to(device=fi.device, dtype=fi.dtype)
                if gap > 0:
                    mean_vec = 0.5 * (
                        fi.float().mean(dim=0, keepdim=True) + fj.float().mean(dim=0, keepdim=True)
                    )
                    gap_t = mean_vec.to(device=fi.device, dtype=fi.dtype).expand(gap, -1)
                    cat_f = torch.cat([fi, gap_t, fj], dim=0)
                else:
                    cat_f = torch.cat([fi, fj], dim=0)
                cat_p = f"{pi.strip()} {phrases[j].strip()}".strip()
                out_feats.append(cat_f)
                out_phrases.append(cat_p)
                if out_mins is not None and min_frames_list is not None:
                    out_mins.append(mi + int(min_frames_list[j]) + 1)
                continue

        out_feats.append(fi)
        out_phrases.append(pi)
        if out_mins is not None:
            out_mins.append(mi)

    return out_feats, out_phrases, out_mins


def _compute_batched_ctc_loss(
    log_p_btv: torch.Tensor,
    ys: Sequence[torch.Tensor],
    lens_list: Sequence[int],
    min_ctc_list: Sequence[int],
    *,
    num_views: int,
    length_norm: bool,
) -> torch.Tensor:
    """Compute batched CTC loss on CPU in ONE transfer, returning `(num_views, B)` on input device."""
    device = log_p_btv.device
    b = len(ys)
    k = int(num_views)
    log_p_cpu = log_p_btv.transpose(0, 1).cpu()  # (T_max, K*B, V)

    in_lens_cpu = torch.tensor(lens_list, dtype=torch.long)
    tgt_lens_cpu = torch.tensor([int(y.numel()) for y in ys], dtype=torch.long)
    valid_base = [
        i for i in range(b) if tgt_lens_cpu[i] > 0 and int(in_lens_cpu[i].item()) >= min_ctc_list[i]
    ]

    if not valid_base:
        ctc_all = torch.zeros((k, b), dtype=torch.float32, device=device) + (log_p_btv.sum() * 0.0)
    elif len(valid_base) == b:
        targets_cat = torch.cat(list(ys))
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
        valid_all = [v_idx * b + i for v_idx in range(k) for i in valid_base]
        targets_valid = torch.cat([ys[i] for i in valid_base])
        targets_in = targets_valid if k == 1 else targets_valid.repeat(k)
        in_lens_v = in_lens_cpu[valid_base]
        tgt_lens_v = tgt_lens_cpu[valid_base]
        in_lens_in = in_lens_v if k == 1 else in_lens_v.repeat(k)
        tgt_lens_in = tgt_lens_v if k == 1 else tgt_lens_v.repeat(k)
        ctc_vals = F.ctc_loss(
            log_p_cpu[:, valid_all, :],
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
    return ctc_all


def loss_batch_cached(
    model: Any,
    feat_list: Sequence[torch.Tensor],
    phrases: Sequence[str],
    *,
    token_cache: dict[str, list[int]] | None = None,
    ctc_weight: float = 0.1,
    smoothing: float = 0.1,
    length_norm: bool = True,
    cr_ctc_alpha: float = 0.0,
    cr_time_mask_mult: float = 2.5,
    teacher_logits_list: Sequence[torch.Tensor] | None = None,
    distill_alpha: float = 0.0,
    distill_temp: float = 2.0,
    sample_weights: Sequence[float] | torch.Tensor | np.ndarray | None = None,
    speed_range: tuple[float, float] = (0.85, 1.15),
    feat_specaug: bool = True,
    feat_noise: float = 0.02,
    rng: random.Random | None = None,
    amp_dtype: str = "bfloat16",
) -> torch.Tensor:
    """Hybrid AED + CTC + optional CR-CTC / LwF loss on cached `[T, 512]` frontend features."""
    b = len(feat_list)
    if b == 0:
        raise ValueError("feat_list must be non-empty")
    if len(phrases) != b:
        raise ValueError(f"phrases length ({len(phrases)}) must match feat_list length ({b})")
    if cr_ctc_alpha < 0.0:
        raise ValueError(f"cr_ctc_alpha must be >= 0.0, got {cr_ctc_alpha}")
    if teacher_logits_list is not None and len(teacher_logits_list) != b:
        raise ValueError(
            f"teacher_logits_list length ({len(teacher_logits_list)}) must match batch size ({b})"
        )

    e2e = _unwrap_module(model)
    if not getattr(e2e, "_sd_kernel_patched", False):
        patch_model_kernels(model)

    r = _ensure_rng(rng)
    device = _model_device(model)
    dtype = _model_dtype(model)

    ys: list[torch.Tensor] = []
    min_ctc_list: list[int] = []
    for p in phrases:
        if token_cache is not None and p in token_cache:
            toks = token_cache[p]
        else:
            toks = model.tokenize(p)
            if token_cache is not None:
                token_cache[p] = toks
        y = torch.tensor(toks, dtype=torch.long)
        ys.append(y)
        min_ctc_list.append(_min_ctc_input_length(y))

    min_frames_list = [max(8, m) for m in min_ctc_list]
    eos = torch.tensor([model.eos], dtype=torch.long)
    att_weight = 1.0 - float(ctc_weight)
    use_cr = float(cr_ctc_alpha) > 0.0
    use_kd = float(distill_alpha) > 0.0 and teacher_logits_list is not None
    amp_str = amp_dtype or ""

    if use_cr:
        shared_feats = list(feat_list)
        if e2e.encoder.training and speed_range != (1.0, 1.0):
            shared_feats = speed_perturb_features(
                shared_feats,
                speed_range=speed_range,
                min_frames_list=min_frames_list,
                rng=r,
            )
        xs_base, lens_base = _pad_features_to_device(shared_feats, device=device, dtype=dtype)
        t_max_base = int(xs_base.size(1))
        lengths_base = torch.tensor(lens_base, dtype=torch.long, device=device)
        valid_base_btc = (
            make_non_pad_mask(lengths_base, max_len=t_max_base).transpose(1, 2)
            if min(lens_base) < t_max_base
            else None
        )
        if e2e.encoder.training and (feat_specaug or feat_noise > 0.0):
            xs1 = _apply_feature_space_augment(
                xs_base,
                lens_base,
                feat_specaug=feat_specaug,
                time_mask_mult=cr_time_mask_mult,
                feat_noise=feat_noise,
                rng=r,
                valid_btc=valid_base_btc,
            )
            xs2 = _apply_feature_space_augment(
                xs_base,
                lens_base,
                feat_specaug=feat_specaug,
                time_mask_mult=cr_time_mask_mult,
                feat_noise=feat_noise,
                rng=r,
                valid_btc=valid_base_btc,
            )
        else:
            xs1, xs2 = xs_base, xs_base

        xs_2b = torch.cat([xs1, xs2], dim=0)
        lens_2b_in = lens_base + lens_base
        with amp_context(str(device), amp_str):
            enc_all, lengths_all, lens_2b_out, _ = _forward_conformer_from_padded(
                model, xs_2b, lens_2b_in
            )
        lens_list = lens_2b_out[:b]
        lengths_single = lengths_all[:b]
        num_views = 2
    else:
        with amp_context(str(device), amp_str):
            enc_all, lengths_single, lens_list, _ = _encode_from_cached_features_with_lens(
                model,
                feat_list,
                feat_specaug=feat_specaug,
                time_mask_mult=1.0,
                speed_range=speed_range,
                min_frames_list=min_frames_list,
                rng=r,
                feat_noise=feat_noise,
            )
        lengths_all = lengths_single
        num_views = 1

    t_max = int(enc_all.size(1))
    any_padded = min(lens_list) < t_max
    enc_mask_all = make_non_pad_mask(lengths_all, max_len=t_max) if any_padded else None

    per_sample = torch.zeros(b, dtype=torch.float32, device=device)

    if att_weight > 0.0 or use_kd:
        inp_single = pad_sequence(
            [torch.cat([eos, y]) for y in ys], batch_first=True, padding_value=model.eos
        ).to(device)
        out_single = pad_sequence(
            [torch.cat([y, eos]) for y in ys], batch_first=True, padding_value=-1
        ).to(device)
        inp = inp_single if num_views == 1 else inp_single.repeat(2, 1)
        out = out_single if num_views == 1 else out_single.repeat(2, 1)
        tgt_mask = subsequent_mask(inp.size(1), device=device).unsqueeze(0)

        with amp_context(str(device), amp_str):
            logits, _ = e2e.decoder(inp, tgt_mask, enc_all, enc_mask_all)

        logits_f = logits.float()
        valid_tok = out != -1
        token_counts = valid_tok.sum(dim=1).clamp_min(1).to(dtype=torch.float32)

        if att_weight > 0.0:
            ce_tokens = F.cross_entropy(
                logits_f.reshape(-1, logits_f.size(-1)),
                out.reshape(-1),
                ignore_index=-1,
                label_smoothing=smoothing,
                reduction="none",
            ).view(num_views * b, -1)
            att_all = ce_tokens.sum(dim=1)
            if length_norm:
                att_all = att_all / token_counts
            att_per_sample = att_all if num_views == 1 else att_all.view(2, b).mean(dim=0)
            per_sample = per_sample + att_weight * att_per_sample

        if use_kd and teacher_logits_list is not None:
            teacher_pad_single = pad_sequence(
                list(teacher_logits_list), batch_first=True, padding_value=0.0
            ).to(device=device, dtype=torch.float32)
            teacher_pad = (
                teacher_pad_single if num_views == 1 else teacher_pad_single.repeat(2, 1, 1)
            )
            kd_tokens = distill_kl_loss(
                logits_f, teacher_pad, mask=valid_tok, temp=distill_temp, reduction="none"
            )
            kd_all = kd_tokens.sum(dim=1)
            if length_norm:
                kd_all = kd_all / token_counts
            kd_per_sample = kd_all if num_views == 1 else kd_all.view(2, b).mean(dim=0)
            per_sample = per_sample + float(distill_alpha) * kd_per_sample

    cr_loss: torch.Tensor | None = None
    if float(ctc_weight) > 0.0 or use_cr:
        ctc_mod = e2e.ctc
        with amp_context(str(device), amp_str):
            ctc_logits = ctc_mod.ctc_lo(ctc_mod.dropout(enc_all))
        log_p_all = F.log_softmax(ctc_logits.float(), dim=-1)

        if float(ctc_weight) > 0.0:
            ctc_all = _compute_batched_ctc_loss(
                log_p_all,
                ys,
                lens_list,
                min_ctc_list,
                num_views=num_views,
                length_norm=length_norm,
            )
            ctc_per_sample = ctc_all[0] if num_views == 1 else ctc_all.mean(dim=0)
            per_sample = per_sample + float(ctc_weight) * ctc_per_sample

        if use_cr:
            log_p1, log_p2 = log_p_all[:b], log_p_all[b:]
            cr_loss = cr_ctc_kl_loss(log_p1, log_p2, lengths_single)

    if sample_weights is None:
        total = per_sample.mean()
    else:
        w = torch.as_tensor(sample_weights, dtype=torch.float32, device=device)
        if w.shape != (b,):
            raise ValueError(f"sample_weights must have shape ({b},), got {tuple(w.shape)}")
        total = (per_sample * w).sum() / w.sum().clamp_min(1e-12)

    if cr_loss is not None:
        total = total + float(cr_ctc_alpha) * cr_loss
    return total


# ---------------------------------------------------------------------------
# 4. LiNeS Block-Wise WiSE-FT & Soft Phrase Balancing
# ---------------------------------------------------------------------------


def _lines_alpha_for_key(
    key: str,
    *,
    alpha_enc: float,
    alpha_conv: float,
    alpha_dec_xattn: float,
    alpha_dec_lm: float,
    alpha_head: float,
) -> float:
    if ".conv_module." in key:
        return alpha_conv
    if key.startswith("ctc.ctc_lo.") or key.startswith("decoder.output_layer.") or key.startswith("decoder.after_norm."):
        return alpha_head
    if key.startswith("decoder.decoders.") and (".src_attn." in key or ".norm2." in key):
        return alpha_dec_xattn
    if key.startswith("decoder."):
        return alpha_dec_lm
    return alpha_enc


@torch.no_grad()
def lines_wise_ft_merge(
    tuned: Mapping[str, torch.Tensor],
    start: Mapping[str, torch.Tensor],
    alpha_enc: float = 0.95,
    alpha_conv: float = 1.0,
    alpha_dec_xattn: float = 0.85,
    alpha_dec_lm: float = 0.65,
    alpha_head: float = 0.85,
) -> dict[str, torch.Tensor]:
    """LiNeS block-wise WiSE-FT interpolation between `tuned` and pretrained `start` weights.

    Applies distinct retention weights `alpha` per architectural block:
      - Conformer conv modules (`.conv_module.`): `alpha_conv`
      - Output heads (`ctc.ctc_lo.`, `decoder.output_layer.`, `decoder.after_norm.`): `alpha_head`
      - Decoder cross-attention (`decoder.decoders.*.{src_attn,norm2}.`): `alpha_dec_xattn`
      - Decoder LM (`decoder.*` remaining): `alpha_dec_lm`
      - Encoder / remaining blocks: `alpha_enc`
    """
    for label, val in (
        ("alpha_enc", alpha_enc),
        ("alpha_conv", alpha_conv),
        ("alpha_dec_xattn", alpha_dec_xattn),
        ("alpha_dec_lm", alpha_dec_lm),
        ("alpha_head", alpha_head),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{label} must be in [0, 1], got {val}")

    merged: dict[str, torch.Tensor] = {}
    for k, v in tuned.items():
        if k not in start or not v.is_floating_point():
            merged[k] = v.detach().cpu().clone()
            continue
        alpha = _lines_alpha_for_key(
            k,
            alpha_enc=float(alpha_enc),
            alpha_conv=float(alpha_conv),
            alpha_dec_xattn=float(alpha_dec_xattn),
            alpha_dec_lm=float(alpha_dec_lm),
            alpha_head=float(alpha_head),
        )
        if alpha == 1.0:
            merged[k] = v.detach().cpu().clone()
        elif alpha == 0.0:
            merged[k] = start[k].detach().cpu().to(dtype=v.dtype).clone()
        else:
            v_f = v.detach().float().cpu()
            s_f = start[k].detach().float().cpu()
            merged[k] = (alpha * v_f + (1.0 - alpha) * s_f).to(dtype=v.dtype)
    return merged


def compute_soft_phrase_weights(
    clips: Sequence[Any],
    *,
    power: float = 0.5,
    mouthed_weight: float = 1.0,
) -> list[float]:
    """Compute soft inverse-frequency per-clip weights (`count ** -power`), normalized to mean 1.0.

    Softly balances repeated `classifier` clips against 1x commands/requests without discarding
    their valuable extra mouthed takes (`power=0.0` is uniform; `power=0.5` is square-root
    balancing; `power=1.0` is exact inverse-frequency balancing).
    """
    if power < 0.0:
        raise ValueError(f"power must be >= 0.0, got {power}")
    if mouthed_weight <= 0.0:
        raise ValueError(f"mouthed_weight must be > 0.0, got {mouthed_weight}")

    n = len(clips)
    if n == 0:
        return []

    metas = [_clip_meta(c) for c in clips]
    counts = Counter(str(m.get("phrase", "")).strip().lower() for m in metas)

    weights: list[float] = []
    for m in metas:
        key = str(m.get("phrase", "")).strip().lower()
        w = float(counts[key]) ** (-float(power)) if power > 0.0 else 1.0
        if mouthed_weight != 1.0 and m.get("mode") == "mouthed":
            w *= float(mouthed_weight)
        weights.append(w)

    total = sum(weights)
    if total <= 0.0:
        return [1.0] * n
    scale = n / total
    return [w * scale for w in weights]


# ---------------------------------------------------------------------------
# 5. CPU-Only GNMT Length-De-Biased Pool-15 N-Best Rescorer
# ---------------------------------------------------------------------------


def _resolve_gnmt_lm_terms(
    hyps: Sequence[str],
    lm_or_scores: Any,
    *,
    tokenizer: Callable[[str], Sequence[Any]] | None,
    gnmt_gamma: float,
) -> dict[str, tuple[float, int]]:
    """Return `{norm_hyp: (lm_gnmt_score, n_words)}` for each unique normalized hypothesis."""
    out: dict[str, tuple[float, int]] = {}
    if not hyps:
        return out

    if lm_or_scores is None:
        for h in hyps:
            out[h] = (0.0, len(_words(h)))
        return out

    if isinstance(lm_or_scores, Mapping):
        for h in hyps:
            nw = len(_words(h))
            entry = lm_or_scores.get(h)
            if entry is None:
                out[h] = (0.0, nw)
            elif isinstance(entry, Mapping):
                if "lm_gnmt" in entry and gnmt_gamma == 0.7:
                    lm_gnmt = float(entry["lm_gnmt"])
                else:
                    raw = float(entry.get("lm_raw", 0.0))
                    n_tok = float(entry.get("n_tokens", len(tokenizer(h)) if tokenizer else nw))
                    denom = ((5.0 + n_tok) / 6.0) ** gnmt_gamma
                    lm_gnmt = raw / denom
                nw_eff = int(entry.get("n_words", nw))
                out[h] = (lm_gnmt, nw_eff)
            else:
                raw = float(entry)
                n_tok = float(len(tokenizer(h)) if tokenizer else nw)
                denom = ((5.0 + n_tok) / 6.0) ** gnmt_gamma
                out[h] = (raw / denom, nw)
        return out

    if callable(lm_or_scores):
        raw_vals = lm_or_scores(hyps)
        raw_list = (
            raw_vals.detach().cpu().tolist()
            if isinstance(raw_vals, torch.Tensor)
            else [float(v) for v in raw_vals]
        )
        tok_fn = tokenizer
    else:
        # Chaplin-like model exposing .tokenize() and LM (scored via fast_decode.lm_log_probs)
        raw_list = lm_log_probs(lm_or_scores, hyps).tolist()
        tok_fn = tokenizer if tokenizer is not None else getattr(lm_or_scores, "tokenize", None)

    for h, raw in zip(hyps, raw_list):
        nw = len(_words(h))
        n_tok = float(len(tok_fn(h))) if tok_fn is not None else float(nw)
        denom = ((5.0 + n_tok) / 6.0) ** gnmt_gamma
        out[h] = (float(raw) / denom, nw)
    return out


def gnmt_pool_rescore(
    system_nbests: Sequence[Sequence[str]] | Mapping[str, Sequence[str]],
    lm_or_scores: Any = None,
    *,
    system_weights: Sequence[float] | Mapping[str, float] | None = None,
    rank_temp: float = 2.0,
    lm_alpha: float = 0.06,
    word_bonus: float = 0.15,
    gnmt_gamma: float = 0.7,
    top_k: int = 5,
    tokenizer: Callable[[str], Sequence[Any]] | None = None,
    return_scores: bool = False,
) -> list[str] | list[tuple[str, float]]:
    """GNMT length-de-biased Pool-15 N-best rescorer (strictly general, 0 command-list leakage).

    Combines multi-system N-best hypotheses (e.g., Chaplin + Auto-AVSR + Together, up to
    `top_k` each) via exponential rank decay, then rescores with GNMT length-normalized LM
    log-probability and a mild word bonus to cancel short-phrase TED-talk LM bias:

        P_pool(h)  propto  sum_{s, k: h_{s,k} == h} w_s * exp(-k / rank_temp)
        lm_gnmt(h) = log P_LM(h, <eos>) / (((5 + n_tokens(h)) / 6) ** gnmt_gamma)
        score(h)   = log P_pool(h) + lm_alpha * lm_gnmt(h) + word_bonus * n_words(h)

    Args:
        system_nbests: sequence of per-system N-best hypothesis lists (e.g.
            `[chaplin_nbest, auto_avsr_nbest, together_nbest]`) or mapping `system_name -> nbest`.
        lm_or_scores: one of:
            - Chaplin-like model object (scored on CPU via `fast_decode.lm_log_probs`)
            - callable `(texts) -> raw_lm_log_probs`
            - mapping `norm_text -> raw_log_prob` or `norm_text -> {"lm_raw", "n_tokens", ...}`
            - `None` (pure rank-pooled consensus + optional `word_bonus`, zero LM term)
        system_weights: weights per system. Defaults to `(0.20, 0.30, 0.50)` when 3 systems
            are supplied (Chaplin, Auto-AVSR, Together) and uniform `1/M` otherwise.
        rank_temp: rank-decay temperature (`> 0`, default `2.0`).
        lm_alpha: weight on GNMT-normalized LM score (default `0.06`).
        word_bonus: linear per-word bonus countering LM length bias (default `0.15`).
        gnmt_gamma: GNMT length normalization exponent (default `0.7`).
        top_k: maximum hypotheses taken per system (default `5`).
        tokenizer: optional callable `(text) -> tokens` for subword length in GNMT denominator.
        return_scores: if `True`, return `[(hyp, score), ...]` instead of `[hyp, ...]`.

    Returns:
        Deduplicated hypotheses sorted best-first (or `(hyp, score)` pairs when `return_scores=True`).
    """
    if rank_temp <= 0.0:
        raise ValueError(f"rank_temp must be > 0, got {rank_temp}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    if isinstance(system_nbests, Mapping):
        names = list(system_nbests.keys())
        nbest_lists = [list(system_nbests[k]) for k in names]
        if system_weights is None:
            if names == ["chaplin", "auto_avsr", "together"]:
                weights = [0.20, 0.30, 0.50]
            elif len(names) == 3:
                weights = [0.20, 0.30, 0.50]
            else:
                weights = [1.0 / max(1, len(names))] * len(names)
        elif isinstance(system_weights, Mapping):
            weights = [float(system_weights.get(k, 0.0)) for k in names]
        else:
            weights = [float(w) for w in system_weights]
    else:
        nbest_lists = [list(nb) for nb in system_nbests]
        if system_weights is None:
            weights = [0.20, 0.30, 0.50] if len(nbest_lists) == 3 else [1.0 / max(1, len(nbest_lists))] * len(nbest_lists)
        elif isinstance(system_weights, Mapping):
            raise TypeError("system_weights mapping requires system_nbests to be a mapping")
        else:
            weights = [float(w) for w in system_weights]

    if len(weights) != len(nbest_lists):
        raise ValueError(
            f"system_weights length ({len(weights)}) must match system_nbests ({len(nbest_lists)})"
        )

    mass: dict[str, float] = {}
    for ws, nb in zip(weights, nbest_lists):
        if ws <= 0.0:
            continue
        for k, raw_h in enumerate(nb[:top_k]):
            h = " ".join(_words(raw_h))
            if not h:
                continue
            mass[h] = mass.get(h, 0.0) + ws * math.exp(-k / float(rank_temp))

    if not mass:
        return []

    total_mass = sum(mass.values()) or 1.0
    probs = {h: w / total_mass for h, w in mass.items()}
    unique_hyps = list(probs.keys())

    lm_terms = _resolve_gnmt_lm_terms(
        unique_hyps,
        lm_or_scores,
        tokenizer=tokenizer,
        gnmt_gamma=float(gnmt_gamma),
    )

    scored: list[tuple[str, float, float]] = []
    for h in unique_hyps:
        lm_gnmt, n_words = lm_terms[h]
        p = probs[h]
        score = math.log(max(p, 1e-12)) + float(lm_alpha) * lm_gnmt + float(word_bonus) * n_words
        scored.append((h, score, p))

    scored.sort(key=lambda item: (round(item[1], 12), item[2]), reverse=True)
    if return_scores:
        return [(h, s) for h, s, _ in scored]
    return [h for h, _, _ in scored]
