"""Frontier VSR/ASR adaptation primitives for Silent Dive.

Self-contained, modular implementations of research-backed fine-tuning
techniques (optimizers, schedules, LLRD, decoupled L2-SP, lossless LoRA,
VSR data augmentations, sample reweighting, R-Drop/KD losses, SAM, and
weight-space averaging). Designed to plug cleanly into training loops and
batched kernels without importing `kernels.py` at module load time.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, fields
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FROZEN_PREFIXES",
    "TrainConfig",
    "augment_vsr",
    "compute_sample_weights",
    "configure_trainable_params",
    "freeze_batchnorm",
    "override_dropout",
    "build_param_groups",
    "build_optimizer",
    "build_scheduler",
    "apply_l2_sp",
    "LoRALinear",
    "inject_lora",
    "merge_lora",
    "zeropower_via_newtonschulz5",
    "MuonHybridOptimizer",
    "ScheduleFreeAdamW",
    "sam_first_step",
    "sam_second_step",
    "WeightEMA",
    "WeightSWA",
    "wise_ft_merge",
    "rdrop_kl_loss",
    "cr_ctc_kl_loss",
    "distill_kl_loss",
    "bucket_batches",
    "amp_context",
]

FROZEN_PREFIXES = ("encoder.frontend.", "frontend.", "decoder.embed.")
_HEAD_PREFIXES = ("ctc.ctc_lo.", "decoder.output_layer.")
_FRONTEND_PREFIXES = ("encoder.frontend.", "frontend.")
_ENC_LAYER_RE = re.compile(r"^encoder\.encoders\.(\d+)\.")
_DEC_LAYER_RE = re.compile(r"^decoder\.decoders\.(\d+)\.")
_TRUNK_LAYER_RE = re.compile(r"^(?:encoder\.)?frontend\.trunk\.layer(\d+)\.")

_VALID_OPTIMIZERS = ("adamw", "schedule_free", "muon_hybrid")
_VALID_SCHEDULES = ("onecycle", "onecycle_fix", "cosine", "wsd")
_VALID_UNFREEZE = ("", "layer4", "layer34", "all")
_VALID_LORA_SCOPES = ("all", "encoder", "enc_xattn")
_VALID_AMP_DTYPES = ("", "float16", "bfloat16")


@dataclass
class TrainConfig:
    """Serializable configuration capturing every VSR fine-tuning knob.

    Defaults match the baseline `tune.py` training recipe so turning all
    experimental flags off reproduces baseline behavior.
    """

    # Core
    epochs: int = 8
    lr: float = 5e-5
    batch_size: int = 8
    grad_accum: int = 1
    ctc_weight: float = 0.1
    smoothing: float = 0.1
    grad_clip: float = 5.0
    weight_decay: float = 0.03
    betas: tuple[float, float] = (0.9, 0.98)

    # Optimizer & Schedule
    optimizer: str = "adamw"
    schedule: str = "onecycle"
    warmup_frac: float = 0.2
    min_lr_ratio: float = 0.05
    no_decay_1d: bool = False
    l2_sp: float = 0.0
    llrd: float = 1.0
    head_lr_mult: float = 1.0
    decoder_lr_mult: float = 1.0
    freeze_decoder_lm: bool = False
    unfreeze_frontend: str = ""
    frontend_lr_mult: float = 0.1
    sam_rho: float = 0.0

    # PEFT / Architecture
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = (
        "linear_q",
        "linear_k",
        "linear_v",
        "linear_out",
        "w_1",
        "w_2",
    )
    lora_scope: str = "all"
    lora_train_heads: bool = True
    dropout_rate: float | None = None

    # Loss & Regularization
    length_norm: bool = False
    inter_layers: tuple[int, ...] = ()
    inter_ctc_weight: float = 0.0
    rdrop_alpha: float = 0.0
    cr_ctc_alpha: float = 0.0
    distill_alpha: float = 0.0
    distill_temp: float = 2.0

    # Data Augmentation & Sampling
    speed_range: tuple[float, float] = (0.8, 1.2)
    safe_speed: bool = False
    spatial_cutout: int = 0
    photometric: float = 0.0
    affine_deg: float = 0.0
    affine_scale: float = 0.0
    vert_scale: float = 0.0
    frame_drop: float = 0.0
    feat_specaug: bool = False
    adaptive_timemask: bool = False
    temporal_jitter: int = 0
    balance_phrases: bool = False
    mouthed_weight: float = 1.0
    two_stage_mouthed_epochs: int = 0

    # Weight-Space Averaging
    ema_decay: float = 0.0
    swa_last_epochs: int = 0
    wise_ft_alpha: float = 1.0

    # Compute
    batched: bool = True
    bucket_by_length: bool = True
    amp_dtype: str = ""

    def __post_init__(self) -> None:
        self.betas = (float(self.betas[0]), float(self.betas[1]))
        self.lora_targets = tuple(str(t) for t in self.lora_targets)
        self.inter_layers = tuple(int(i) for i in self.inter_layers)
        self.speed_range = (float(self.speed_range[0]), float(self.speed_range[1]))

        if self.optimizer not in _VALID_OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {_VALID_OPTIMIZERS}, got {self.optimizer!r}")
        if self.schedule not in _VALID_SCHEDULES:
            raise ValueError(f"schedule must be one of {_VALID_SCHEDULES}, got {self.schedule!r}")
        if self.unfreeze_frontend not in _VALID_UNFREEZE:
            raise ValueError(
                f"unfreeze_frontend must be one of {_VALID_UNFREEZE}, got {self.unfreeze_frontend!r}"
            )
        if self.lora_scope not in _VALID_LORA_SCOPES:
            raise ValueError(
                f"lora_scope must be one of {_VALID_LORA_SCOPES}, got {self.lora_scope!r}"
            )
        if self.cr_ctc_alpha < 0.0:
            raise ValueError(f"cr_ctc_alpha must be >= 0.0, got {self.cr_ctc_alpha}")
        if not (0.0 <= self.vert_scale < 1.0):
            raise ValueError(f"vert_scale must be in [0, 1), got {self.vert_scale}")
        if not (0.0 <= self.frame_drop < 1.0):
            raise ValueError(f"frame_drop must be in [0, 1), got {self.frame_drop}")
        if self.epochs < 0:
            raise ValueError(f"epochs must be >= 0, got {self.epochs}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if not (0.0 <= self.warmup_frac <= 1.0):
            raise ValueError(f"warmup_frac must be in [0, 1], got {self.warmup_frac}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if self.grad_clip < 0.0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if not (0.0 <= self.betas[0] < 1.0 and 0.0 <= self.betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {self.betas}")
        if self.amp_dtype not in _VALID_AMP_DTYPES:
            raise ValueError(f"amp_dtype must be one of {_VALID_AMP_DTYPES}, got {self.amp_dtype!r}")
        if self.speed_range[0] <= 0 or self.speed_range[0] > self.speed_range[1]:
            raise ValueError(f"invalid speed_range: {self.speed_range}")
        if not (0.0 <= self.wise_ft_alpha <= 1.0):
            raise ValueError(f"wise_ft_alpha must be in [0, 1], got {self.wise_ft_alpha}")

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-friendly dictionary."""
        d = asdict(self)
        for key in ("betas", "lora_targets", "inter_layers", "speed_range"):
            d[key] = list(d[key])
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainConfig:
        """Construct a `TrainConfig` from a dictionary (ignoring unknown keys if none, raising on bad keys)."""
        valid = {f.name for f in fields(cls)}
        unknown = set(data) - valid
        if unknown:
            raise ValueError(f"Unknown TrainConfig fields: {sorted(unknown)}")
        return cls(**dict(data))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> TrainConfig:
        return cls.from_dict(json.loads(raw))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _unwrap_module(model: Any) -> nn.Module:
    if isinstance(model, nn.Module):
        return model
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    raise TypeError(f"Expected an nn.Module or wrapper with `.model`, got {type(model).__name__}")


def _clip_meta(clip: Any) -> Mapping[str, Any]:
    meta = getattr(clip, "meta", None)
    if isinstance(meta, Mapping):
        return meta
    if isinstance(clip, Mapping):
        return clip
    raise TypeError(f"Expected Clip with `.meta` dict or Mapping, got {type(clip).__name__}")


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    return param.ndim <= 1 or name.endswith(".bias") or "pos_bias" in name


def _is_muon_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim != 2 or min(param.shape) < 2:
        return False
    lower = name.lower()
    if any(tok in lower for tok in ("embed", "proj_encoder", "ctc_lo", "output_layer", "lm_head", "pos_bias")):
        return False
    return True


def _is_frontend_unfrozen(name: str, unfreeze_frontend: str) -> bool:
    if not name.startswith(_FRONTEND_PREFIXES):
        return True
    if unfreeze_frontend == "":
        return False
    if unfreeze_frontend == "all":
        return True
    m = _TRUNK_LAYER_RE.match(name)
    if not m:
        return False
    layer_num = int(m.group(1))
    if unfreeze_frontend == "layer4":
        return layer_num == 4
    if unfreeze_frontend == "layer34":
        return layer_num in (3, 4)
    return False


# ---------------------------------------------------------------------------
# Data augmentation & sample weighting
# ---------------------------------------------------------------------------


def _apply_temporal_jitter(
    crops: np.ndarray,
    rng: random.Random,
    max_jitter: int,
    min_frames: int,
) -> np.ndarray:
    """Randomly trim or edge-pad start and end by up to `max_jitter` frames."""
    n = len(crops)
    if max_jitter <= 0 or n == 0:
        return crops
    # Positive delta trims from that side; negative delta repeats the boundary frame.
    d_start = rng.randint(-max_jitter, max_jitter)
    d_end = rng.randint(-max_jitter, max_jitter)

    # Cap trimming so we never drop below min_frames (or 1 frame if clip is shorter).
    floor_len = min(n, max(1, min_frames))
    max_trim = max(0, n - floor_len)
    pos_start = max(0, d_start)
    pos_end = max(0, d_end)
    if pos_start + pos_end > max_trim:
        if max_trim == 0:
            d_start = min(0, d_start)
            d_end = min(0, d_end)
        else:
            # Trim start first, then whatever remains for end.
            pos_start = min(pos_start, max_trim)
            pos_end = min(pos_end, max_trim - pos_start)
            if d_start > 0:
                d_start = pos_start
            if d_end > 0:
                d_end = pos_end

    start_idx = max(0, d_start)
    end_idx = n - max(0, d_end)
    out = crops[start_idx:end_idx]

    pad_left = max(0, -d_start)
    pad_right = max(0, -d_end)
    if pad_left > 0 or pad_right > 0:
        parts = []
        if pad_left > 0:
            parts.append(np.repeat(out[:1], pad_left, axis=0))
        parts.append(out)
        if pad_right > 0:
            parts.append(np.repeat(out[-1:], pad_right, axis=0))
        out = np.concatenate(parts, axis=0)
    return out


def _apply_frame_drop(
    crops: np.ndarray,
    rng: random.Random,
    drop_prob: float,
    min_frames: int,
) -> np.ndarray:
    """Randomly drop frames with probability `drop_prob`, keeping at least `min_frames`."""
    n = len(crops)
    floor_len = min(n, max(1, min_frames))
    if drop_prob <= 0.0 or n <= floor_len:
        return crops
    keep: list[int] = []
    dropped: list[int] = []
    for i in range(n):
        if rng.random() >= drop_prob:
            keep.append(i)
        else:
            dropped.append(i)
    if len(keep) < floor_len:
        keep.extend(rng.sample(dropped, floor_len - len(keep)))
        keep.sort()
    if len(keep) == n:
        return crops
    return crops[keep]


def _apply_affine_clip(
    crops: np.ndarray,
    rng: random.Random,
    max_deg: float,
    max_scale: float,
    vert_scale: float = 0.0,
) -> np.ndarray:
    """Apply a clip-consistent small 2D rotation + scale (+ optional vertical scale) around mouth center."""
    import cv2

    angle = rng.uniform(-max_deg, max_deg) if max_deg > 0.0 else 0.0
    scale = 1.0 + (rng.uniform(-max_scale, max_scale) if max_scale > 0.0 else 0.0)
    sy = rng.uniform(1.0 - vert_scale, 1.0 + vert_scale) if vert_scale > 0.0 else 1.0
    h, w = crops.shape[1], crops.shape[2]
    cx, cy = w * 0.5, h * 0.5
    mat = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    if sy != 1.0:
        mat[1, 0] *= sy
        mat[1, 1] *= sy
        mat[1, 2] = sy * mat[1, 2] + cy * (1.0 - sy)
    out = np.empty_like(crops)
    for t in range(len(crops)):
        out[t] = cv2.warpAffine(
            crops[t],
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    return out


def _apply_photometric_clip(
    crops: np.ndarray,
    rng: random.Random,
    strength: float,
) -> np.ndarray:
    """Clip-consistent brightness/contrast/gamma LUT plus mild per-frame sensor noise."""
    s = float(strength)
    gain = 1.0 + rng.uniform(-0.25 * s, 0.25 * s)
    bias = rng.uniform(-20.0 * s, 20.0 * s)
    gamma = math.exp(rng.uniform(-0.25 * s, 0.25 * s))

    # Fast 256-entry LUT for gamma + contrast + brightness on uint8 pixels.
    grid = np.arange(256, dtype=np.float32) / 255.0
    lut_f = np.power(grid, gamma) * 255.0
    lut_f = (lut_f - 127.5) * gain + 127.5 + bias
    lut = np.clip(np.rint(lut_f), 0, 255).astype(np.uint8)
    out = lut[crops]

    sigma = 4.0 * s
    if sigma > 0.0:
        np_rng = np.random.default_rng(rng.randrange(1 << 32))
        noise = np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(np.rint(out.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    return out


def augment_vsr(
    crops: np.ndarray,
    rng: random.Random,
    cfg: TrainConfig,
    min_frames: int = 8,
) -> np.ndarray:
    """Fast numpy/cv2 VSR augmentation pipeline.

    Bit-exact with baseline `tune.augment` when all new `TrainConfig` flags are
    at their defaults (`temporal_jitter=0`, `safe_speed=False`, `frame_drop=0`,
    `affine_deg=0`, `affine_scale=0`, `vert_scale=0`, `photometric=0`,
    `spatial_cutout=0`, `adaptive_timemask=False`, `speed_range=(0.8, 1.2)`,
    `min_frames=8`).
    """
    if crops.ndim != 3 or len(crops) == 0:
        raise ValueError(f"Expected [T, H, W] crops with T > 0, got shape {crops.shape}")

    x = crops
    if cfg.temporal_jitter > 0:
        x = _apply_temporal_jitter(x, rng, cfg.temporal_jitter, min_frames=min_frames)

    n = len(x)
    lo, hi = cfg.speed_range
    if cfg.safe_speed:
        min_factor = min_frames / max(n, 1)
        lo_eff = max(lo, min_factor)
        hi_eff = max(hi, lo_eff)
        factor = rng.uniform(lo_eff, hi_eff)
        target_len = max(min_frames, round(n * factor))
        idx = np.linspace(0, n - 1, target_len).round().astype(int)
        x = x[idx]
    elif lo != 1.0 or hi != 1.0:
        target_len = max(min_frames, round(n * rng.uniform(lo, hi)))
        idx = np.linspace(0, n - 1, target_len).round().astype(int)
        x = x[idx]

    if cfg.frame_drop > 0.0:
        x = _apply_frame_drop(x, rng, cfg.frame_drop, min_frames=min_frames)

    if cfg.affine_deg > 0.0 or cfg.affine_scale > 0.0 or cfg.vert_scale > 0.0:
        x = _apply_affine_clip(x, rng, cfg.affine_deg, cfg.affine_scale, cfg.vert_scale)

    h, w = x.shape[1], x.shape[2]
    crop_h, crop_w = min(88, h), min(88, w)
    dy = rng.randint(0, h - crop_h)
    dx = rng.randint(0, w - crop_w)
    x = x[:, dy : dy + crop_h, dx : dx + crop_w].copy()

    if rng.random() < 0.5:
        x = x[:, :, ::-1].copy()

    if cfg.photometric > 0.0:
        x = _apply_photometric_clip(x, rng, cfg.photometric)

    if cfg.spatial_cutout > 0:
        fill_val = int(round(float(x.mean())))
        cur_h, cur_w = x.shape[1], x.shape[2]
        for _ in range(cfg.spatial_cutout):
            hole_h = min(cur_h, rng.randint(8, 18))
            hole_w = min(cur_w, rng.randint(8, 18))
            y0 = rng.randint(0, cur_h - hole_h)
            x0 = rng.randint(0, cur_w - hole_w)
            x[:, y0 : y0 + hole_h, x0 : x0 + hole_w] = fill_val

    if cfg.adaptive_timemask:
        fill_val = int(round(float(x.mean())))
        t_len = len(x)
        max_mask = max(1, min(10, max(1, t_len // 5)))
        for _ in range(t_len // 25 + 1):
            start = rng.randrange(t_len)
            mask_len = rng.randint(1, max_mask)
            x[start : start + mask_len] = fill_val
    else:
        for _ in range(len(x) // 25 + 1):
            start = rng.randrange(len(x))
            x[start : start + rng.randint(0, 10)] = 107

    return x


def compute_sample_weights(clips: Sequence[Any], cfg: TrainConfig) -> list[float]:
    """Compute per-clip loss weights normalized to mean 1.0.

    When `cfg.balance_phrases` is True, each clip is weighted inversely by its
    phrase count so repeated `classifier` phrases do not overwhelm 1x commands.
    When `cfg.mouthed_weight != 1.0`, clips with `mode == "mouthed"` are scaled
    relative to other modes.
    """
    n = len(clips)
    if n == 0:
        return []

    metas = [_clip_meta(c) for c in clips]
    phrase_counts: Counter[str] | None = None
    if cfg.balance_phrases:
        phrase_counts = Counter(str(m.get("phrase", "")).strip().lower() for m in metas)

    weights: list[float] = []
    for m in metas:
        w = 1.0
        if phrase_counts is not None:
            key = str(m.get("phrase", "")).strip().lower()
            w /= phrase_counts[key]
        if cfg.mouthed_weight != 1.0 and m.get("mode") == "mouthed":
            w *= float(cfg.mouthed_weight)
        weights.append(w)

    total = sum(weights)
    if total <= 0.0:
        return [1.0] * n
    scale = n / total
    return [w * scale for w in weights]


# ---------------------------------------------------------------------------
# Parameter freezing, dropout override, LLRD & parameter groups
# ---------------------------------------------------------------------------


def configure_trainable_params(model: Any, cfg: TrainConfig) -> None:
    """Set `requires_grad` on model parameters matching `cfg.unfreeze_frontend` and `cfg.freeze_decoder_lm`."""
    net = _unwrap_module(model)
    for name, p in net.named_parameters():
        if name.startswith("decoder.embed."):
            p.requires_grad_(False)
        elif name.startswith(_FRONTEND_PREFIXES):
            p.requires_grad_(_is_frontend_unfrozen(name, cfg.unfreeze_frontend))
        elif cfg.freeze_decoder_lm and name.startswith("decoder."):
            # Keep decoder cross-attention (src_attn & norm2) trainable; freeze language-model weights
            p.requires_grad_(".src_attn." in name or ".norm2." in name)
        else:
            p.requires_grad_(True)


def freeze_batchnorm(model: Any) -> None:
    """Keep all BatchNorm layers in eval mode so small batches don't corrupt running stats."""
    net = _unwrap_module(model)
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def override_dropout(model: Any, rate: float | None) -> dict[str, float]:
    """Override `p` on every `nn.Dropout` submodule; returns original rates keyed by name."""
    net = _unwrap_module(model)
    originals: dict[str, float] = {}
    if rate is None:
        return originals
    if not (0.0 <= rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0, 1), got {rate}")
    for name, m in net.named_modules():
        if isinstance(m, nn.Dropout):
            originals[name] = float(m.p)
            m.p = float(rate)
    return originals


def _has_lora(net: nn.Module) -> bool:
    return any(isinstance(m, LoRALinear) for m in net.modules())


def _param_lr_scale(
    name: str,
    cfg: TrainConfig,
    max_enc: int,
    max_dec: int,
) -> float:
    """Compute the LR multiplier for parameter `name` under LLRD, head, decoder, and frontend rules."""
    if name.startswith("ctc.ctc_lo."):
        return float(cfg.head_lr_mult)
    if name.startswith("decoder.output_layer."):
        return float(cfg.head_lr_mult) * float(cfg.decoder_lr_mult)

    llrd = float(cfg.llrd)

    m_enc = _ENC_LAYER_RE.match(name)
    if m_enc:
        idx = int(m_enc.group(1))
        return llrd ** max(0, max_enc - idx)

    m_dec = _DEC_LAYER_RE.match(name)
    if m_dec:
        idx = int(m_dec.group(1))
        return float(cfg.decoder_lr_mult) * (llrd ** max(0, max_dec - idx))

    if name.startswith("encoder.after_norm."):
        return 1.0
    if name.startswith("decoder.after_norm."):
        return float(cfg.decoder_lr_mult)

    if name.startswith("encoder.embed.") or name.startswith("proj_encoder."):
        return llrd ** (max_enc + 1)

    if name.startswith("decoder.embed."):
        return llrd ** (max_dec + 1)

    if name.startswith(_FRONTEND_PREFIXES):
        base_depth = max_enc + 1
        m_trunk = _TRUNK_LAYER_RE.match(name)
        if m_trunk:
            layer_num = int(m_trunk.group(1))  # 1..4
            offset = max(0, 4 - layer_num)
        else:
            offset = 4  # frontend3D sits below trunk.layer1
        return float(cfg.frontend_lr_mult) * (llrd ** (base_depth + offset))

    return 1.0


def build_param_groups(
    model: Any,
    cfg: TrainConfig,
    *,
    apply_freeze: bool = True,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups with LLRD, head/frontend LR mults, and 1D no-decay.

    Works seamlessly for both Chaplin (`encoder.frontend.*`, `encoder.embed.*`)
    and Auto-AVSR (`frontend.*`, `proj_encoder.*`) parameter naming conventions.
    When `LoRALinear` adapters are already injected, respects their `requires_grad`
    flags instead of unfreezing base weights.
    """
    net = _unwrap_module(model)
    if apply_freeze and not _has_lora(net):
        configure_trainable_params(net, cfg)

    enc_indices = [
        int(m.group(1))
        for name, _ in net.named_parameters()
        if (m := _ENC_LAYER_RE.match(name)) is not None
    ]
    dec_indices = [
        int(m.group(1))
        for name, _ in net.named_parameters()
        if (m := _DEC_LAYER_RE.match(name)) is not None
    ]
    max_enc = max(enc_indices) if enc_indices else 0
    max_dec = max(dec_indices) if dec_indices else 0

    use_muon_split = cfg.optimizer == "muon_hybrid"
    buckets: dict[tuple[float, float, bool], list[torch.nn.Parameter]] = {}

    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        lr_scale = _param_lr_scale(name, cfg, max_enc=max_enc, max_dec=max_dec)
        lr_val = round(float(cfg.lr) * lr_scale, 15)
        wd_val = 0.0 if (cfg.no_decay_1d and _is_no_decay(name, p)) else float(cfg.weight_decay)
        is_muon = _is_muon_param(name, p) if use_muon_split else False
        key = (lr_val, wd_val, is_muon)
        buckets.setdefault(key, []).append(p)

    groups: list[dict[str, Any]] = []
    for (lr_val, wd_val, is_muon), params in buckets.items():
        group: dict[str, Any] = {
            "params": params,
            "lr": lr_val,
            "weight_decay": wd_val,
        }
        if use_muon_split:
            group["use_muon"] = is_muon
        groups.append(group)
    return groups


# ---------------------------------------------------------------------------
# Decoupled L2-SP regularization
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_l2_sp(
    model: Any,
    start_gpu: Mapping[str, torch.Tensor],
    opt: torch.optim.Optimizer,
    l2_sp: float,
) -> None:
    """Apply decoupled L2-SP anchor pull toward pretrained weights `start_gpu`.

    Updates each trainable parameter `p` present in `start_gpu` as:
        p <- p - lr_group * l2_sp * (p - p_start)
    """
    if l2_sp <= 0.0:
        return
    net = _unwrap_module(model)
    id_to_name = {id(p): name for name, p in net.named_parameters()}
    for group in opt.param_groups:
        lr = float(group.get("lr", 0.0))
        if lr == 0.0:
            continue
        alpha = -lr * float(l2_sp)
        for p in group["params"]:
            name = id_to_name.get(id(p))
            if name is None or name not in start_gpu:
                continue
            p0 = start_gpu[name]
            if p0.device != p.device or p0.dtype != p.dtype:
                p0 = p0.to(device=p.device, dtype=p.dtype)
            p.add_(p - p0, alpha=alpha)


# ---------------------------------------------------------------------------
# Lossless LoRA (zero external dependencies)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around an `nn.Linear` layer with lossless merge."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        # Freeze base weights
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_dropout: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        """Fold `scaling * (lora_B @ lora_A)` into `base.weight`, restore `requires_grad`, and return `nn.Linear`."""
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.add_(delta.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        self.base.weight.requires_grad_(True)
        return self.base


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    if "." in path:
        parent_path, attr = path.rsplit(".", 1)
        parent = root.get_submodule(parent_path)
    else:
        parent, attr = root, path
    setattr(parent, attr, module)


def _lora_in_scope(full_name: str, scope: str) -> bool:
    if scope == "all":
        return True
    is_enc = (
        full_name.startswith("encoder.encoders.")
        or full_name == "encoder.embed.0"
        or full_name.startswith("encoder.embed.")
        or full_name == "proj_encoder"
    )
    if scope == "encoder":
        return is_enc
    if scope == "enc_xattn":
        return is_enc or (full_name.startswith("decoder.decoders.") and ".src_attn." in full_name)
    raise ValueError(f"lora_scope must be one of {_VALID_LORA_SCOPES}, got {scope!r}")


def inject_lora(model: Any, cfg: TrainConfig) -> list[str]:
    """Inject `LoRALinear` adapters into matching `nn.Linear` submodules.

    Freezes all base weights, inserts trainable LoRA adapters on every `nn.Linear`
    whose leaf name is in `cfg.lora_targets` and whose path falls within
    `cfg.lora_scope` (`"all"`, `"encoder"`, or `"enc_xattn"`). When
    `cfg.lora_train_heads=True`, keeps `ctc.ctc_lo` trainable, and also keeps
    `decoder.output_layer` trainable when `cfg.lora_scope == "all"`.
    Returns the list of adapted module paths.
    """
    if cfg.lora_rank <= 0:
        return []
    if cfg.lora_scope not in _VALID_LORA_SCOPES:
        raise ValueError(f"lora_scope must be one of {_VALID_LORA_SCOPES}, got {cfg.lora_scope!r}")
    net = _unwrap_module(model)

    existing_lora = [name for name, mod in net.named_modules() if isinstance(mod, LoRALinear)]
    if existing_lora:
        return existing_lora

    for p in net.parameters():
        p.requires_grad_(False)

    targets = set(cfg.lora_targets)
    matches: list[tuple[str, nn.Linear]] = []
    for full_name, mod in net.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf in targets and _lora_in_scope(full_name, cfg.lora_scope):
            matches.append((full_name, mod))

    adapted: list[str] = []
    for full_name, lin in matches:
        wrapper = LoRALinear(
            lin,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            dropout=cfg.lora_dropout,
        )
        _set_submodule(net, full_name, wrapper)
        adapted.append(full_name)

    if cfg.lora_train_heads:
        head_prefixes = _HEAD_PREFIXES if cfg.lora_scope == "all" else ("ctc.ctc_lo.",)
        for name, p in net.named_parameters():
            if name.startswith(head_prefixes):
                p.requires_grad_(True)

    return adapted


def merge_lora(model: Any) -> list[str]:
    """Merge all `LoRALinear` modules back into standard `nn.Linear` weights.

    After calling `merge_lora(model)`, the model contains zero `LoRALinear`
    modules and its `state_dict()` has 100% standard base model keys.
    """
    net = _unwrap_module(model)
    lora_paths = [name for name, mod in net.named_modules() if isinstance(mod, LoRALinear)]
    for path in lora_paths:
        mod = net.get_submodule(path)
        assert isinstance(mod, LoRALinear)
        _set_submodule(net, path, mod.merge_and_unload())
    return lora_paths


# ---------------------------------------------------------------------------
# Optimizers: MuonHybridOptimizer & ScheduleFreeAdamW
# ---------------------------------------------------------------------------


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz iteration approximating the polar factor U V^T of a 2D matrix."""
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class MuonHybridOptimizer(torch.optim.Optimizer):
    """Hybrid Muon + AdamW optimizer.

    Applies 5-step Newton-Schulz orthogonalized Nesterov momentum (Muon) with
    Moonlight RMS-matched scaling (`0.2 * sqrt(max(m, n))`) to 2D hidden weight
    matrices, and decoupled AdamW to 1D norms/biases, embeddings, heads, and
    higher-rank conv kernels.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 5e-5,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.03,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        muon_lr_mult: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            muon_lr_mult=muon_lr_mult,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            muon_lr_mult = float(group["muon_lr_mult"])
            group_use_muon = group.get("use_muon", None)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MuonHybridOptimizer does not support sparse gradients")

                use_muon = (
                    bool(group_use_muon)
                    if group_use_muon is not None
                    else (p.ndim == 2 and min(p.shape) >= 2)
                )

                state = self.state[p]
                if use_muon:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(grad)
                    update = grad.add(buf, alpha=momentum) if nesterov else buf
                    ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # Moonlight RMS-matched scaling so Muon shares AdamW's LR scale
                    rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * muon_lr_mult * rms_scale)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step
                    bc2 = 1.0 - beta2**step
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)

        return loss


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-Free AdamW (Defazio et al., 2024).

    Maintains the interpolation iterate `y` in `p.data` during training and the
    Polyak-averaged iterate `x` during evaluation. Call `opt.eval()` or use
    `with opt.eval_weights():` before exporting weights or running validation.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 5e-5,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.03,
        warmup_steps: int = 0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
    ) -> None:
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            warmup_steps=int(warmup_steps),
            r=float(r),
            weight_lr_power=float(weight_lr_power),
            k=0,
            weight_sum=0.0,
            lr_max=-1.0,
            train_mode=True,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def eval(self) -> None:
        """Switch stored parameters from training iterate `y` to averaged iterate `x`."""
        for group in self.param_groups:
            if not group["train_mode"]:
                continue
            beta1 = float(group["betas"][0])
            if beta1 > 0.0:
                weight = 1.0 - 1.0 / beta1
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and "z" in state:
                        p.lerp_(state["z"], weight=weight)
            group["train_mode"] = False

    @torch.no_grad()
    def train(self) -> None:
        """Switch stored parameters from averaged iterate `x` back to training iterate `y`."""
        for group in self.param_groups:
            if group["train_mode"]:
                continue
            beta1 = float(group["betas"][0])
            if beta1 > 0.0:
                weight = 1.0 - beta1
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and "z" in state:
                        p.lerp_(state["z"], weight=weight)
            group["train_mode"] = True

    @contextlib.contextmanager
    def eval_weights(self) -> Iterator[None]:
        """Context manager that exposes the averaged `x` weights and restores prior mode on exit."""
        was_train = any(g["train_mode"] for g in self.param_groups)
        self.eval()
        try:
            yield
        finally:
            if was_train:
                self.train()

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Ensure parameters hold the training iterate `y` before stepping.
        if any(not g["train_mode"] for g in self.param_groups):
            self.train()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            warmup_steps = int(group["warmup_steps"])
            r = float(group["r"])
            weight_lr_power = float(group["weight_lr_power"])
            k = int(group["k"])

            sched = (k + 1) / warmup_steps if k < warmup_steps else 1.0
            lr_eff = lr * sched
            lr_max = max(lr_eff, float(group["lr_max"]))
            group["lr_max"] = lr_max

            weight = ((k + 1) ** r) * (lr_max**weight_lr_power)
            weight_sum = float(group["weight_sum"]) + weight
            group["weight_sum"] = weight_sum
            ckp1 = weight / weight_sum if weight_sum > 0.0 else 0.0

            bc2 = 1.0 - beta2 ** (k + 1)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("ScheduleFreeAdamW does not support sparse gradients")

                state = self.state[p]
                if "z" not in state:
                    state["z"] = p.clone()
                    state["exp_avg_sq"] = torch.zeros_like(p)

                z = state["z"]
                exp_avg_sq = state["exp_avg_sq"]

                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                grad_hat = grad / denom
                if wd != 0.0:
                    grad_hat.add_(p, alpha=wd)

                # Update y (stored in p) and z in-place
                p.lerp_(z, weight=ckp1)
                p.add_(grad_hat, alpha=-lr_eff * (1.0 - beta1 * (1.0 - ckp1)))
                z.add_(grad_hat, alpha=-lr_eff)

            group["k"] = k + 1

        return loss


# ---------------------------------------------------------------------------
# Optimizer & scheduler factories
# ---------------------------------------------------------------------------


def build_optimizer(
    model: Any,
    cfg: TrainConfig,
    *,
    total_steps: int = 0,
    apply_freeze: bool = True,
) -> torch.optim.Optimizer:
    """Build the configured optimizer (`adamw`, `schedule_free`, or `muon_hybrid`)."""
    groups = build_param_groups(model, cfg, apply_freeze=apply_freeze)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            groups,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=cfg.betas,
        )
    if cfg.optimizer == "schedule_free":
        warmup_steps = max(0, int(round(total_steps * cfg.warmup_frac))) if total_steps > 0 else 0
        return ScheduleFreeAdamW(
            groups,
            lr=cfg.lr,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
            warmup_steps=warmup_steps,
        )
    if cfg.optimizer == "muon_hybrid":
        return MuonHybridOptimizer(
            groups,
            lr=cfg.lr,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer!r}")


def build_scheduler(
    opt: torch.optim.Optimizer,
    cfg: TrainConfig,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build LR scheduler supporting `onecycle`, `onecycle_fix`, `cosine`, and `wsd`.

    For `ScheduleFreeAdamW` (which performs its own internal warmup and requires a constant
    external LR and beta1), returns a constant 1.0 LambdaLR so neither LR nor `betas[0]` is mutated.
    """
    if isinstance(opt, ScheduleFreeAdamW) or cfg.optimizer == "schedule_free":
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)

    steps = max(1, int(total_steps))
    max_lrs = [float(g["lr"]) for g in opt.param_groups]

    if cfg.schedule == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=max_lrs,
            total_steps=steps,
            pct_start=cfg.warmup_frac,
        )

    if cfg.schedule == "onecycle_fix":
        return torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=max_lrs,
            total_steps=steps,
            pct_start=cfg.warmup_frac,
            cycle_momentum=False,
        )

    warmup_steps = int(round(steps * cfg.warmup_frac))
    min_ratio = float(cfg.min_lr_ratio)

    if cfg.schedule == "cosine":
        def _cosine_mult(step: int) -> float:
            if steps <= 1:
                return 1.0
            peak = min(warmup_steps - 1, steps - 1) if warmup_steps > 0 else 0
            if warmup_steps > 0 and step < peak:
                return min_ratio + (1.0 - min_ratio) * ((step + 1) / (peak + 1))
            if step == peak:
                return 1.0
            decay_steps = max(1, (steps - 1) - peak)
            progress = min(1.0, max(0.0, (step - peak) / decay_steps))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_cosine_mult)

    if cfg.schedule == "wsd":
        # Warmup -> Stable plateau -> Cosine decay over final 20% of steps
        decay_frac = min(0.2, max(0.0, 1.0 - cfg.warmup_frac))
        decay_steps = max(1, int(round(steps * decay_frac))) if steps > 2 else 1
        decay_start = max(warmup_steps, (steps - 1) - decay_steps)

        def _wsd_mult(step: int) -> float:
            if steps <= 1:
                return 1.0
            if warmup_steps > 0 and step < warmup_steps:
                return min_ratio + (1.0 - min_ratio) * ((step + 1) / warmup_steps)
            if step <= decay_start:
                return 1.0
            denom = max(1, (steps - 1) - decay_start)
            progress = min(1.0, max(0.0, (step - decay_start) / denom))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_wsd_mult)

    raise ValueError(f"Unsupported schedule: {cfg.schedule!r}")


# ---------------------------------------------------------------------------
# Sharpness-Aware Minimization (SAM) helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def sam_first_step(opt: torch.optim.Optimizer, rho: float) -> None:
    """Ascend to the worst-case weight perturbation `w + rho * g / ||g||`."""
    if rho <= 0.0:
        return
    norms = [
        p.grad.detach().float().norm(2)
        for g in opt.param_groups
        for p in g["params"]
        if p.grad is not None
    ]
    if not norms:
        return
    total_norm = torch.stack(norms).norm(2)
    scale = float(rho) / (total_norm.item() + 1e-12)
    for g in opt.param_groups:
        for p in g["params"]:
            if p.grad is None:
                continue
            e_w = p.grad.detach() * scale
            p.add_(e_w)
            opt.state[p]["sam_e_w"] = e_w


@torch.no_grad()
def sam_second_step(opt: torch.optim.Optimizer) -> None:
    """Restore unperturbed weights prior to applying the base optimizer step."""
    for g in opt.param_groups:
        for p in g["params"]:
            state = opt.state.get(p)
            if state and "sam_e_w" in state:
                p.sub_(state.pop("sam_e_w"))


# ---------------------------------------------------------------------------
# Weight-space averaging: EMA, SWA, WiSE-FT
# ---------------------------------------------------------------------------


class WeightEMA:
    """Exponential moving average of model weights."""

    def __init__(
        self,
        model: Any,
        decay: float = 0.995,
        *,
        trainable_only: bool = True,
    ) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.trainable_only = bool(trainable_only)
        self.num_updates = 0
        net = _unwrap_module(model)
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone()
            for name, p in net.named_parameters()
            if (p.requires_grad or not self.trainable_only)
        }

    @torch.no_grad()
    def update(self, model: Any) -> None:
        net = _unwrap_module(model)
        d = self.decay
        for name, p in net.named_parameters():
            if name not in self.shadow:
                continue
            s = self.shadow[name]
            if s.device != p.device:
                s = s.to(p.device)
                self.shadow[name] = s
            s.mul_(d).add_(p.detach(), alpha=1.0 - d)
        self.num_updates += 1

    @torch.no_grad()
    def apply_to(self, model: Any) -> None:
        net = _unwrap_module(model)
        for name, p in net.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    @contextlib.contextmanager
    def average_parameters(self, model: Any) -> Iterator[None]:
        net = _unwrap_module(model)
        backup = {
            name: p.detach().clone()
            for name, p in net.named_parameters()
            if name in self.shadow
        }
        self.apply_to(net)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in net.named_parameters():
                    if name in backup:
                        p.copy_(backup[name])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: t.detach().cpu().clone() for name, t in self.shadow.items()}


class WeightSWA:
    """Running arithmetic average of checkpoints across the final K epochs."""

    def __init__(self, *, trainable_only: bool = True) -> None:
        self.trainable_only = bool(trainable_only)
        self.count = 0
        self.avg: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: Any) -> None:
        net = _unwrap_module(model)
        self.count += 1
        inv = 1.0 / self.count
        for name, p in net.named_parameters():
            if self.trainable_only and not p.requires_grad:
                continue
            val = p.detach().float().cpu()
            if name not in self.avg:
                self.avg[name] = val.clone()
            else:
                self.avg[name].add_(val - self.avg[name], alpha=inv)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: t.clone() for name, t in self.avg.items()}


@torch.no_grad()
def wise_ft_merge(
    tuned: Mapping[str, torch.Tensor],
    start: Mapping[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """WiSE-FT linear weight-space interpolation: `alpha * tuned + (1 - alpha) * start`."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"wise_ft alpha must be in [0, 1], got {alpha}")
    merged: dict[str, torch.Tensor] = {}
    for k, v in tuned.items():
        if alpha == 1.0 or k not in start or not v.is_floating_point():
            merged[k] = v.detach().cpu().clone()
        elif alpha == 0.0:
            merged[k] = start[k].detach().cpu().to(dtype=v.dtype).clone()
        else:
            v_f = v.detach().float().cpu()
            s_f = start[k].detach().float().cpu()
            merged[k] = (alpha * v_f + (1.0 - alpha) * s_f).to(dtype=v.dtype)
    return merged


# ---------------------------------------------------------------------------
# Consistency & distillation losses
# ---------------------------------------------------------------------------


def rdrop_kl_loss(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Symmetric KL divergence `0.5 * (KL(p1 || p2) + KL(p2 || p1))` over valid positions."""
    log_p1 = F.log_softmax(logits1, dim=-1)
    log_p2 = F.log_softmax(logits2, dim=-1)
    p1 = log_p1.exp()
    p2 = log_p2.exp()

    kl_12 = (p1 * (log_p1 - log_p2)).sum(dim=-1)
    kl_21 = (p2 * (log_p2 - log_p1)).sum(dim=-1)
    kl = 0.5 * (kl_12 + kl_21)

    if mask is not None:
        m = mask.to(dtype=kl.dtype, device=kl.device)
        kl = kl * m
        if reduction == "sum":
            return kl.sum()
        if reduction == "mean":
            return kl.sum() / m.sum().clamp(min=1.0)
        if reduction == "none":
            return kl
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    if reduction == "sum":
        return kl.sum()
    if reduction == "mean":
        return kl.mean()
    if reduction == "none":
        return kl
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def cr_ctc_kl_loss(
    log_p1: torch.Tensor,
    log_p2: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Stop-gradient symmetric KL consistency loss for CR-CTC (Yao et al., ICLR 2025).

    Computes `0.5 * (KL(sg(p1) || p2) + KL(sg(p2) || p1))` over two frame-level
    CTC log-probability tensors `(B, T, V)`, averaged over all valid frames
    (`t < lengths[b]`).
    """
    if log_p1.ndim != 3 or log_p1.shape != log_p2.shape:
        raise ValueError(
            f"Expected identical 3D (B, T, V) log-prob tensors, got {tuple(log_p1.shape)} and {tuple(log_p2.shape)}"
        )
    bsz, t_max, _ = log_p1.shape
    if lengths.ndim != 1 or lengths.shape[0] != bsz:
        raise ValueError(
            f"Expected 1D lengths of shape ({bsz},), got {tuple(lengths.shape)}"
        )

    t_idx = torch.arange(t_max, device=log_p1.device).unsqueeze(0)
    lens = lengths.to(device=log_p1.device).unsqueeze(1)
    valid = t_idx < lens
    valid_3d = valid.unsqueeze(-1)

    zeros = torch.zeros_like(log_p1)
    v1 = torch.where(valid_3d, log_p1, zeros)
    v2 = torch.where(valid_3d, log_p2, zeros)
    v1_sg = v1.detach()
    v2_sg = v2.detach()

    kl_12 = (v1_sg.exp() * (v1_sg - v2)).sum(dim=-1)
    kl_21 = (v2_sg.exp() * (v2_sg - v1)).sum(dim=-1)
    kl = torch.where(valid, 0.5 * (kl_12 + kl_21), torch.zeros_like(kl_12))
    denom = valid.to(dtype=kl.dtype).sum().clamp(min=1.0)
    return kl.sum() / denom


def distill_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    temp: float = 2.0,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Temperature-scaled KL distillation loss `T^2 * KL(teacher || student)`."""
    if temp <= 0.0:
        raise ValueError(f"distill_temp must be positive, got {temp}")
    t = float(temp)
    log_p_s = F.log_softmax(student_logits / t, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.detach() / t, dim=-1)
    p_t = log_p_t.exp()
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1) * (t * t)

    if mask is not None:
        m = mask.to(dtype=kl.dtype, device=kl.device)
        kl = kl * m
        if reduction == "sum":
            return kl.sum()
        if reduction == "mean":
            return kl.sum() / m.sum().clamp(min=1.0)
        if reduction == "none":
            return kl
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    if reduction == "sum":
        return kl.sum()
    if reduction == "mean":
        return kl.mean()
    if reduction == "none":
        return kl
    raise ValueError(f"Unsupported reduction: {reduction!r}")


# ---------------------------------------------------------------------------
# Batching & AMP helpers
# ---------------------------------------------------------------------------


def bucket_batches(
    lengths: Sequence[int],
    batch_size: int,
    rng: random.Random,
    *,
    bucket: bool = True,
) -> list[list[int]]:
    """Return index batches, optionally grouped by similar frame lengths to minimize padding."""
    n = len(lengths)
    if n == 0:
        return []
    bs = max(1, int(batch_size))
    indices = list(range(n))
    if not bucket:
        rng.shuffle(indices)
        return [indices[i : i + bs] for i in range(0, n, bs)]

    # Add slight random jitter before sorting so batch membership varies across epochs
    # while keeping padded lengths tight.
    noisy = [(lengths[i] + rng.uniform(-3.0, 3.0), i) for i in indices]
    noisy.sort(key=lambda pair: pair[0])
    ordered = [i for _, i in noisy]
    batches = [ordered[i : i + bs] for i in range(0, n, bs)]
    rng.shuffle(batches)
    return batches


def amp_context(device: str, amp_dtype: str) -> contextlib.AbstractContextManager[Any]:
    """Return an autocast context manager matching `device` and `amp_dtype`, or a no-op."""
    if not amp_dtype:
        return contextlib.nullcontext()
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(amp_dtype)
    if dtype is None:
        raise ValueError(f"Unsupported amp_dtype: {amp_dtype!r}")
    dev_type = device.split(":", 1)[0]
    if dev_type == "cpu" and dtype == torch.float16:
        # PyTorch CPU autocast only supports bfloat16; avoid silent failure
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=dev_type, dtype=dtype)
