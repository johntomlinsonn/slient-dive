"""Fast personal lip-reading onboarding & frontier full-data trainer for Silent Dive.

    uv run python -m silent_dive.fast_tune --participant p1 [--mode auto|fast|full]
                                           [--pre-adapter PATH] [--pre-adapter-helper PATH]
                                           [--soup-seeds 1]

Two empirically validated training recipes (branch `research/lip-reading-training`,
see `plan/loops/step-3-fast-accurate-training.md`):

1. **Fast Few-Shot Onboarding (`mode="fast"`, auto-selected for <= 45 clips / `--kind onboard`):**
   - 6-view BF16 frozen-frontend feature caching + `Conv-LoRA` + `LoRA+` (12x B-LR ratio)
   - Unfrozen Conformer `depthwise_conv(k=31)` + norms + `embed` + `ctc_lo` + decoder cross-attention/output
   - Temporal CutMix (p=0.45) + Auto-AVSR LwF (0.15) + LiNeS block-wise WiSE-FT + lossless merge
   - Trains BOTH Chaplin and Auto-AVSR (in-process via `load_autoavsr_in_chaplin`) in ~21-25s total on M5 Pro MPS.

2. **Frontier Full-Data (`mode="full"`, auto-selected for > 45 clips):**
   - Surgical ResNet-18 `layer4` `Conv2dLoRA(r=4, 72K params)` via bit-exact post-`layer3` caching
   - Decoder-LM protected full Conformer (`dec_lm_lr_mult=0.15`) + Temporal CutMix + soft classifier balancing (`count^-0.5`)
   - Auto-AVSR LwF (0.20) + Chaplin 2-stage mouthed specialization + LiNeS block-wise WiSE-FT + lossless merge.

Both modes output 100% standard `Chaplin`/`AutoAvsr` state dicts (zero inference overhead) saved to
`runs/tuned-<participant>.pth`, `runs/tuned-<participant>-helper.pth`, and `runs/tuned-<participant>.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from . import RECORDINGS, RUNS, WEIGHTS
from .clip import Clip, list_clips
from .frontier_train import (
    apply_temporal_cutmix,
    build_loraplus_param_groups,
    build_protected_param_groups,
    compute_soft_phrase_weights,
    configure_decoder_protection,
    encode_from_cached_features,
    extract_frontend_cache,
    extract_post_layer3_cache,
    inject_conv2d_lora,
    inject_conv_peft,
    lines_wise_ft_merge,
    loss_batch_cached,
    merge_conv2d_lora,
    merge_conv_peft,
)
from .kernels import make_non_pad_mask, patch_model_kernels, subsequent_mask
from .models import DEVICE, Chaplin, load_autoavsr_in_chaplin
from .onboard import submodular_select_phrases
from .train_opt import TrainConfig, bucket_batches, build_scheduler, freeze_batchnorm
from .tune import TRAINED_KINDS, _min_ctc_frames, usable

DEFAULT_THRESHOLD = -3.0  # calibrated default from 5-fold CV when skipping 10-model CV for fast setup
FAST_CLIP_CUTOFF = 45


@torch.no_grad()
def _precompute_cached_teacher_logits(
    model: Chaplin,
    items: list[tuple[object, list[torch.Tensor], str, int, str]],
    token_cache: dict[str, list[int]],
    *,
    is_layer3: bool = False,
    batch_size: int = 8,
) -> dict[tuple[object, str], torch.Tensor]:
    """Precompute untuned decoder teacher logits (fp16 CPU) on view-0 cached features."""
    unique: list[tuple[tuple[object, str], torch.Tensor, str]] = []
    seen: set[tuple[object, str]] = set()
    for cid, views, phrase, _, _ in items:
        key = (cid, phrase)
        if key not in seen:
            seen.add(key)
            unique.append((key, views[0], phrase))

    model.model.eval()
    eos = torch.tensor([model.eos], dtype=torch.long)
    fe = model.model.encoder.frontend
    dev = model.device
    cache: dict[tuple[object, str], torch.Tensor] = {}
    for i in range(0, len(unique), batch_size):
        chunk = unique[i : i + batch_size]
        raw = [f for _, f, _ in chunk]
        if is_layer3:
            cat_l3 = torch.cat([f.to(dev, dtype=torch.float32) for f in raw], dim=0)
            h4 = fe.trunk.avgpool(fe.trunk.layer4(cat_l3)).flatten(1)
            feats, off = [], 0
            for f in raw:
                ti = f.size(0)
                feats.append(h4[off : off + ti])
                off += ti
        else:
            feats = raw
        enc, lengths, _ = encode_from_cached_features(
            model, feats, feat_specaug=False, speed_range=(1.0, 1.0)
        )
        t_max = enc.size(1)
        lens_list = [f.size(0) for f in feats]
        enc_mask = make_non_pad_mask(lengths, max_len=t_max) if min(lens_list) < t_max else None
        ys = [torch.tensor(token_cache[p], dtype=torch.long) for _, _, p in chunk]
        inp = pad_sequence(
            [torch.cat([eos, y]) for y in ys], batch_first=True, padding_value=model.eos
        ).to(dev)
        tgt_mask = subsequent_mask(inp.size(1), device=dev).unsqueeze(0)
        logits, _ = model.model.decoder(inp, tgt_mask, enc, enc_mask)
        for j, ((key, _, _), y) in enumerate(zip(chunk, ys)):
            cache[key] = logits[j, : len(y) + 1].detach().to(device="cpu", dtype=torch.float16)
    return cache


def _extract_autoavsr_key_mapping(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map Chaplin-layout Auto-AVSR state dict keys back to native Auto-AVSR naming for `tuned-*-helper.pth`."""
    out = {}
    for k, v in sd.items():
        if k.startswith("encoder.frontend."):
            out[k[len("encoder.") :]] = v
        elif k.startswith("encoder.embed.0."):
            out["proj_encoder." + k[len("encoder.embed.0.") :]] = v
        else:
            out[k] = v
    return out


def train_fast_onboard(
    model: Chaplin,
    start: dict[str, torch.Tensor],
    clips: list[Clip],
    *,
    is_auto: bool = False,
    init_weights: dict[str, torch.Tensor] | None = None,
    epochs: int = 14,
    lr: float = 1.4e-4,
    auto_lr_mult: float = 0.68,
    lora_rank: int = 12,
    lora_alpha: float = 24.0,
    lora_b_mult: float = 12.0,
    n_views: int = 4,
    cutmix_prob: float = 0.45,
    cutmix_max_frames: int = 115,
    distill_alpha: float | None = None,
    lines_alphas: tuple[float, float, float, float, float] | None = None,
    batch_size: int = 8,
    seed: int = 0,
    device: str = DEVICE,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Task 1 champion: ~11-13s MPS few-shot trainer using cached frontend + Conv-LoRA + LoRA+ + CutMix."""
    base_state = start if init_weights is None else (start | init_weights)
    model.model.load_state_dict(base_state, strict=True)
    model.to(device)
    patch_model_kernels(model)
    if not clips or epochs <= 0:
        model.model.eval()
        return {
            n: p.detach().cpu().clone()
            for n, p in model.model.named_parameters()
            if not n.startswith(("encoder.frontend.", "frontend.", "decoder.embed."))
        }

    uniq_clips = list({c.id: c for c in clips}.values())
    model_name = "Auto-AVSR" if is_auto else "Chaplin"
    if progress_cb is not None:
        progress_cb(f"[{model_name}] Caching {n_views} visual views for {len(uniq_clips)} clips...")
    feat_map = extract_frontend_cache(
        model,
        uniq_clips,
        n_views=n_views,
        seed=seed,
        batch_size=16,
        include_flip=True,
        crop_jitter=True,
        photometric=0.20,
        vert_scale=0.06,
        use_bf16=(device == "mps"),
    )
    token_cache: dict[str, list[int]] = {}
    items = []
    for c in clips:
        phrase = c.meta["phrase"]
        toks = token_cache.setdefault(phrase, model.tokenize(phrase))
        items.append((c.id, feat_map[c.id], phrase, max(8, _min_ctc_frames(toks)), c.meta.get("mode", "")))

    eff_distill = (0.15 if is_auto else 0.0) if distill_alpha is None else distill_alpha
    teacher_cache = (
        _precompute_cached_teacher_logits(model, items, token_cache, is_layer3=False, batch_size=batch_size)
        if eff_distill > 0.0
        else None
    )

    torch.manual_seed(seed)
    rng = random.Random(seed)
    inject_conv_peft(
        model,
        rank=lora_rank,
        alpha=lora_alpha,
        use_dora=False,
        unfreeze_dwconv=True,
        unfreeze_norms=True,
        train_embed=True,
        train_ctc_head=True,
        train_dec_xattn=True,
        train_dec_output=True,
    )
    eff_lr = lr * (auto_lr_mult if is_auto else 1.0)
    groups = build_loraplus_param_groups(model, eff_lr, lr_b_mult=lora_b_mult, weight_decay=0.03)
    params = [p for p in model.model.parameters() if p.requires_grad]
    total_steps = max(1, -(-len(items) // batch_size) * epochs)
    opt = torch.optim.AdamW(groups, lr=eff_lr, weight_decay=0.03, betas=(0.9, 0.98))
    sched = build_scheduler(
        opt,
        TrainConfig(epochs=epochs, lr=eff_lr, batch_size=batch_size, schedule="cosine", warmup_frac=0.15, min_lr_ratio=0.05),
        total_steps=total_steps,
    )
    lengths = [it[1][0].size(0) for it in items]

    model.model.train()
    freeze_batchnorm(model)
    opt.zero_grad(set_to_none=True)

    for ep in range(epochs):
        if progress_cb is not None and (ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == epochs):
            progress_cb(f"[{model_name}] Training Conv-LoRA epoch {ep + 1}/{epochs}...")
        for idxs in bucket_batches(lengths, batch_size, rng, bucket=True):
            b_feats = [items[j][1][rng.randrange(len(items[j][1]))] for j in idxs]
            b_phrases = [items[j][2] for j in idxs]
            b_minf = [items[j][3] for j in idxs]
            use_teacher = teacher_cache is not None and eff_distill > 0.0

            if cutmix_prob > 0.0 and (not use_teacher or rng.random() < 0.5):
                b_feats, b_phrases, b_minf = apply_temporal_cutmix(
                    b_feats, b_phrases, b_minf, rng, prob=cutmix_prob, max_frames=cutmix_max_frames
                )
                use_teacher = False

            b_teachers = (
                [teacher_cache[(items[j][0], items[j][2])] for j in idxs]
                if use_teacher
                else None
            )
            loss = loss_batch_cached(
                model,
                b_feats,
                b_phrases,
                token_cache=token_cache,
                ctc_weight=0.1,
                smoothing=0.1,
                length_norm=True,
                teacher_logits_list=b_teachers,
                distill_alpha=(eff_distill if use_teacher else 0.0),
                distill_temp=2.0,
                speed_range=(0.85, 1.15),
                feat_specaug=True,
                feat_noise=0.02,
                rng=rng,
                amp_dtype="",
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

    del opt, sched, teacher_cache
    merge_conv_peft(model)
    model.model.eval()
    if device == "mps":
        torch.mps.empty_cache()

    tuned = {
        n: p.detach().cpu().to(dtype=start[n].dtype).clone()
        for n, p in model.model.named_parameters()
        if not n.startswith(("encoder.frontend.", "frontend.", "decoder.embed."))
    }
    alphas = lines_alphas or ((0.90, 0.95, 0.85, 0.85, 0.85) if is_auto else (0.95, 1.0, 0.90, 0.85, 0.90))
    if any(a < 1.0 for a in alphas):
        tuned = lines_wise_ft_merge(
            tuned,
            base_state,
            alpha_enc=alphas[0],
            alpha_conv=alphas[1],
            alpha_dec_xattn=alphas[2],
            alpha_dec_lm=alphas[3],
            alpha_head=alphas[4],
        )
    return tuned


def train_frontier_full(
    model: Chaplin,
    start: dict[str, torch.Tensor],
    clips: list[Clip],
    *,
    is_auto: bool = False,
    init_weights: dict[str, torch.Tensor] | None = None,
    use_layer4_lora: bool = True,
    layer4_rank: int = 4,
    layer4_lr_mult: float = 3.0,
    epochs: int = 9,
    lr: float = 4.5e-5,
    auto_lr_mult: float = 0.70,
    dec_lm_lr_mult: float = 0.15,
    dec_xattn_lr_mult: float = 0.70,
    dec_out_lr_mult: float = 0.70,
    cutmix_prob: float = 0.35,
    classifier_power: float = 0.5,
    distill_alpha: float | None = None,
    two_stage_mouthed_epochs: int | None = None,
    lines_alphas: tuple[float, float, float, float, float] | None = None,
    n_views: int = 4,
    soup_seeds: int = 1,
    batch_size: int = 8,
    seed: int = 0,
    device: str = DEVICE,
) -> dict[str, torch.Tensor]:
    """Task 2 champion: Surgical layer4 Conv2dLoRA + Decoder-Protected Conformer + CutMix + LwF + LiNeS."""
    base_state = start if init_weights is None else (start | init_weights)
    model.model.load_state_dict(base_state, strict=True)
    model.to(device)
    patch_model_kernels(model)
    if not clips or epochs <= 0:
        model.model.eval()
        return {
            n: p.detach().cpu().clone()
            for n, p in model.model.named_parameters()
            if not n.startswith(("encoder.frontend.", "frontend.", "decoder.embed."))
        }

    # Auto-detect whether model actually has ResNet-18 `trunk.layer4`
    has_l4 = use_layer4_lora and hasattr(getattr(model.model.encoder, "frontend", None), "trunk")
    uniq_clips = list({c.id: c for c in clips}.values())
    aug_cfg = TrainConfig(speed_range=(1.0, 1.0), photometric=0.20, vert_scale=0.06)

    if has_l4:
        l3_views = extract_post_layer3_cache(
            model, uniq_clips, n_views=n_views, seed=seed, augment_cfg=aug_cfg,
            include_clean_view=True, batch_size=16, to_cpu=True,
        )
        feat_map = {c.id: vs for c, vs in zip(uniq_clips, l3_views)}
    else:
        feat_map = extract_frontend_cache(
            model, uniq_clips, n_views=n_views, seed=seed, batch_size=16,
            include_flip=True, crop_jitter=True, photometric=0.20, vert_scale=0.06, use_bf16=(device == "mps"),
        )

    token_cache: dict[str, list[int]] = {}
    items = []
    for c in clips:
        phrase = c.meta["phrase"]
        toks = token_cache.setdefault(phrase, model.tokenize(phrase))
        items.append((c.id, feat_map[c.id], phrase, max(8, _min_ctc_frames(toks)), c.meta.get("mode", "")))

    eff_distill = (0.20 if is_auto else 0.0) if distill_alpha is None else distill_alpha
    teacher_cache = (
        _precompute_cached_teacher_logits(model, items, token_cache, is_layer3=has_l4, batch_size=batch_size)
        if eff_distill > 0.0
        else None
    )

    eff_lr = lr * (auto_lr_mult if is_auto else 1.0)
    stage2_ep = (0 if is_auto else 2) if two_stage_mouthed_epochs is None else two_stage_mouthed_epochs
    has_aloud = any(it[4] == "aloud" for it in items)
    silent_items = [it for it in items if it[4] in ("mouthed", "live")]
    if stage2_ep > 0 and has_aloud and silent_items and (len(silent_items) / len(items) < 0.75):
        stages = [
            (items, max(1, epochs - 1), eff_lr),
            (silent_items, stage2_ep, eff_lr * 0.30),
        ]
    else:
        stages = [(items, epochs, eff_lr)]

    n_soup = max(1, soup_seeds)
    soup_acc: dict[str, torch.Tensor] | None = None

    for s_idx in range(n_soup):
        if s_idx > 0:
            model.model.load_state_dict(base_state, strict=True)
            model.to(device)
        seed_i = seed + s_idx * 100
        torch.manual_seed(seed_i)
        rng = random.Random(seed_i)

        lr_mults = configure_decoder_protection(
            model, freeze_dec_lm=False, dec_lm_lr_mult=dec_lm_lr_mult,
            dec_xattn_lr_mult=dec_xattn_lr_mult, dec_out_lr_mult=dec_out_lr_mult,
        )
        if has_l4:
            inject_conv2d_lora(model, target_prefix="trunk.layer4", rank=layer4_rank, alpha=layer4_rank * 2.0)
            for n, p in model.model.named_parameters():
                if "trunk.layer4." in n and (".lora_" in n or ".bn" in n):
                    p.requires_grad_(True)
                    lr_mults[n] = layer4_lr_mult

        params = [p for p in model.model.parameters() if p.requires_grad]
        fe = model.model.encoder.frontend

        for stage_items, stage_epochs, stage_lr in stages:
            groups = build_protected_param_groups(model, stage_lr, lr_mults, weight_decay=0.03)
            total_steps = max(1, -(-len(stage_items) // batch_size) * stage_epochs)
            opt = torch.optim.AdamW(groups, lr=stage_lr, weight_decay=0.03, betas=(0.9, 0.98))
            sched = build_scheduler(
                opt,
                TrainConfig(epochs=stage_epochs, lr=stage_lr, batch_size=batch_size, schedule="cosine", warmup_frac=0.15, min_lr_ratio=0.05),
                total_steps=total_steps,
            )
            sample_ws = compute_soft_phrase_weights([{"phrase": it[2]} for it in stage_items], power=classifier_power)
            lengths = [it[1][0].size(0) for it in stage_items]

            model.model.train()
            freeze_batchnorm(model)
            opt.zero_grad(set_to_none=True)

            for _ in range(stage_epochs):
                for idxs in bucket_batches(lengths, batch_size, rng, bucket=True):
                    b_raw = [stage_items[j][1][rng.randrange(len(stage_items[j][1]))] for j in idxs]
                    b_phrases = [stage_items[j][2] for j in idxs]
                    b_minf = [stage_items[j][3] for j in idxs]
                    b_sw = [sample_ws[j] for j in idxs] if classifier_power > 0 else None
                    use_teacher = teacher_cache is not None and eff_distill > 0.0

                    if has_l4:
                        cat_l3 = torch.cat([f.to(device, dtype=torch.float32) for f in b_raw], dim=0)
                        h4 = fe.trunk.avgpool(fe.trunk.layer4(cat_l3)).flatten(1)
                        b_feats, off = [], 0
                        for f in b_raw:
                            ti = f.size(0)
                            b_feats.append(h4[off : off + ti])
                            off += ti
                    else:
                        b_feats = b_raw

                    if cutmix_prob > 0.0 and (not use_teacher or rng.random() < 0.5):
                        b_feats, b_phrases, b_minf = apply_temporal_cutmix(
                            b_feats, b_phrases, b_minf, rng, prob=cutmix_prob
                        )
                        use_teacher = False
                        b_sw = None

                    b_teachers = (
                        [teacher_cache[(stage_items[j][0], stage_items[j][2])] for j in idxs]
                        if use_teacher
                        else None
                    )
                    loss = loss_batch_cached(
                        model,
                        b_feats,
                        b_phrases,
                        token_cache=token_cache,
                        ctc_weight=0.1,
                        smoothing=0.1,
                        length_norm=True,
                        teacher_logits_list=b_teachers,
                        distill_alpha=(eff_distill if use_teacher else 0.0),
                        distill_temp=2.0,
                        sample_weights=b_sw,
                        speed_range=(0.85, 1.15),
                        feat_specaug=True,
                        feat_noise=0.02,
                        rng=rng,
                        amp_dtype="",
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            del opt, sched

        if has_l4:
            merge_conv2d_lora(model)

        cur_sd = {
            n: p.detach().float().cpu().clone()
            for n, p in model.model.named_parameters()
            if (not n.startswith(("encoder.frontend.", "frontend.", "decoder.embed.")))
            or (has_l4 and "trunk.layer4." in n)
        }
        if soup_acc is None:
            soup_acc = cur_sd
        else:
            for n, t in cur_sd.items():
                soup_acc[n].add_(t)

    del teacher_cache
    model.model.eval()
    if device == "mps":
        torch.mps.empty_cache()

    assert soup_acc is not None
    if n_soup > 1:
        for t in soup_acc.values():
            t.div_(n_soup)
    tuned = {n: t.to(dtype=start[n].dtype) for n, t in soup_acc.items()}
    alphas = lines_alphas or ((0.88, 0.92, 0.82, 0.65, 0.82) if is_auto else (0.92, 0.96, 0.85, 0.65, 0.85))
    l4_part = {k: v for k, v in tuned.items() if "trunk.layer4." in k}
    rest = {k: v for k, v in tuned.items() if "trunk.layer4." not in k}
    if any(a < 1.0 for a in alphas):
        rest = lines_wise_ft_merge(
            rest,
            base_state,
            alpha_enc=alphas[0],
            alpha_conv=alphas[1],
            alpha_dec_xattn=alphas[2],
            alpha_dec_lm=alphas[3],
            alpha_head=alphas[4],
        )
    if l4_part:
        l4_part = {
            k: (0.90 * v.float() + 0.10 * base_state[k].float()).to(dtype=v.dtype)
            for k, v in l4_part.items()
        }
    return rest | l4_part


def tune_personal_fast(
    participant: str,
    root: Path = RECORDINGS,
    *,
    out_dir: Path = RUNS,
    mode: str = "auto",
    tag: str = "",
    max_fast_clips: int = 30,
    pre_adapter: Path | None = None,
    pre_adapter_helper: Path | None = None,
    soup_seeds: int = 1,
    threshold: float = DEFAULT_THRESHOLD,
    include_trainreq: bool = False,
    seed: int = 0,
    chaplin_pair: tuple[Chaplin, dict[str, torch.Tensor]] | None = None,
    auto_pair: tuple[Chaplin, dict[str, torch.Tensor]] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """End-to-end fast personal tuning for BOTH Chaplin and Auto-AVSR (in-process, zero CV wait)."""
    def _log(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb is not None:
            progress_cb(msg)

    t_total = time.perf_counter()
    kinds = TRAINED_KINDS + (("trainreq",) if include_trainreq else ())
    all_clips = list_clips(root, participant=participant)
    modes = ("aloud", "mouthed", "live")
    clips = usable(all_clips, modes, kinds=kinds)
    if not clips:
        sys.exit(f"No trainable clips for {participant} in {root}. Record with: uv run python -m silent_dive.record --participant {participant} --kind onboard")

    # Prefer mouthed-only when user only recorded onboard clips or <= FAST_CLIP_CUTOFF mouthed clips
    mouthed_only = [c for c in clips if c.meta.get("mode") in ("mouthed", "live")]
    if mode == "auto":
        chosen_mode = "fast" if (len(clips) <= FAST_CLIP_CUTOFF or all(c.meta.get("kind") == "onboard" for c in clips)) else "full"
    else:
        chosen_mode = mode

    if chosen_mode == "fast":
        # Fast onboarding uses mouthed takes when enough are present, and caps at max_fast_clips
        # via submodular viseme-bigram selection so fast mode stays ~18-24s even on large libraries.
        if len(mouthed_only) >= 15:
            clips = mouthed_only
        if max_fast_clips > 0 and len(clips) > max_fast_clips:
            by_phrase: dict[str, Clip] = {}
            for c in clips:
                by_phrase.setdefault(c.meta["phrase"], c)
            chosen_phrases = submodular_select_phrases(list(by_phrase.keys()), max_fast_clips)
            picked = [by_phrase[p] for p in chosen_phrases]
            if len(picked) < max_fast_clips:
                seen_ids = {c.id for c in picked}
                picked.extend([c for c in clips if c.id not in seen_ids][: max_fast_clips - len(picked)])
            clips = picked

    _log(f"[fast_tune:{chosen_mode}] Preparing mouth crops for {len(clips)} clips...")
    for c in clips:
        c.mouth()

    out_dir.mkdir(parents=True, exist_ok=True)
    clean_tag = "".join(ch for ch in tag.strip().lower() if ch.isalnum() or ch == "-").strip("-")
    stem = f"tuned-{participant}-{clean_tag}" if clean_tag else f"tuned-{participant}"
    main_pth = out_dir / f"{stem}.pth"
    helper_pth = out_dir / f"{stem}-helper.pth"
    meta_json = out_dir / f"{stem}.json"

    init_c = torch.load(pre_adapter, map_location="cpu", weights_only=True) if pre_adapter and pre_adapter.exists() else None
    init_a = torch.load(pre_adapter_helper, map_location="cpu", weights_only=True) if pre_adapter_helper and pre_adapter_helper.exists() else None

    # 1. Tune Chaplin on MPS (reusing warm in-memory model if provided)
    t0 = time.perf_counter()
    owned_chap = chaplin_pair is None
    if owned_chap:
        chap = Chaplin(DEVICE)
        chap_start = {k: v.detach().cpu().clone() for k, v in chap.model.state_dict().items()}
    else:
        chap, chap_start = chaplin_pair
    try:
        if chosen_mode == "fast":
            chap_w = train_fast_onboard(chap, chap_start, clips, is_auto=False, init_weights=init_c, seed=seed, progress_cb=progress_cb)
        else:
            chap_w = train_frontier_full(chap, chap_start, clips, is_auto=False, init_weights=init_c, soup_seeds=soup_seeds, seed=seed)
        torch.save(chap_w, main_pth)
    finally:
        if owned_chap:
            del chap, chap_start
        else:
            chap.to("cpu")
            chap.model.load_state_dict(chap_start, strict=True)
            chap.model.eval()
        if DEVICE == "mps":
            torch.mps.empty_cache()
    t_chap = time.perf_counter() - t0
    _log(f"[fast_tune:{chosen_mode}] Chaplin tuned on {len(clips)} clips in {t_chap:.1f}s -> {main_pth}")

    # 2. Tune Auto-AVSR IN-PROCESS (no subprocess spawn overhead!)
    t_auto = 0.0
    if auto_pair is not None or (WEIGHTS / "auto_avsr.pth").exists():
        t1 = time.perf_counter()
        owned_auto = auto_pair is None
        if owned_auto:
            auto = load_autoavsr_in_chaplin(None, device=DEVICE)
            auto_start = {k: v.detach().cpu().clone() for k, v in auto.model.state_dict().items()}
        else:
            auto, auto_start = auto_pair
        if init_a is not None:
            from .models import map_autoavsr_state_dict
            init_a = map_autoavsr_state_dict(init_a)
        try:
            if chosen_mode == "fast":
                auto_w = train_fast_onboard(auto, auto_start, clips, is_auto=True, init_weights=init_a, seed=seed, progress_cb=progress_cb)
            else:
                auto_w = train_frontier_full(auto, auto_start, clips, is_auto=True, init_weights=init_a, soup_seeds=soup_seeds, seed=seed)
            # Save in native Auto-AVSR key layout so both AutoAvsr() and load_autoavsr_in_chaplin() load cleanly!
            torch.save(_extract_autoavsr_key_mapping(auto_w), helper_pth)
        finally:
            if owned_auto:
                del auto, auto_start
            else:
                auto.to("cpu")
                auto.model.load_state_dict(auto_start, strict=True)
                auto.model.eval()
            if DEVICE == "mps":
                torch.mps.empty_cache()
        t_auto = time.perf_counter() - t1
        _log(f"[fast_tune:{chosen_mode}] Auto-AVSR tuned on {len(clips)} clips in {t_auto:.1f}s -> {helper_pth}")

    used_modes = sorted({c.meta["mode"] for c in clips})
    summary = {
        "variant": "+".join(used_modes),
        "threshold": float(threshold),
        "mode": chosen_mode,
        "tag": clean_tag,
        "clips": len(clips),
        "chaplin_s": round(t_chap, 2),
        "auto_avsr_s": round(t_auto, 2),
        "total_s": round(time.perf_counter() - t_total, 2),
    }
    meta_json.write_text(json.dumps(summary, indent=2))
    _log(f"[fast_tune:{chosen_mode}] Done in {summary['total_s']:.1f}s total ({meta_json})")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--out-dir", type=Path, default=RUNS)
    ap.add_argument("--mode", choices=("auto", "fast", "full"), default="auto")
    ap.add_argument("--tag", default="", help="optional suffix so multiple lab models coexist (e.g. fast, frontier)")
    ap.add_argument("--max-fast-clips", type=int, default=30, help="submodular cap in fast mode (0 disables)")
    ap.add_argument("--pre-adapter", type=Path, default=None, help="optional cross-speaker silent pre-adapter for Chaplin")
    ap.add_argument("--pre-adapter-helper", type=Path, default=None, help="optional cross-speaker silent pre-adapter for Auto-AVSR")
    ap.add_argument("--soup-seeds", type=int, default=1)
    ap.add_argument("--include-trainreq", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    tune_personal_fast(
        a.participant,
        a.root,
        out_dir=a.out_dir,
        mode=a.mode,
        tag=a.tag,
        max_fast_clips=a.max_fast_clips,
        pre_adapter=a.pre_adapter,
        pre_adapter_helper=a.pre_adapter_helper,
        soup_seeds=a.soup_seeds,
        include_trainreq=a.include_trainreq,
        seed=a.seed,
    )


if __name__ == "__main__":
    main()
