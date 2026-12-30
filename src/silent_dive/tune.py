"""Step 3: tune the lip reader to one person, and test it only on phrases it never trained on.

    uv run python -m silent_dive.tune --participant p1 [--only-helper]

Five folds: train on 4 groups of phrases, test on the fifth, rotate. Every clip of a phrase stays on one side.
The method is Auto-AVSR's (same loss mix, crops and time masks, Apache 2.0), adapted for Apple silicon with
batched MPS kernels, cosine scheduling, and length-normalized loss. It starts from Chaplin's weights, which share
Auto-AVSR's design and read better on paper (19.1% against 20.3% error). At the end Auto-AVSR's own weights are tuned
the same way (with LwF distillation and WiSE-FT), as the helper that pair.py reads with.
"""

import argparse
import dataclasses
import hashlib
import json
import multiprocessing
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from . import RECORDINGS, RUNS, WEIGHTS
from .clip import Clip, list_clips
from .kernels import encode_batch, loss_batch, make_non_pad_mask, patch_model_kernels, subsequent_mask
from .models import DEVICE, AutoAvsr, Chaplin
from .rank import in_use, pick_threshold
from .score import READINGS, commands_for, phrase_fold, record, word_accuracy
from .train_opt import (
    TrainConfig,
    augment_vsr,
    bucket_batches,
    build_optimizer,
    build_scheduler,
    distill_kl_loss,
    freeze_batchnorm,
    wise_ft_merge,
)

EPOCHS, LR, BATCH = 8, 5e-5, 8
CTC_WEIGHT, SMOOTHING = 0.1, 0.1
FROZEN = ("encoder.frontend.", "frontend.", "decoder.embed.")  # Chaplin's name and Auto-AVSR's for the first layers

CHAPLIN_OPT = {
    "lr_mult": 1.0,
    "schedule": "cosine",
    "no_decay_1d": True,
    "length_norm": True,
    "safe_speed": True,
    "bucket_by_length": False,
    "stage1_offset": -1,
    "two_stage_mouthed_epochs": 3,
    "stage2_lr_mult": 0.3,
    "distill_alpha": 0.0,
    "distill_temp": 2.0,
    "wise_ft_alpha": 1.0,
    "soup_seeds": 1,
}

AUTO_AVSR_OPT = {
    "lr_mult": 0.75,
    "schedule": "cosine",
    "no_decay_1d": True,
    "length_norm": True,
    "safe_speed": True,
    "bucket_by_length": False,
    "stage1_offset": 0,
    "two_stage_mouthed_epochs": 0,
    "stage2_lr_mult": 1.0,
    "distill_alpha": 0.20,
    "distill_temp": 2.0,
    "wise_ft_alpha": 0.92,
    "soup_seeds": 1,
}


def recipe_hash() -> str:
    """Short canonical fingerprint of the active training recipes for experiment/resume verification."""
    payload = json.dumps({"chaplin": CHAPLIN_OPT, "auto_avsr": AUTO_AVSR_OPT}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def augment(crops: np.ndarray, rng: random.Random) -> np.ndarray:
    """Random 88-pixel crop, mirror, speed (0.8 to 1.2) and masked moments."""
    n = len(crops)
    x = crops[np.linspace(0, n - 1, max(8, round(n * rng.uniform(0.8, 1.2)))).round().astype(int)]
    dy, dx = rng.randint(0, 8), rng.randint(0, 8)
    x = x[:, dy : dy + 88, dx : dx + 88].copy()
    if rng.random() < 0.5:
        x = x[:, :, ::-1].copy()
    for _ in range(len(x) // 25 + 1):
        start = rng.randrange(len(x))
        x[start : start + rng.randint(0, 10)] = 107  # the mean gray level: 0 after normalising
    return x


def loss_of(model: Chaplin, crops: np.ndarray, phrase: str) -> torch.Tensor:
    enc, y = model.encode(crops), torch.tensor(model.tokenize(phrase), dtype=torch.long)
    log_p = model.model.ctc.ctc_lo(model.model.ctc.dropout(enc)).log_softmax(-1).cpu()  # no CTC loss on the Mac GPU
    ctc = F.ctc_loss(log_p[:, None], y[None], torch.tensor([len(log_p)]), torch.tensor([len(y)]),
                     reduction="sum", zero_infinity=True).to(model.device)
    eos = torch.tensor([model.eos], dtype=torch.long)
    inp, out = torch.cat([eos, y])[None].to(model.device), torch.cat([y, eos]).to(model.device)
    logits, _ = model.model.decoder(inp, subsequent_mask(inp.size(1), device=inp.device)[None], enc[None], None)
    return CTC_WEIGHT * ctc + (1 - CTC_WEIGHT) * F.cross_entropy(logits[0], out, label_smoothing=SMOOTHING, reduction="sum")


def _min_ctc_frames(tokens: list[int]) -> int:
    if len(tokens) <= 1:
        return len(tokens)
    return len(tokens) + sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)


def _supports_batched(model) -> bool:
    e2e = getattr(model, "model", None)
    enc = getattr(e2e, "encoder", None)
    return isinstance(e2e, torch.nn.Module) and hasattr(enc, "embed") and hasattr(enc, "encoders")


def _recipe_for(model) -> dict:
    return AUTO_AVSR_OPT if getattr(model, "name", "chaplin") == "auto_avsr" else CHAPLIN_OPT


@torch.no_grad()
def _precompute_teacher_logits(
    model,
    items: list[tuple[object, np.ndarray, str, int, str]],
    token_cache: dict[str, list[int]],
    batch_size: int,
) -> dict[tuple[object, str], torch.Tensor]:
    """Cache untuned pretrained decoder logits (fp16 on CPU) once per unique (clip_id, phrase)."""
    unique: list[tuple[tuple[object, str], np.ndarray, str]] = []
    seen: set[tuple[object, str]] = set()
    for cid, crops, phrase, _, _ in items:
        key = (cid, phrase)
        if key not in seen:
            seen.add(key)
            unique.append((key, crops, phrase))

    model.model.eval()
    eos = torch.tensor([model.eos], dtype=torch.long)
    cache: dict[tuple[object, str], torch.Tensor] = {}
    for i in range(0, len(unique), batch_size):
        chunk = unique[i : i + batch_size]
        batch_crops = [crops for _, crops, _ in chunk]
        enc, lengths, _ = encode_batch(model, batch_crops)
        t_max = enc.size(1)
        lens_list = lengths.detach().cpu().tolist()
        enc_mask = make_non_pad_mask(lengths, max_len=t_max) if min(lens_list) < t_max else None
        ys = [torch.tensor(token_cache[phrase], dtype=torch.long) for _, _, phrase in chunk]
        inp = pad_sequence(
            [torch.cat([eos, y]) for y in ys], batch_first=True, padding_value=model.eos
        ).to(enc.device)
        tgt_mask = subsequent_mask(inp.size(1), device=enc.device).unsqueeze(0)
        logits, _ = model.model.decoder(inp, tgt_mask, enc, enc_mask)
        for j, ((key, _, _), y) in enumerate(zip(chunk, ys)):
            cache[key] = logits[j, : len(y) + 1].detach().to(device="cpu", dtype=torch.float16)
    return cache


def _loss_batch_with_distill(
    model,
    crops_list: list[np.ndarray],
    phrases: list[str],
    teacher_logits_list: list[torch.Tensor],
    *,
    token_cache: dict[str, list[int]],
    ctc_weight: float,
    smoothing: float,
    length_norm: bool,
    distill_alpha: float,
    distill_temp: float,
) -> torch.Tensor:
    b = len(crops_list)
    enc, lengths, _ = encode_batch(model, crops_list)
    device = enc.device
    t_max = enc.size(1)
    lens_list = lengths.detach().cpu().tolist()
    enc_mask = make_non_pad_mask(lengths, max_len=t_max) if min(lens_list) < t_max else None

    ys = [torch.tensor(token_cache[p], dtype=torch.long) for p in phrases]
    eos = torch.tensor([model.eos], dtype=torch.long)
    att_weight = 1.0 - ctc_weight
    per_sample = torch.zeros(b, dtype=torch.float32, device=device)

    kd_per_sample = None
    if att_weight > 0.0 or distill_alpha > 0.0:
        inp = pad_sequence(
            [torch.cat([eos, y]) for y in ys], batch_first=True, padding_value=model.eos
        ).to(device)
        out = pad_sequence(
            [torch.cat([y, eos]) for y in ys], batch_first=True, padding_value=-1
        ).to(device)
        tgt_mask = subsequent_mask(inp.size(1), device=device).unsqueeze(0)
        logits, _ = model.model.decoder(inp, tgt_mask, enc, enc_mask)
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
            ).view(b, -1)
            att_per_sample = ce_tokens.sum(dim=1)
            if length_norm:
                att_per_sample = att_per_sample / token_counts
            per_sample = per_sample + att_weight * att_per_sample
        if distill_alpha > 0.0:
            teacher_pad = pad_sequence(teacher_logits_list, batch_first=True, padding_value=0.0).to(
                device=device, dtype=torch.float32
            )
            kd_tokens = distill_kl_loss(
                logits_f, teacher_pad, mask=valid_tok, temp=distill_temp, reduction="none"
            )
            kd_per_sample = kd_tokens.sum(dim=1)
            if length_norm:
                kd_per_sample = kd_per_sample / token_counts

    if ctc_weight > 0.0:
        ctc_mod = model.model.ctc
        ctc_logits = ctc_mod.ctc_lo(ctc_mod.dropout(enc))
        log_p_cpu = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1).cpu()
        in_lens_cpu = torch.tensor(lens_list, dtype=torch.long)
        tgt_lens_cpu = torch.tensor([len(y) for y in ys], dtype=torch.long)
        valid = [
            i for i in range(b)
            if tgt_lens_cpu[i] > 0 and in_lens_cpu[i] >= _min_ctc_frames(token_cache[phrases[i]])
        ]
        if not valid:
            ctc_vals = torch.zeros(b, dtype=torch.float32, device=device) + (ctc_logits.float().sum() * 0.0)
        elif len(valid) == b:
            ctc_vals = F.ctc_loss(
                log_p_cpu, torch.cat(ys), in_lens_cpu, tgt_lens_cpu, reduction="none", zero_infinity=True
            ).to(device)
        else:
            ctc_v = F.ctc_loss(
                log_p_cpu[:, valid, :],
                torch.cat([ys[i] for i in valid]),
                in_lens_cpu[valid],
                tgt_lens_cpu[valid],
                reduction="none",
                zero_infinity=True,
            )
            ctc_flat = torch.zeros(b, dtype=torch.float32)
            ctc_flat[valid] = ctc_v
            ctc_vals = ctc_flat.to(device)
        if length_norm:
            ctc_vals = ctc_vals / tgt_lens_cpu.clamp_min(1).to(device=device, dtype=torch.float32)
        per_sample = per_sample + ctc_weight * ctc_vals

    if kd_per_sample is not None:
        per_sample = per_sample + distill_alpha * kd_per_sample
    return per_sample.mean()


def train(model: Chaplin, start: dict, clips: list[Clip], seed: int = 0) -> dict:
    """Tune from the untuned weights `start`. Returns the tuned part of the weights."""
    recipe = _recipe_for(model)
    epochs = int(EPOCHS)
    batch_size = max(1, int(BATCH))
    base_lr = float(LR) * float(recipe["lr_mult"])
    cfg = TrainConfig(
        epochs=epochs,
        lr=base_lr,
        batch_size=batch_size,
        ctc_weight=float(CTC_WEIGHT),
        smoothing=float(SMOOTHING),
        schedule=recipe["schedule"],
        no_decay_1d=recipe["no_decay_1d"],
        length_norm=recipe["length_norm"],
        safe_speed=recipe["safe_speed"],
        distill_alpha=recipe["distill_alpha"],
        distill_temp=recipe["distill_temp"],
        wise_ft_alpha=recipe["wise_ft_alpha"],
        batched=True,
        bucket_by_length=recipe["bucket_by_length"],
    )

    model.model.load_state_dict(start)
    model.to(DEVICE)
    use_batched = _supports_batched(model)
    if isinstance(getattr(model, "model", None), torch.nn.Module):
        patch_model_kernels(model)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    for name, p in model.model.named_parameters():
        p.requires_grad_(not name.startswith(FROZEN))
    params = [p for p in model.model.parameters() if p.requires_grad]
    if not clips or epochs <= 0:
        model.model.eval()
        return {n: p.detach().cpu().clone() for n, p in model.model.named_parameters() if p.requires_grad}

    # Deduplicate c.mouth() by clip id (avoids double-loading repeated clips in Recipe C) and cache tokens.
    mouth_cache: dict[object, np.ndarray] = {}
    token_cache: dict[str, list[int]] = {}
    items: list[tuple[object, np.ndarray, str, int, str]] = []
    for c in clips:
        cid = getattr(c, "id", id(c))
        crops = mouth_cache.get(cid)
        if crops is None:
            crops = c.mouth()
            mouth_cache[cid] = crops
        phrase = c.meta["phrase"]
        toks = token_cache.get(phrase)
        if toks is None:
            toks = model.tokenize(phrase)
            token_cache[phrase] = toks
        items.append((cid, crops, phrase, max(8, _min_ctc_frames(toks)), c.meta.get("mode", "")))

    teacher_cache = (
        _precompute_teacher_logits(model, items, token_cache, batch_size)
        if (use_batched and cfg.distill_alpha > 0.0)
        else None
    )

    stage2_cfg = int(recipe["two_stage_mouthed_epochs"])
    has_aloud = any(mode == "aloud" for *_, mode in items)
    # Include reviewed silent live takes alongside mouthed clips in Stage 2 specialization.
    silent_items = [it for it in items if it[4] in ("mouthed", "live")]
    # Skip Stage 2 when clips are already predominantly silent (e.g. tune_requests Recipe B/C).
    if stage2_cfg > 0 and epochs >= 4 and has_aloud and silent_items and (len(silent_items) / len(items) < 0.75):
        stage1_epochs = max(1, epochs + int(recipe.get("stage1_offset", 0)))
        stage2_epochs = stage2_cfg
        stages = [
            (items, stage1_epochs, base_lr),
            (silent_items, stage2_epochs, base_lr * float(recipe["stage2_lr_mult"])),
        ]
    else:
        stages = [(items, epochs, base_lr)]

    n_soup = max(1, int(recipe.get("soup_seeds", 1))) if epochs >= 6 else 1
    soup_acc: dict[str, torch.Tensor] | None = None
    for s_idx in range(n_soup):
        if s_idx > 0:
            model.model.load_state_dict(start)
            model.to(DEVICE)
            for name, p in model.model.named_parameters():
                p.requires_grad_(not name.startswith(FROZEN))
            params = [p for p in model.model.parameters() if p.requires_grad]
        torch.manual_seed(seed + s_idx)
        rng = random.Random(seed + s_idx)

        for stage_items, stage_epochs, stage_lr in stages:
            stage_cfg = dataclasses.replace(cfg, epochs=stage_epochs, lr=stage_lr)
            total_steps = -(-len(stage_items) // batch_size) * stage_epochs
            opt = build_optimizer(model, stage_cfg, total_steps=total_steps, apply_freeze=False)
            sched = build_scheduler(opt, stage_cfg, total_steps=total_steps)
            opt.zero_grad(set_to_none=True)
            model.model.train()
            freeze_batchnorm(model)
            lengths = [len(it[1]) for it in stage_items]
            for _ in range(stage_epochs):
                for idxs in bucket_batches(lengths, batch_size, rng, bucket=stage_cfg.bucket_by_length):
                    batch_crops = [
                        augment_vsr(stage_items[j][1], rng, stage_cfg, min_frames=stage_items[j][3])
                        for j in idxs
                    ]
                    batch_phrases = [stage_items[j][2] for j in idxs]
                    if not use_batched:
                        for crops, phrase in zip(batch_crops, batch_phrases):
                            (loss_of(model, crops, phrase) / len(idxs)).backward()
                    elif teacher_cache is None:
                        loss = loss_batch(
                            model,
                            batch_crops,
                            batch_phrases,
                            ctc_weight=stage_cfg.ctc_weight,
                            smoothing=stage_cfg.smoothing,
                            length_norm=stage_cfg.length_norm,
                        )
                        loss.backward()
                    else:
                        batch_teachers = [teacher_cache[(stage_items[j][0], stage_items[j][2])] for j in idxs]
                        loss = _loss_batch_with_distill(
                            model,
                            batch_crops,
                            batch_phrases,
                            batch_teachers,
                            token_cache=token_cache,
                            ctc_weight=stage_cfg.ctc_weight,
                            smoothing=stage_cfg.smoothing,
                            length_norm=stage_cfg.length_norm,
                            distill_alpha=stage_cfg.distill_alpha,
                            distill_temp=stage_cfg.distill_temp,
                        )
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, stage_cfg.grad_clip)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            del opt, sched
            if DEVICE == "mps":
                torch.mps.empty_cache()

        if soup_acc is None:
            soup_acc = {
                n: p.detach().float().cpu().clone()
                for n, p in model.model.named_parameters()
                if p.requires_grad
            }
        else:
            for n, p in model.model.named_parameters():
                if p.requires_grad:
                    soup_acc[n].add_(p.detach().float().cpu())

    del teacher_cache
    model.model.eval()
    if soup_acc is None:
        return {}
    if n_soup > 1:
        for t in soup_acc.values():
            t.div_(n_soup)
    tuned = {
        n: t.to(dtype=start[n].dtype if n in start else t.dtype)
        for n, t in soup_acc.items()
    }
    del soup_acc
    if cfg.wise_ft_alpha < 1.0:
        tuned = wise_ft_merge(tuned, start, cfg.wise_ft_alpha)
    if DEVICE == "mps":
        torch.mps.empty_cache()
    return tuned


TRAINED_KINDS = ("command", "sample", "classifier", "live", "onboard")  # never "request", and "trainreq" only where asked for


def usable(clips: list[Clip], modes: tuple[str, ...], kinds=TRAINED_KINDS, repeat: dict[str, int] | None = None) -> list[Clip]:
    """The clips to train on. repeat: kind -> how many times each of its clips is listed (once if not given)."""
    return [c for c in clips if c.meta["kind"] in kinds and c.meta["mode"] in modes
            for _ in range((repeat or {}).get(c.meta["kind"], 1))]


_reader = None


def read_clips(weights: Path, clips: list[Clip], commands: list[str]) -> dict:
    """Runs in a reader process on the CPU, while the GPU trains the next fold."""
    global _reader
    if _reader is None:
        torch.set_num_threads(4)
        _reader = Chaplin()
    _reader.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
    return {c.id: record(_reader, c, commands) for c in clips}


def cross_validate(name: str, model: Chaplin, start: dict, clips: list[Clip], modes: tuple[str, ...], readers,
                   split=None, folder: Path | None = None) -> dict:
    """One record per clip, always from a model that never trained on that clip's phrase.

    split(fold) -> (clips to train on, clips to read) replaces the usual folds; together its folds must read all of `clips`.
    folder: where the readings go instead of READINGS.
    """
    commands, pending, records = commands_for(clips), [], {}

    def _collect(wait: bool) -> None:
        nonlocal records
        left = []
        for path, fold_jobs in pending:
            if not wait and not all(job.done() for job in fold_jobs):
                left.append((path, fold_jobs))
                continue
            for job in fold_jobs:
                records |= job.result()
            path.unlink(missing_ok=True)
        pending[:] = left

    with tempfile.TemporaryDirectory() as tmp:
        for fold in range(5):
            _collect(wait=False)
            if split:
                fit, test = split(fold)
            else:
                test = [c for c in clips if phrase_fold(c.meta["phrase"]) == fold]
                fit = usable([c for c in clips if phrase_fold(c.meta["phrase"]) != fold], modes)
            if both := {c.meta["phrase"] for c in test} & {c.meta["phrase"] for c in fit}:
                raise AssertionError(f"phrases on both sides of the split: {sorted(both)}")
            t, weights = time.time(), Path(tmp) / f"{fold}.pth"
            torch.save(train(model, start, fit), weights)
            print(f"{name} fold {fold + 1}/5: trained on {len(fit)} clips in {time.time() - t:.0f} s", flush=True)
            fold_jobs = [readers.submit(read_clips, weights, test[i::2], commands) for i in range(2)]
            pending.append((weights, fold_jobs))
        _collect(wait=True)
    if records.keys() != {c.id for c in clips}:
        raise AssertionError("readings do not match the test clips")
    folder = folder or READINGS
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"clips": records}))
    return records


def tune_helper(participant: str, root: Path) -> None:
    """Tune Auto-AVSR on the kinds of takes that worked best for the main model."""
    if not (WEIGHTS / "auto_avsr.pth").exists():
        return print("No helper model: weights/auto_avsr.pth is missing (scripts/setup.sh fetches it).")
    main_model = RUNS / f"tuned-{participant}.json"
    if not main_model.exists():
        sys.exit(f"Tune the main model first: --participant {participant} without --only-helper.")
    modes = tuple(json.loads(main_model.read_text())["variant"].split("+"))
    model, out = AutoAvsr(), RUNS / f"tuned-{participant}-helper.pth"
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    torch.save(train(model, start, usable(list_clips(root, participant=participant), modes)), out)
    print(f"Helper model tuned: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--only-helper", action="store_true", help="the main model is tuned already: add the helper")
    ap.add_argument("--fast", action="store_true", help="fast onboarding/frontier tune via fast_tune.py (~25s for both models, skips 10-model CV)")
    a = ap.parse_args()
    if a.fast:
        from .fast_tune import tune_personal_fast
        tune_personal_fast(a.participant, a.root)
        return
    if a.only_helper:
        return tune_helper(a.participant, a.root)
    model = Chaplin()
    start = {k: v.clone() for k, v in model.model.state_dict().items()}
    out = RUNS / f"tuned-{a.participant}.json"

    clips = [c for c in list_clips(a.root, participant=a.participant)
             if c.meta["kind"] not in ("demo", "request", "trainreq")]  # not read here either: see tune_requests.py
    variants = {"aloud": ("aloud",), "aloud+mouthed": ("aloud", "mouthed")}
    if not usable(clips, ("mouthed",)):
        del variants["aloud+mouthed"]
    elif live := usable(clips, ("live",)):  # reviewed takes from live.py
        variants["aloud+mouthed+live"] = ("aloud", "mouthed", "live")
    if len({phrase_fold(c.meta["phrase"]) for c in usable(clips, ("aloud",))}) < 5:
        sys.exit("Need phrases said aloud in all 5 groups. Finish the recording first.")
    for c in clips:
        c.mouth()  # cached now, so the trainer and readers never write the same crop file at once
    # The goal is measured on the 50 commands: Step 4b's extra takes help training but would overweight 10 phrases here.
    target = usable(clips, ("mouthed",), ("command", "sample")) or usable(clips, ("aloud",))
    best = None
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as readers:
        for variant, modes in variants.items():
            records = cross_validate(f"{a.participant}-tuned-{variant}", model, start, clips, modes, readers)
            acc, low, high = word_accuracy([(c.meta["phrase"], records[c.id]["text"]) for c in target])
            print(f"{variant}: {acc:.0%} of words right on unseen phrases ({low:.0%} to {high:.0%})", flush=True)
            if "aloud+mouthed+live" in variants:
                real, low, high = word_accuracy([(c.meta["phrase"], records[c.id]["text"]) for c in live])
                print(f"{variant}: {real:.0%} on {len(live)} live takes ({low:.0%} to {high:.0%})", flush=True)
            if best is None or acc > best[0]:
                best = (acc, variant, modes, records)
    _, variant, modes, records = best
    threshold = pick_threshold([r["ranked"][0][1] - r["free"] for c in target
                                if (r := records[c.id])["ranked"][0][0] == c.meta["phrase"]])
    torch.save(train(model, start, usable(clips, modes)), out.with_suffix(".pth"))
    out.write_text(json.dumps({"variant": variant, "threshold": threshold}))
    print(f"Final model tuned on every phrase ({variant}): {out.with_suffix('.pth')}", flush=True)
    # Its own process: the upstream packages clash.
    subprocess.run([sys.executable, "-m", "silent_dive.tune", "--participant", a.participant, "--root", str(a.root),
                    "--only-helper"], check=True)
    if in_use(a.participant) != a.participant:
        print("Note: the app goes on reading with those, not with the models just tuned.", flush=True)


if __name__ == "__main__":
    main()
