"""Step 3: tune the lip reader to one person, and test it only on phrases it never trained on.

    uv run python -m silent_dive.tune --participant p1 [--only-helper]

Five folds: train on 4 groups of phrases, test on the fifth, rotate. Every clip of a phrase stays on one side.
The method is Auto-AVSR's (same loss mix, crops and time masks, Apache 2.0), cut down to one Mac: one clip at a
time, a small learning rate, and only part of the model. It starts from Chaplin's weights, which share
Auto-AVSR's design and read better on paper (19.1% against 20.3% error). At the end Auto-AVSR's own weights are tuned
the same way, as the helper that pair.py reads with.
"""

import argparse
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

from . import RECORDINGS, RUNS, WEIGHTS
from .clip import Clip, list_clips
from .models import DEVICE, AutoAvsr, Chaplin
from .rank import in_use, pick_threshold
from .score import READINGS, commands_for, phrase_fold, record, word_accuracy

EPOCHS, LR, BATCH = 8, 5e-5, 8
CTC_WEIGHT, SMOOTHING = 0.1, 0.1
FROZEN = ("encoder.frontend.", "frontend.", "decoder.embed.")  # Chaplin's name and Auto-AVSR's for the first layers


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
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask

    enc, y = model.encode(crops), torch.tensor(model.tokenize(phrase))
    log_p = model.model.ctc.ctc_lo(model.model.ctc.dropout(enc)).log_softmax(-1).cpu()  # no CTC loss on the Mac GPU
    ctc = F.ctc_loss(log_p[:, None], y[None], torch.tensor([len(log_p)]), torch.tensor([len(y)]),
                     reduction="sum", zero_infinity=True).to(model.device)
    eos = torch.tensor([model.eos])
    inp, out = torch.cat([eos, y])[None].to(model.device), torch.cat([y, eos]).to(model.device)
    logits, _ = model.model.decoder(inp, subsequent_mask(inp.size(1), device=inp.device)[None], enc[None], None)
    return CTC_WEIGHT * ctc + (1 - CTC_WEIGHT) * F.cross_entropy(logits[0], out, label_smoothing=SMOOTHING, reduction="sum")


def train(model: Chaplin, start: dict, clips: list[Clip], seed: int = 0) -> dict:
    """Tune from the untuned weights `start`. Returns the tuned part of the weights."""
    model.model.load_state_dict(start)
    model.to(DEVICE)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    for name, p in model.model.named_parameters():
        p.requires_grad_(not name.startswith(FROZEN))
    params = [p for p in model.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.03, betas=(0.9, 0.98))
    steps = -(-len(clips) // BATCH) * EPOCHS
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.2)
    data = [(c.mouth(), c.meta["phrase"]) for c in clips]
    model.model.train()
    for m in model.model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()  # one clip at a time would ruin the running statistics
    for _ in range(EPOCHS):
        rng.shuffle(data)
        for i in range(0, len(data), BATCH):
            batch = data[i : i + BATCH]
            for crops, phrase in batch:
                (loss_of(model, augment(crops, rng), phrase) / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            schedule.step()
            opt.zero_grad()
    model.model.eval()
    return {n: p.detach().cpu().clone() for n, p in model.model.named_parameters() if p.requires_grad}


TRAINED_KINDS = ("command", "sample", "classifier", "live")  # never "request", and "trainreq" only where asked for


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
    commands, jobs, records = commands_for(clips), [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for fold in range(5):
            if split:
                fit, test = split(fold)
            else:
                test = [c for c in clips if phrase_fold(c.meta["phrase"]) == fold]
                fit = usable([c for c in clips if phrase_fold(c.meta["phrase"]) != fold], modes)
            assert not {c.meta["phrase"] for c in test} & {c.meta["phrase"] for c in fit}
            t, weights = time.time(), Path(tmp) / f"{fold}.pth"
            torch.save(train(model, start, fit), weights)
            print(f"{name} fold {fold + 1}/5: trained on {len(fit)} clips in {time.time() - t:.0f} s", flush=True)
            jobs += [readers.submit(read_clips, weights, test[i::2], commands) for i in range(2)]
        for job in jobs:
            records |= job.result()
    assert records.keys() == {c.id for c in clips}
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
    a = ap.parse_args()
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
    # The goal is measured on the 50 commands: Step 4b's extra takes help training but would overweight 10 phrases here.
    target = usable(clips, ("mouthed",), ("command", "sample")) or usable(clips, ("aloud",))
    best = None
    readers = ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"))
    for variant, modes in variants.items():
        records = cross_validate(f"{a.participant}-tuned-{variant}", model, start, clips, modes, readers)
        acc, low, high = word_accuracy([(c.meta["phrase"], records[c.id]["text"]) for c in target])
        print(f"{variant}: {acc:.0%} of words right on unseen phrases ({low:.0%} to {high:.0%})", flush=True)
        if "aloud+mouthed+live" in variants:
            real, low, high = word_accuracy([(c.meta["phrase"], records[c.id]["text"]) for c in live])
            print(f"{variant}: {real:.0%} on {len(live)} live takes ({low:.0%} to {high:.0%})", flush=True)
        if best is None or acc > best[0]:
            best = (acc, variant, modes, records)
    readers.shutdown()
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
