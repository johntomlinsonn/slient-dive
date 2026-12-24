"""Step 3, second round: does the other person's data help? Loop: plan/loops/step-3-pooled-tuning.md

    uv run python -m silent_dive.pooled --arms A B C D [--participants p1 p2] [--seed 0] [--smoke]
                                        [--resume] [--out NAME.md] [--force]

    A  own only        that person's takes, as tune.py does
    B  pooled          one model per fold on everyone's takes
    C  transfer        the other person's takes first, then that person's own
    D  learning curve  25%, 50% and 75% of that person's own phrases

Everyone shares the same five phrase folds, so a model tested on fold k never saw a fold k phrase from anyone.
The model, its preprocessing and the training recipe are tune.py's. Models trained here contain faces: they sit in a
temporary folder inside runs/ and are deleted once read. Readings are saved as soon as each model has been read, so
after a crash the same command with --resume goes on from the first unfinished fold.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import resource
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from . import RECORDINGS, RUNS, tune
from .clip import Clip, list_clips
from .models import DEVICE, Chaplin
from .phrases import FOLDS
from .score import commands_for, edits, mac, phrase_fold, ranking, word_accuracy, words

MODES = ("aloud", "mouthed")  # what tune.py ships
SHARES = (25, 50, 75)
MIN_GAIN = 3.0  # points, from the loop file. Only Jack and Ahan together change it.
RESAMPLES = 2000
SMOKE_PHRASES = {*FOLDS[0][:2], *(fold[0] for fold in FOLDS[1:])}


def split(clips: list[Clip], fold: int) -> tuple[list[Clip], list[Clip]]:
    """(clips to train on, clips to test on)."""
    test = [c for c in clips if phrase_fold(c.meta["phrase"]) == fold]
    return tune.usable([c for c in clips if phrase_fold(c.meta["phrase"]) != fold], MODES), test


def check_split(fit: list[Clip], test: list[Clip]) -> None:
    both = {c.meta["phrase"] for c in fit} & {c.meta["phrase"] for c in test}
    if both:  # raised, not asserted: python -O drops asserts
        raise AssertionError(f"phrases on both sides of the split: {sorted(both)}")


def share_of(fit: list[Clip], percent: int) -> list[Clip]:
    """That share of the phrases, with every take of each. Always the same choice, and 25% is inside 50%."""
    phrases = sorted({c.meta["phrase"] for c in fit})
    random.Random(0).shuffle(phrases)
    keep = set(phrases[: max(1, round(len(phrases) * percent / 100))])
    return [c for c in fit if c.meta["phrase"] in keep]


def target(clips: list[Clip]) -> list[Clip]:
    """What the score is measured on: the mouthed commands, as in tune.py."""
    return tune.usable(clips, ("mouthed",), ("command", "sample"))


def systems_of(arms: list[str], people: list[str]) -> list[str]:
    names = [n for arm in arms for n in ([f"D{s}" for s in SHARES] if arm == "D" else [arm])]
    return [f"{n}-{who}" for n in names for who in people]


def settings_of(clips: dict[str, list[Clip]], seed: int) -> dict:
    """Saved with the readings. A resumed run must match all of it, or it would mix two experiments."""
    ids = "\n".join(c.id for cs in clips.values() for c in cs)
    return {"seed": seed, "epochs": tune.EPOCHS, "lr": tune.LR, "recipe": tune.recipe_hash(),
            "participants": list(clips), "clips_hash": hashlib.sha256(ids.encode()).hexdigest()[:16]}


class Trainer:
    """Trains on the GPU while two reader processes score the finished models on the CPU."""

    def __init__(self, clips: dict[str, list[Clip]], seed: int, tmp: Path, readers: ProcessPoolExecutor, folder: Path):
        self.clips, self.seed, self.tmp, self.readers, self.folder = clips, seed, tmp, readers, folder
        self.settings = settings_of(clips, seed)
        self.model = Chaplin()
        self.start = {k: v.clone() for k, v in self.model.model.state_dict().items()}
        self.waiting: list[tuple[Path, list]] = []  # (weights file, [(system, job), ...])
        self.records = defaultdict(dict)  # system, such as "A-p1" -> clip id -> record
        self.counts = defaultdict(dict)  # system -> fold -> training clips
        self.checked = defaultdict(int)  # fold -> training sets that passed check_split
        self.gpu_gb = 0.0

    def train(self, label: str, fold: int, fit: list[Clip], first: dict | None = None) -> dict:
        """The tuned weights. `first` holds tuned weights to continue from."""
        check_split(fit, [c for cs in self.clips.values() for c in split(cs, fold)[1]])
        self.checked[fold] += 1
        t = time.time()
        tuned = tune.train(self.model, self.start | (first or {}), fit, self.seed)
        if DEVICE == "mps":
            self.gpu_gb = max(self.gpu_gb, torch.mps.driver_allocated_memory() / 1e9)
        print(f"fold {fold + 1}: {label} trained on {len(fit)} clips in {time.time() - t:.0f} s", flush=True)
        return tuned

    def read(self, arm: str, people: list[str], fold: int, tuned: dict, count: str) -> None:
        """Queue the model to read each person's clips of the fold it never saw."""
        self.collect(wait=False)
        path, jobs = self.tmp / f"{arm}-{'-'.join(people)}-{fold}.pth", []
        torch.save(tuned, path)
        for who in people:
            system, test = f"{arm}-{who}", split(self.clips[who], fold)[1]
            self.counts[system][fold] = count
            jobs += [(system, self.readers.submit(tune.read_clips, path, test[i::2], commands_for(self.clips[who])))
                     for i in range(2)]
        self.waiting.append((path, jobs))

    def collect(self, wait: bool) -> None:
        """Save finished readings and delete their weights: about 1 GB each, too much to keep them all."""
        left = []
        for path, jobs in self.waiting:
            if not wait and not all(job.done() for _, job in jobs):
                left.append((path, jobs))
                continue
            for system, job in jobs:
                self.records[system] |= job.result()
            for system in {system for system, _ in jobs}:
                self.save(system)
            path.unlink()
        self.waiting = left

    def save(self, system: str) -> None:
        path = self.folder / f"{system}.json"
        part = path.with_suffix(".part")  # renamed when complete, so a crash never leaves half a file
        part.write_text(json.dumps({"settings": self.settings, "counts": self.counts[system], "checked": self.checked,
                                    "clips": self.records[system]}))
        os.replace(part, path)

    def resume(self, folds: range, arms: list[str]) -> list[int]:
        """Load the folds that every arm has finished, and return them. Half-finished folds are run again."""
        saved = {}
        for system in systems_of(arms, list(self.clips)):
            path = self.folder / f"{system}.json"
            saved[system] = json.loads(path.read_text()) if path.exists() else {"clips": {}}
            if path.exists() and saved[system].get("settings") != self.settings:
                sys.exit(f"Cannot resume: {path} was made with other settings or clips.\n"
                         f"  saved: {saved[system].get('settings')}\n  now:   {self.settings}")
        done = []
        for fold in folds:
            ids = {system: [c.id for c in split(self.clips[system.split("-", 1)[1]], fold)[1]] for system in saved}
            if not all(i in saved[system]["clips"] for system in saved for i in ids[system]):
                continue
            done.append(fold)
            for system, old in saved.items():
                self.records[system] |= {i: old["clips"][i] for i in ids[system]}
                self.counts[system][fold] = old["counts"][str(fold)]
                self.checked[fold] = max(self.checked[fold], old["checked"].get(str(fold), 0))
        return done

    def run_fold(self, fold: int, arms: list[str]) -> None:
        people = list(self.clips)
        fits = {who: split(cs, fold)[0] for who, cs in self.clips.items()}
        for who in people:
            if "A" in arms or "C" in arms:
                own = self.train(f"own {who}", fold, fits[who])
                if "A" in arms:
                    self.read("A", [who], fold, own, str(len(fits[who])))
                if "C" in arms:  # this model is also the first stage for the other person
                    other = next(p for p in people if p != who)
                    tuned = self.train(f"transfer {who} to {other}", fold, fits[other], own)
                    self.read("C", [other], fold, tuned, f"{len(fits[who])}+{len(fits[other])}")
            if "D" in arms:
                for percent in SHARES:
                    part = share_of(fits[who], percent)
                    self.read(f"D{percent}", [who], fold, self.train(f"{percent}% of {who}", fold, part), str(len(part)))
        if "B" in arms:
            both = [c for who in people for c in fits[who]]
            self.read("B", people, fold, self.train("pooled", fold, both), str(len(both)))


def verdict(acc: dict[str, float], people: list[str]) -> str:
    """The loop file's check 1. acc: system -> share of words right."""
    if any(f"{arm}-{who}" not in acc for arm in "AB" for who in people):
        return "Check 1: NOT RUN. It needs arms A and B in the same run."
    gains = {who: round(100 * (acc[f"B-{who}"] - acc[f"A-{who}"]), 6) for who in people}
    mean = round(sum(gains.values()) / len(gains), 6)
    ok = mean >= MIN_GAIN and min(gains.values()) >= 0
    each = ", ".join(f"{who} {g:+.1f}" for who, g in gains.items())
    return (f"Check 1: {'PASS' if ok else 'FAIL'}. Pooled minus own only: {mean:+.1f} points on average ({each}). "
            f"Needs at least +{MIN_GAIN:.1f} on average and nobody below 0.")


def gain_ranges(clips: dict[str, list[Clip]], records: dict) -> str:
    """How sure check 1's gains are. Paired: each resample scores the same clips in both arms. Does not affect check 1."""
    if any(f"{arm}-{who}" not in records for arm in "AB" for who in clips):
        return ""
    counts = {who: [(len(words(c.meta["phrase"])), *(edits(words(c.meta["phrase"]), words(records[f"{arm}-{who}"][c.id]["text"]))
                                                     for arm in "AB"))
                    for c in target(cs) if c.id in records[f"A-{who}"]] for who, cs in clips.items()}

    def gain(rows):  # points of word_accuracy, B minus A
        return 100 * sum(a - b for _, a, b in rows) / sum(n for n, _, _ in rows)

    rng, boot = random.Random(0), []
    for _ in range(RESAMPLES):
        boot.append([gain(rng.choices(rows, k=len(rows))) for rows in counts.values()])

    def shown(value, draws):
        draws = sorted(draws)
        return f"{value:+.1f} ({draws[int(0.025 * RESAMPLES)]:+.1f} to {draws[int(0.975 * RESAMPLES) - 1]:+.1f})"

    gains = [gain(rows) for rows in counts.values()]
    each = ", ".join(f"{who} {shown(g, [b[i] for b in boot])}" for i, (who, g) in enumerate(zip(counts, gains)))
    return (f"95% ranges of the gain, in points: mean {shown(sum(gains) / len(gains), [sum(b) / len(b) for b in boot])}, "
            f"{each}. Paired bootstrap over test clips, {RESAMPLES} resamples. "
            "It does not cover training luck: each model was trained once, with one seed.")


def results(clips: dict[str, list[Clip]], records: dict, counts: dict, notes: list[str], checked: int,
            smoke: bool = False) -> str:
    pct = lambda r: f"{r['rate']:.0%} ({r['n']}/{r['N']}, {r['ci95'][0]:.0%} to {r['ci95'][1]:.0%})"
    lines = [f"# Pooled tuning ({time.strftime('%Y-%m-%d %H:%M')})", "", *notes, "",
             "| Arm | Person | Words right (95% range) | Right first | Right in top 3 | Training clips per fold |",
             "|---|---|---|---|---|---|"]
    accuracy = {}
    for system in sorted(records):
        arm, who = system.split("-", 1)
        group = [c for c in target(clips[who]) if c.id in records[system]]
        acc, low, high = word_accuracy([(c.meta["phrase"], records[system][c.id]["text"]) for c in group])
        accuracy[system], ranks = acc, ranking(group, records[system])
        lines.append(f"| {arm} | {who} | **{acc:.1%}** ({low:.1%} to {high:.1%}) | {pct(ranks['right first'])} "
                     f"| {pct(ranks['right in top 3'])} | {', '.join(n for _, n in sorted(counts[system].items()))} |")
    check = "SMOKE RUN, does not count: " * smoke + verdict(accuracy, list(clips))
    split_check = (f"Check 2: PASS, {checked} training sets checked: no test phrase in any of them." if checked
                   else "Check 2: FAIL, 0 training sets checked.")
    return "\n".join([*lines, "", check, *filter(None, ["", gain_ranges(clips, records)]), "", split_check, ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=list("ABCD"), choices=list("ABCD"))
    ap.add_argument("--participants", nargs="+", default=["p1", "p2"])
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="1 fold, 2 epochs, 12 clips each: proves it runs, numbers mean nothing")
    ap.add_argument("--resume", action="store_true", help="skip the folds an interrupted run finished")
    ap.add_argument("--out", default="pooled-results.md", metavar="NAME.md",
                    help="results file in runs/. Another name also gets its own readings folder")
    ap.add_argument("--force", action="store_true", help="replace existing results and readings")
    a = ap.parse_args()
    people = list(dict.fromkeys(a.participants))
    if {"B", "C"} & set(a.arms) and len(people) != 2:
        sys.exit("Arms B and C need exactly two participants.")
    if Path(a.out).name != a.out or not a.out.endswith(".md"):
        sys.exit("--out is a file name ending in .md, without a folder.")
    clips = {who: [c for c in list_clips(a.root, participant=who) if c.meta["kind"] not in ("demo", "live", "request", "trainreq")] for who in people}
    folds, out = range(5), RUNS
    if a.smoke:
        tune.EPOCHS, folds, out = 2, range(1), RUNS / "smoke"  # its own folder: score.py reads all of runs/readings
        clips = {who: [c for c in cs if c.meta["kind"] == "command" and c.meta["phrase"] in SMOKE_PHRASES]
                 for who, cs in clips.items()}
    for who, cs in clips.items():
        if any(not target(split(cs, f)[1]) or not split(cs, f)[0] for f in folds):
            sys.exit(f"{who} has no mouthed commands to test, or nothing to train on, in some fold.")

    report = out / a.out
    folder = out / ("readings" if a.out == ap.get_default("out") else f"{report.stem}-readings")
    if not a.force and not a.smoke:  # smoke numbers mean nothing, so they may be replaced
        old = [p for p in (folder / f"{s}.json" for s in systems_of(a.arms, people)) if p.exists()]
        if report.exists():
            sys.exit(f"{report} exists. Give another --out name, or --force to replace it.")
        if old and not a.resume:
            sys.exit(f"{folder} has readings of an earlier run ({old[0].name}, ...). "
                     "Use --resume to go on from them, another --out name, or --force to replace them.")

    began = time.time()
    for cs in clips.values():
        for c in cs:
            c.mouth()  # cached now, so the trainer and a reader never write the same crop file at once
    folder.mkdir(parents=True, exist_ok=True)
    readers = ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"))
    with tempfile.TemporaryDirectory(dir=out, prefix="pooled-") as tmp, readers:
        trainer = Trainer(clips, a.seed, Path(tmp), readers, folder)
        done = trainer.resume(folds, a.arms) if a.resume else []
        if a.resume:
            print(f"resuming: {len(done)} of {len(folds)} folds already read", flush=True)
        for fold in folds:
            if fold not in done:
                trainer.run_fold(fold, a.arms)
                trainer.collect(wait=False)
        trainer.collect(wait=True)
    for system, records in trainer.records.items():
        tested = [c for f in folds for c in split(clips[system.split("-", 1)[1]], f)[1]]
        if records.keys() != {c.id for c in tested}:
            raise RuntimeError(f"{system}: the readings do not match the test clips")

    peak = lambda who: resource.getrusage(who).ru_maxrss / 1e9
    notes = [f"Mac: {mac()}, training on {DEVICE}, reading on the CPU. Seed: {a.seed}. "
             f"{tune.EPOCHS} base epochs per stage, base learning rate {tune.LR} (recipe {tune.recipe_hash()}), {len(folds)} fold(s). These hold for every row.", "",
             f"Took {(time.time() - began) / 60:.1f} min. Peak memory: main process {peak(resource.RUSAGE_SELF):.1f} GB, "
             f"largest reader {peak(resource.RUSAGE_CHILDREN):.1f} GB, GPU {trainer.gpu_gb:.1f} GB."]
    if done:
        notes += ["", f"Resumed: {len(done)} of {len(folds)} folds came from an earlier run, whose time and memory are "
                      "not in the line above."]
    if a.smoke:
        notes += ["", "**SMOKE RUN: these numbers mean nothing.**"]
    text = results(clips, trainer.records, trainer.counts, notes, sum(trainer.checked.values()), a.smoke)
    report.write_text(text)
    print(text + f"saved {report}")


if __name__ == "__main__":
    main()
